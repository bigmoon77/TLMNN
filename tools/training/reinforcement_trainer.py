#!/usr/bin/env python3
"""Reward-driven REINFORCE updates for the unified combat sequence policy.

The complete movement/attack sequence is treated as one policy decision. This
trainer intentionally uses the reward attached to each completed sequence;
it does not split movement and combat into independent policies.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from checkpoint_metadata import resolve_checkpoint_version
from checkpoint_upgrade import upgrade_checkpoint_for_recent_history
from memory_conditioning import EpisodicMemoryRuntime, compute_memory_features
from sequence_dataset_io import open_sequence_dataset
from training_telemetry import (
    format_device_memory_metrics,
    format_host_memory_metrics,
    reset_peak_device_memory,
)
from unified_combat_policy import (
    RECENT_SEQUENCE_HISTORY_SIZE,
    ATTACK_TARGET,
    END_SEQUENCE,
    MOVE_TO_CELL,
    WAIT,
    UnifiedCombatPolicy,
)

REPLAY_VALIDATION_BATCH_SIZE = 4096


def _remap_vocabulary_indices(
    indices: np.ndarray,
    source_vocabulary: list[str],
    target_vocabulary: list[str],
    vocabulary_name: str,
) -> np.ndarray:
    if (
        not source_vocabulary
        or not target_vocabulary
        or source_vocabulary[0] != "<padding>"
        or target_vocabulary[0] != "<padding>"
    ):
        raise ValueError(f"{vocabulary_name} must start with <padding>")
    if len(set(source_vocabulary)) != len(source_vocabulary):
        raise ValueError(f"dataset {vocabulary_name} contains duplicate entries")
    if len(set(target_vocabulary)) != len(target_vocabulary):
        raise ValueError(f"checkpoint {vocabulary_name} contains duplicate entries")
    if np.any(indices < 0) or np.any(indices >= len(source_vocabulary)):
        raise ValueError(f"dataset {vocabulary_name} index is outside its vocabulary")

    target_indices = {
        value: index for index, value in enumerate(target_vocabulary)
    }
    remap = np.zeros(len(source_vocabulary), dtype=np.int64)
    for source_index, value in enumerate(source_vocabulary):
        remap[source_index] = target_indices.get(value, 0)
    return remap[indices]


def _hostile_noop_mask(
    arrays: dict[str, np.ndarray],
    model_config: dict[str, Any],
) -> np.ndarray:
    """Return a mask for hostile-context samples whose first action is WAIT/END."""
    maid_feature_count = int(model_config["maid_feature_count"])
    entity_feature_count = int(model_config.get("entity_feature_count", 16))
    entity_start = maid_feature_count
    entity_end = entity_start + 32 * entity_feature_count
    sample_count = arrays["states"].shape[0]
    hostile_noop = np.zeros(sample_count, dtype=np.bool_)
    for start in range(0, sample_count, REPLAY_VALIDATION_BATCH_SIZE):
        end = min(sample_count, start + REPLAY_VALIDATION_BATCH_SIZE)
        entity_features = arrays["states"][start:end, entity_start:entity_end].reshape(
            -1, 32, entity_feature_count
        )
        valid_attack_targets = (
            (entity_features[:, :, 0] > 0.0)
            & (entity_features[:, :, 7] > 0.0)
            & (entity_features[:, :, 9] < 0.5)
        ).any(axis=1)
        hostile_noop[start:end] = (
            arrays["action_mask"][start:end, 0]
            & np.isin(
                arrays["action_types"][start:end, 0],
                (END_SEQUENCE, WAIT),
            )
            & valid_attack_targets
        )
    return hostile_noop


def _filter_hostile_noop_samples(
    arrays: dict[str, np.ndarray],
    model_config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], int]:
    """Compatibility helper that physically filters arrays for focused tests."""
    hostile_noop = _hostile_noop_mask(arrays, model_config)
    filtered_count = int(hostile_noop.sum())
    if filtered_count:
        keep = ~hostile_noop
        arrays = {key: value[keep] for key, value in arrays.items()}
    return arrays, filtered_count


def _load_dataset(dataset: Any, checkpoint: dict[str, Any]) -> dict[str, Tensor]:
    """Create CPU tensors backed by the source arrays and retain lazy remaps."""
    schema_version = int(dataset["schema_version"])
    categorical_schema_version = int(dataset["categorical_schema_version"])
    fingerprint = str(np.asarray(dataset["schema_fingerprint"]).item())
    if schema_version != int(checkpoint["schema_version"]):
        raise ValueError("dataset schema version does not match checkpoint")
    if categorical_schema_version != int(checkpoint["categorical_schema_version"]):
        raise ValueError("dataset categorical schema version does not match checkpoint")
    if fingerprint != str(checkpoint["schema_fingerprint"]):
        raise ValueError("dataset schema fingerprint does not match checkpoint")

    entity_vocabulary = np.asarray(dataset["entity_type_vocabulary"]).astype(str).tolist()
    terrain_vocabulary = np.asarray(dataset["terrain_block_vocabulary"]).astype(str).tolist()
    equipment_vocabulary = np.asarray(dataset["equipment_vocabulary"]).astype(str).tolist()

    sample_count = int(dataset["states"].shape[0])
    arrays = {
        "states": np.asarray(dataset["states"], dtype=np.float32),
        "entity_type_indices": np.asarray(dataset["entity_type_indices"]),
        "terrain_block_indices": np.asarray(dataset["terrain_block_indices"]),
        "equipment_item_indices": np.asarray(dataset["equipment_item_indices"]),
        "equipment_counts": np.asarray(dataset["equipment_counts"]),
        "action_types": np.asarray(dataset["action_types"]),
        "move_grid_x": np.asarray(dataset["move_grid_x"]),
        "move_grid_z": np.asarray(dataset["move_grid_z"]),
        "target_indices": np.asarray(dataset["target_indices"]),
        "wait_ticks": np.asarray(dataset["wait_ticks"]),
        "action_mask": np.asarray(dataset["action_mask"], dtype=np.bool_),
        "rewards": np.asarray(dataset["rewards"], dtype=np.float32),
    }
    if "recent_history" in dataset:
        arrays["recent_history"] = np.asarray(dataset["recent_history"], dtype=np.float32)
    if "game_times" in dataset:
        arrays["game_times"] = np.asarray(dataset["game_times"], dtype=np.int64)

    if arrays["rewards"].shape != (sample_count,):
        raise ValueError("dataset rewards must match the sample count")
    for start in range(0, sample_count, REPLAY_VALIDATION_BATCH_SIZE):
        end = min(sample_count, start + REPLAY_VALIDATION_BATCH_SIZE)
        if (
            not np.isfinite(arrays["states"][start:end]).all()
            or not np.isfinite(arrays["rewards"][start:end]).all()
        ):
            raise ValueError("dataset contains non-finite values")
        if not arrays["action_mask"][start:end].any(axis=1).all():
            raise ValueError("dataset contains an empty action sequence")

    remap_arrays = {
        "entity_type_indices": _remap_vocabulary_indices(
            np.arange(len(entity_vocabulary), dtype=np.int32),
            entity_vocabulary,
            checkpoint["entity_type_vocabulary"],
            "entity_type_vocabulary",
        ).astype(np.int32, copy=False),
        "terrain_block_indices": _remap_vocabulary_indices(
            np.arange(len(terrain_vocabulary), dtype=np.int32),
            terrain_vocabulary,
            checkpoint["terrain_block_vocabulary"],
            "terrain_block_vocabulary",
        ).astype(np.int32, copy=False),
        "equipment_item_indices": _remap_vocabulary_indices(
            np.arange(len(equipment_vocabulary), dtype=np.int32),
            equipment_vocabulary,
            checkpoint["equipment_vocabulary"],
            "equipment_vocabulary",
        ).astype(np.int32, copy=False),
    }
    for key, remap in remap_arrays.items():
        source_indices = arrays[key]
        for start in range(0, sample_count, REPLAY_VALIDATION_BATCH_SIZE):
            end = min(sample_count, start + REPLAY_VALIDATION_BATCH_SIZE)
            index_batch = source_indices[start:end]
            if np.any(index_batch < 0) or np.any(index_batch >= len(remap)):
                raise ValueError(f"dataset {key} index is outside its vocabulary")

    hostile_noop = _hostile_noop_mask(arrays, checkpoint["model_config"])
    sample_indices = np.flatnonzero(~hostile_noop).astype(np.int64, copy=False)
    filtered_count = int(hostile_noop.sum())
    if filtered_count:
        print(
            f"reinforce_filtered_hostile_noop_sequences={filtered_count} "
            f"remaining_samples={sample_indices.size}",
            flush=True,
        )

    data = {
        key: torch.from_numpy(value)
        for key, value in arrays.items()
        if key not in ("rewards", "game_times")
    }
    data["rewards"] = torch.from_numpy(arrays["rewards"][sample_indices].copy())
    data["sample_indices"] = torch.from_numpy(sample_indices)
    data["entity_type_indices_remap"] = torch.from_numpy(remap_arrays["entity_type_indices"])
    data["terrain_block_indices_remap"] = torch.from_numpy(remap_arrays["terrain_block_indices"])
    data["equipment_item_indices_remap"] = torch.from_numpy(remap_arrays["equipment_item_indices"])
    if "game_times" in arrays:
        data["game_times"] = torch.from_numpy(arrays["game_times"][sample_indices].copy())
    if "recent_history" not in data:
        data.pop("recent_history", None)
    return data


def _compute_advantages(
    rewards: Tensor,
    advantage_clip: float,
) -> tuple[Tensor | None, Tensor]:
    """Return normalized advantages, or None when rewards cannot rank actions."""
    reward_std = rewards.std(unbiased=False)
    if float(reward_std.item()) < 1.0e-6:
        return None, reward_std
    advantages = (rewards - rewards.mean()) / reward_std.clamp_min(1.0e-6)
    return advantages.clamp(-advantage_clip, advantage_clip), reward_std


def _save_unchanged_candidate(
    checkpoint: dict[str, Any],
    output: Path,
    rewards: Tensor,
    reward_std: Tensor,
    reason: str = "no_reward_variance",
) -> None:
    """Produce a valid no-op candidate without changing a policy on tied rewards."""
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    mean_reward = float(rewards.mean().item()) if rewards.numel() else 0.0
    print(
        f"reinforce_skipped reason={reason} samples={rewards.numel()} "
        f"mean_reward={mean_reward:.6f} reward_std={reward_std.item():.6f} "
        f"checkpoint_preserved=true saved_candidate={output}",
        flush=True,
    )


def _move_training_tensors_to_device(
    data: dict[str, Tensor],
    advantages: Tensor,
    device: torch.device,
) -> tuple[dict[str, Tensor], Tensor]:
    """Move a complete dataset to a device (kept for compatibility and tests)."""
    moved_data = {key: value.to(device) for key, value in data.items()}
    return moved_data, advantages.to(device)


def _move_batch_to_device(
    data: dict[str, Tensor],
    advantages: Tensor,
    indices: Tensor,
    device: torch.device,
) -> tuple[dict[str, Tensor], Tensor]:
    """Gather one mapped CPU minibatch, remap/cast it, then transfer to device."""
    source_indices = data.get("sample_indices")
    if source_indices is not None:
        source_indices = source_indices.index_select(0, indices)
    else:
        source_indices = indices

    batch: dict[str, Tensor] = {}
    remapped_keys = {
        "entity_type_indices",
        "terrain_block_indices",
        "equipment_item_indices",
    }
    long_keys = {
        "entity_type_indices",
        "terrain_block_indices",
        "equipment_item_indices",
        "action_types",
        "move_grid_x",
        "move_grid_z",
        "target_indices",
        "wait_ticks",
    }
    for key, value in data.items():
        if key in ("rewards", "sample_indices", "game_times") or key.endswith("_remap"):
            continue
        row_indices = indices if key == "episodic_memory" else source_indices
        selected = value.index_select(0, row_indices)
        if key in remapped_keys:
            remap = data[f"{key}_remap"]
            selected = remap[selected.to(torch.long)]
        if key in long_keys:
            selected = selected.to(torch.long)
        elif key == "equipment_counts":
            selected = selected.to(torch.float32)
        batch[key] = selected.to(device, non_blocking=False)

    return batch, advantages.index_select(0, indices).to(device, non_blocking=False)


def _sequence_log_probability(
    model: UnifiedCombatPolicy,
    batch: dict[str, Tensor],
) -> tuple[Tensor, Tensor]:
    outputs = model(
        states=batch["states"],
        entity_type_indices=batch["entity_type_indices"],
        terrain_block_indices=batch["terrain_block_indices"],
        equipment_item_indices=batch["equipment_item_indices"],
        equipment_counts=batch["equipment_counts"],
        action_types=batch["action_types"],
        move_grid_x=batch["move_grid_x"],
        move_grid_z=batch["move_grid_z"],
        target_indices=batch["target_indices"],
        wait_ticks=batch["wait_ticks"],
        episodic_memory=batch.get("episodic_memory"),
        recent_history=batch.get("recent_history"),
    )
    action_types = batch["action_types"]
    valid = batch["action_mask"]

    policy_logits = outputs["action_types"].clone()
    model_entity_features = batch["states"][
        :,
        model.maid_feature_count:
        model.maid_feature_count + 32 * model.entity_feature_count,
    ].reshape(-1, 32, model.entity_feature_count)
    has_valid_attack_target = (
        (model_entity_features[:, :, 0] > 0.0)
        & (model_entity_features[:, :, 7] > 0.0)
        & (model_entity_features[:, :, 9] < 0.5)
    ).any(dim=1)
    policy_logits[has_valid_attack_target, 0, END_SEQUENCE] = -torch.inf
    policy_logits[has_valid_attack_target, 0, WAIT] = -torch.inf
    action_log_probs = F.log_softmax(policy_logits, dim=-1)
    token_log_probs = action_log_probs.gather(
        -1, action_types.unsqueeze(-1)
    ).squeeze(-1)

    move_cells = (
        (batch["move_grid_z"] + 8) * 17
        + (batch["move_grid_x"] + 8)
    ).clamp(0, 288)
    move_log_probs = F.log_softmax(outputs["move_cells"], dim=-1).gather(
        -1, move_cells.unsqueeze(-1)
    ).squeeze(-1)
    target_indices = batch["target_indices"].clamp(0, 31)
    target_log_probs = F.log_softmax(outputs["target_indices"], dim=-1).gather(
        -1, target_indices.unsqueeze(-1)
    ).squeeze(-1)
    wait_indices = (batch["wait_ticks"] - 1).clamp(0, 199)
    wait_log_probs = F.log_softmax(outputs["wait_ticks"], dim=-1).gather(
        -1, wait_indices.unsqueeze(-1)
    ).squeeze(-1)

    token_log_probs = token_log_probs + (action_types == MOVE_TO_CELL) * move_log_probs
    token_log_probs = token_log_probs + (action_types == ATTACK_TARGET) * target_log_probs
    token_log_probs = token_log_probs + (action_types == WAIT) * wait_log_probs
    sequence_log_probs = (token_log_probs * valid).sum(dim=1)

    action_probabilities = action_log_probs.exp()
    action_entropy = -(
        action_probabilities
        * torch.where(
            torch.isfinite(action_log_probs),
            action_log_probs,
            torch.zeros_like(action_log_probs),
        )
    ).sum(dim=-1)
    sequence_entropy = (action_entropy * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    return sequence_log_probs, sequence_entropy


def train(args: argparse.Namespace) -> None:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    resolve_checkpoint_version(checkpoint)
    model_config = checkpoint.get("model_config", {})
    if bool(model_config.get("command_conditioning_enabled", False)):
        raise ValueError(
            "reinforcement_trainer.py does not support Command-conditioned checkpoints yet; "
            "use the BC trainer until command-aware REINFORCE is implemented."
        )
    checkpoint, checkpoint_upgraded = upgrade_checkpoint_for_recent_history(checkpoint)
    if checkpoint_upgraded:
        print(
            "legacy_checkpoint_upgraded recent_history_entries=10 "
            "policy_gate=0.0",
            flush=True,
        )
    with open_sequence_dataset(args.dataset) as dataset:
        _train_with_dataset(args, checkpoint, checkpoint_upgraded, dataset)


def _train_with_dataset(
    args: argparse.Namespace,
    checkpoint: dict[str, Any],
    checkpoint_upgraded: bool,
    dataset: Any,
) -> None:
    data = _load_dataset(dataset, checkpoint)
    rewards = data["rewards"]
    if rewards.numel() < 2:
        _save_unchanged_candidate(
            checkpoint,
            args.output,
            rewards,
            torch.zeros((), dtype=torch.float32),
            reason="insufficient_non_noop_samples",
        )
        return
    advantages, reward_std = _compute_advantages(rewards, args.advantage_clip)
    if advantages is None:
        _save_unchanged_candidate(checkpoint, args.output, rewards, reward_std)
        return

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    model_config = dict(checkpoint["model_config"])
    memory_size = int(model_config.get("memory_size", 0))
    if memory_size > 0:
        if args.episodic_query_checkpoint is None or args.episodic_memory is None:
            raise ValueError(
                "memory-conditioned policy training requires episodic query checkpoint and memory bank"
            )
        runtime = EpisodicMemoryRuntime(
            args.episodic_query_checkpoint,
            args.episodic_memory,
            str(checkpoint["schema_fingerprint"]),
            int(model_config["input_size"]),
            device,
        )
        if runtime.latent_size != memory_size:
            raise ValueError("episodic memory latent size does not match policy checkpoint")
        if "game_times" not in data:
            raise ValueError("memory-conditioned replay dataset is missing game_times")
        sample_indices = data["sample_indices"]
        if sample_indices.numel() == data["states"].shape[0]:
            state_rows = data["states"].numpy()
        else:
            state_rows = data["states"].index_select(0, sample_indices).numpy()
        memory_features = compute_memory_features(
            state_rows,
            data["game_times"].numpy(),
            runtime,
        )
        data["episodic_memory"] = torch.from_numpy(memory_features)
    # Keep the full replay dataset and its advantages in host memory. Only the
    # current minibatch is transferred to the accelerator, bounding VRAM use
    # independently of the total number of collected experiences.
    model = UnifiedCombatPolicy(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    sample_count = rewards.shape[0]
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_loss = math.inf
    reset_peak_device_memory(device)
    training_started = time.perf_counter()
    print(
        f"training_started samples={sample_count} epochs={args.epochs} "
        f"batch_size={args.batch_size} batches_per_epoch={math.ceil(sample_count / args.batch_size)} "
        f"device={device} {format_host_memory_metrics()}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        permutation = torch.randperm(sample_count, generator=generator)
        epoch_loss = 0.0
        batch_count = 0
        for start in range(0, sample_count, args.batch_size):
            indices = permutation[start:start + args.batch_size]
            batch, batch_advantages = _move_batch_to_device(
                data,
                advantages,
                indices,
                device,
            )
            log_probs, entropy = _sequence_log_probability(model, batch)
            policy_loss = -(batch_advantages.detach() * log_probs).mean()
            loss = policy_loss - args.entropy_coefficient * entropy.mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            epoch_loss += float(loss.detach().item())
            batch_count += 1

        mean_loss = epoch_loss / max(1, batch_count)
        print(
            f"epoch={epoch} reinforce_loss={mean_loss:.6f} "
            f"mean_reward={rewards.mean().item():.6f} "
            f"reward_std={reward_std.item():.6f} device={device} "
            f"epoch_seconds={time.perf_counter() - epoch_started:.2f} "
            f"samples_per_second={sample_count / max(time.perf_counter() - epoch_started, 1.0e-6):.1f} "
            f"{format_device_memory_metrics(device)} {format_host_memory_metrics()}",
            flush=True,
        )
        if mean_loss < best_loss:
            best_loss = mean_loss
            updated = dict(checkpoint)
            updated["model_config"] = model_config
            updated["model_state_dict"] = model.state_dict()
            updated["reinforcement_learning"] = {
                "algorithm": "REINFORCE",
                "epochs": epoch,
                "mean_reward": float(rewards.mean().item()),
                "reward_std": float(reward_std.item()),
                "loss": mean_loss,
            }
            updated["recent_sequence_working_memory"] = {
                "enabled": True,
                "history_size": RECENT_SEQUENCE_HISTORY_SIZE,
                "feature_size": 16,
                "initialized_from_legacy": checkpoint_upgraded,
                "gate_value": float(model.recent_history_gate.detach().cpu().item()),
                "trained_epochs": epoch,
                "requires_reinforce_finetuning": False,
            }
            torch.save(updated, args.output)

    print(
        f"saved_candidate={args.output} best_reinforce_loss={best_loss:.6f} "
        f"total_seconds={time.perf_counter() - training_started:.2f}",
        flush=True,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--advantage-clip", type=float, default=2.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--episodic-query-checkpoint", type=Path)
    parser.add_argument("--episodic-memory", type=Path)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    if args.learning_rate <= 0.0 or args.max_grad_norm <= 0.0:
        raise ValueError("learning-rate and max-grad-norm must be positive")
    if args.entropy_coefficient < 0.0 or args.advantage_clip <= 0.0:
        raise ValueError("entropy-coefficient and advantage-clip are invalid")
    train(args)


if __name__ == "__main__":
    main()
