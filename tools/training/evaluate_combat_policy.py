#!/usr/bin/env python3
"""Measure a unified combat checkpoint against a separate recorded evaluation set.

This is teacher-forced action prediction evaluation. It measures how well the
policy reproduces recorded decisions; it does not claim to measure Minecraft
win rate or closed-loop combat effectiveness.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from checkpoint_metadata import resolve_checkpoint_version
from memory_conditioning import EpisodicMemoryRuntime, compute_memory_features
from reinforcement_trainer import _load_dataset
from unified_combat_policy import (
    ACTION_TYPE_COUNT,
    ATTACK_TARGET,
    MOVE_TO_CELL,
    WAIT,
    UnifiedCombatPolicy,
)


def _safe_load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must contain a dictionary")
    required = ("model_config", "model_state_dict", "schema_version",
                "categorical_schema_version", "schema_fingerprint")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError("checkpoint is missing fields: " + ", ".join(missing))
    resolve_checkpoint_version(checkpoint)
    model_config = checkpoint.get("model_config", {})
    if bool(model_config.get("command_conditioning_enabled", False)):
        raise ValueError(
            "evaluate_combat_policy.py does not support Command-conditioned checkpoints; "
            "use command-conditioned BC validation and Command Swap Test tooling."
        )
    return checkpoint


def _masked_accuracy(logits: Tensor, targets: Tensor, mask: Tensor) -> tuple[int, int]:
    count = int(mask.sum().item())
    if count == 0:
        return 0, 0
    correct = int((logits.argmax(dim=-1)[mask] == targets[mask]).sum().item())
    return correct, count


def compute_metrics(model: UnifiedCombatPolicy, data: dict[str, Tensor],
                    batch_size: int, device: torch.device) -> dict[str, Any]:
    names = [
        "states", "entity_type_indices", "terrain_block_indices",
        "equipment_item_indices", "equipment_counts", "action_types",
        "move_grid_x", "move_grid_z", "target_indices", "wait_ticks",
        "action_mask", "rewards",
    ]
    if "episodic_memory" in data:
        names.append("episodic_memory")
    if model.recent_history_feature_size > 0:
        names.append("recent_history")
    dataset = TensorDataset(*(data[name] for name in names))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    totals: dict[str, int] = {
        "action_correct": 0, "action_count": 0,
        "move_correct": 0, "move_count": 0,
        "target_correct": 0, "target_count": 0,
        "wait_correct": 0, "wait_count": 0,
        "sequence_exact": 0, "sequence_count": 0,
    }
    loss_sum = 0.0
    sample_count = 0
    reward_values: list[np.ndarray] = []
    confusion = np.zeros((ACTION_TYPE_COUNT, ACTION_TYPE_COUNT), dtype=np.int64)

    model.eval()
    with torch.inference_mode():
        for raw_batch in loader:
            batch = {
                name: value.to(device)
                for name, value in zip(names, raw_batch)
            }
            outputs = model(
                batch["states"], batch["entity_type_indices"],
                batch["terrain_block_indices"], batch["equipment_item_indices"],
                batch["equipment_counts"], batch["action_types"],
                batch["move_grid_x"], batch["move_grid_z"],
                batch["target_indices"], batch["wait_ticks"],
                batch.get("episodic_memory"),
                batch.get("recent_history"),
            )
            valid = batch["action_mask"]
            action_types = batch["action_types"]
            loss = model.sequence_loss(outputs, batch)
            current_count = int(batch["states"].shape[0])
            loss_sum += float(loss.item()) * current_count
            sample_count += current_count
            reward_values.append(batch["rewards"].detach().cpu().numpy())

            action_prediction = outputs["action_types"].argmax(dim=-1)
            action_correct, action_count = _masked_accuracy(
                outputs["action_types"], action_types, valid
            )
            totals["action_correct"] += action_correct
            totals["action_count"] += action_count

            for expected in range(ACTION_TYPE_COUNT):
                expected_mask = valid & (action_types == expected)
                predicted = action_prediction[expected_mask]
                if predicted.numel():
                    counts = torch.bincount(
                        expected * ACTION_TYPE_COUNT + predicted,
                        minlength=ACTION_TYPE_COUNT * ACTION_TYPE_COUNT
                    ).reshape(ACTION_TYPE_COUNT, ACTION_TYPE_COUNT)
                    confusion += counts.cpu().numpy()

            move_mask = valid & (action_types == MOVE_TO_CELL)
            move_targets = (
                (batch["move_grid_z"] + 8) * 17
                + batch["move_grid_x"] + 8
            )
            correct, count = _masked_accuracy(
                outputs["move_cells"], move_targets, move_mask
            )
            totals["move_correct"] += correct
            totals["move_count"] += count

            target_mask = valid & (action_types == ATTACK_TARGET)
            correct, count = _masked_accuracy(
                outputs["target_indices"], batch["target_indices"], target_mask
            )
            totals["target_correct"] += correct
            totals["target_count"] += count

            wait_mask = valid & (action_types == WAIT)
            wait_targets = batch["wait_ticks"] - 1
            correct, count = _masked_accuracy(
                outputs["wait_ticks"], wait_targets, wait_mask
            )
            totals["wait_correct"] += correct
            totals["wait_count"] += count

            token_matches = (action_prediction == action_types) | ~valid
            move_prediction = outputs["move_cells"].argmax(dim=-1)
            target_prediction = outputs["target_indices"].argmax(dim=-1)
            wait_prediction = outputs["wait_ticks"].argmax(dim=-1) + 1
            move_match = (move_prediction == move_targets) | (action_types != MOVE_TO_CELL)
            target_match = (target_prediction == batch["target_indices"]) | (action_types != ATTACK_TARGET)
            wait_match = (wait_prediction == batch["wait_ticks"]) | (action_types != WAIT)
            sequence_matches = (token_matches & move_match & target_match & wait_match).all(dim=1)
            totals["sequence_exact"] += int(sequence_matches.sum().item())
            totals["sequence_count"] += current_count

    rewards = np.concatenate(reward_values).astype(np.float64)
    if not np.isfinite(rewards).all():
        raise ValueError("evaluation rewards contain non-finite values")

    def ratio(correct_key: str, count_key: str) -> float | None:
        count = totals[count_key]
        return totals[correct_key] / count if count else None

    return {
        "sample_count": sample_count,
        "sequence_loss": loss_sum / max(1, sample_count),
        "action_token_accuracy": ratio("action_correct", "action_count"),
        "action_token_count": totals["action_count"],
        "full_sequence_exact_match_rate": ratio("sequence_exact", "sequence_count"),
        "movement_cell_accuracy": ratio("move_correct", "move_count"),
        "movement_count": totals["move_count"],
        "attack_target_accuracy": ratio("target_correct", "target_count"),
        "attack_count": totals["target_count"],
        "wait_duration_accuracy": ratio("wait_correct", "wait_count"),
        "wait_count": totals["wait_count"],
        "action_type_confusion_matrix": confusion.tolist(),
        "action_type_order": ["MOVE_TO_CELL", "ATTACK_TARGET", "WAIT", "END_SEQUENCE"],
        "recorded_reward": {
            "mean": float(rewards.mean()),
            "median": float(np.median(rewards)),
            "std": float(rewards.std()),
            "positive_rate": float(np.mean(rewards > 0.0)),
            "negative_rate": float(np.mean(rewards < 0.0)),
        },
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {args.checkpoint}")
    if not args.dataset.is_file():
        raise FileNotFoundError(f"evaluation dataset does not exist: {args.dataset}")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")

    checkpoint = _safe_load_checkpoint(args.checkpoint)
    data = _load_dataset(args.dataset, checkpoint)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model_config = checkpoint["model_config"]
    memory_size = int(model_config.get("memory_size", 0))

    if memory_size > 0:
        if args.episodic_query_checkpoint is None or args.episodic_memory is None:
            raise ValueError(
                "memory-conditioned checkpoint requires --episodic-query-checkpoint "
                "and --episodic-memory"
            )
        runtime = EpisodicMemoryRuntime(
            args.episodic_query_checkpoint,
            args.episodic_memory,
            str(checkpoint["schema_fingerprint"]),
            int(model_config["input_size"]),
            device,
        )
        if runtime.latent_size != memory_size:
            raise ValueError("episodic memory latent size does not match checkpoint")
        with np.load(args.dataset, allow_pickle=False) as raw:
            if "game_times" not in raw:
                raise ValueError("evaluation dataset is missing game_times")
            game_times = np.asarray(raw["game_times"], dtype=np.int64)
        data["episodic_memory"] = torch.from_numpy(
            compute_memory_features(data["states"].numpy(), game_times, runtime)
        )
    elif args.episodic_query_checkpoint is not None or args.episodic_memory is not None:
        raise ValueError("episodic-memory files were supplied for a checkpoint without memory conditioning")

    data = {name: value.to(device) for name, value in data.items()}
    model = UnifiedCombatPolicy(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    metrics = compute_metrics(model, data, args.batch_size, device)
    return {
        "format_version": 1,
        "evaluation_mode": "teacher_forced_action_prediction",
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset": str(args.dataset.resolve()),
        "schema_fingerprint": str(checkpoint["schema_fingerprint"]),
        "device": str(device),
        "metrics": metrics,
        "limitations": [
            "This evaluates recorded action prediction with ground-truth previous actions.",
            "It does not measure closed-loop Minecraft combat, win rate, survival, or damage efficiency.",
            "Use a separately collected evaluation dataset that was not used for training.",
        ],
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="separate evaluation combat_sequence_dataset.npz")
    parser.add_argument("--output", type=Path,
                        help="optional JSON report path; prints to stdout when omitted")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--episodic-query-checkpoint", type=Path)
    parser.add_argument("--episodic-memory", type=Path)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    report = evaluate(args)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"saved_report={args.output}")


if __name__ == "__main__":
    main()
