#!/usr/bin/env python3
"""Fine-tune the unified combat policy with historical episodic-memory context."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from checkpoint_metadata import resolve_checkpoint_version
from checkpoint_upgrade import upgrade_checkpoint_for_recent_history
from memory_conditioning import EpisodicMemoryRuntime, compute_memory_features
from unified_combat_policy import (
    RECENT_SEQUENCE_HISTORY_SIZE,
    SequenceDataset,
    UnifiedCombatPolicy,
    evaluate,
    train_epoch,
)


class MemoryConditionedDataset(Dataset):
    """Adds one leak-free historical memory vector to each policy sample."""

    def __init__(self, dataset: SequenceDataset, memory_features: np.ndarray) -> None:
        if memory_features.ndim != 2 or memory_features.shape[0] != len(dataset):
            raise ValueError("memory features must match the sequence dataset sample count")
        self.dataset = dataset
        self.memory_features = torch.from_numpy(
            np.asarray(memory_features, dtype=np.float32)
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        sample["episodic_memory"] = self.memory_features[index]
        return sample


def train(args: argparse.Namespace) -> None:
    dataset = SequenceDataset(args.dataset)
    try:
        base_checkpoint = torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        base_checkpoint = torch.load(args.checkpoint, map_location="cpu")

    resolve_checkpoint_version(base_checkpoint)
    base_checkpoint, history_checkpoint_upgraded = upgrade_checkpoint_for_recent_history(
        base_checkpoint
    )
    if str(base_checkpoint["schema_fingerprint"]) != dataset.schema_fingerprint:
        raise ValueError("base policy and sequence dataset schema fingerprints differ")

    query_checkpoint = torch.load(
        args.episodic_query_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    if str(query_checkpoint.get("schema_fingerprint")) != dataset.schema_fingerprint:
        raise ValueError("episodic query checkpoint and dataset schema fingerprints differ")
    training_indices = np.asarray(query_checkpoint["training_indices"], dtype=np.int64)
    validation_indices = np.asarray(query_checkpoint["validation_indices"], dtype=np.int64)
    combined = np.concatenate((training_indices, validation_indices))
    if (
        combined.size != len(dataset)
        or np.unique(combined).size != len(dataset)
        or np.any(combined < 0)
        or np.any(combined >= len(dataset))
    ):
        raise ValueError("episodic query checkpoint split does not partition this dataset")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    device = torch.device(device_name)

    memory_runtime = EpisodicMemoryRuntime(
        args.episodic_query_checkpoint,
        args.episodic_memory,
        dataset.schema_fingerprint,
        dataset.states.shape[1],
        device,
    )
    if memory_runtime.latent_size != 64:
        raise ValueError("current combat policy supports a 64-dimensional episodic context")
    with np.load(args.dataset, allow_pickle=False) as raw_dataset:
        game_times = np.asarray(raw_dataset["game_times"], dtype=np.int64)
    memory_features = compute_memory_features(
        dataset.states,
        game_times,
        memory_runtime,
        batch_size=args.query_batch_size,
    )
    conditioned_dataset = MemoryConditionedDataset(dataset, memory_features)

    model_config = dict(base_checkpoint["model_config"])
    configured_memory_size = int(model_config.get("memory_size", 0))
    if configured_memory_size not in (0, memory_runtime.latent_size):
        raise ValueError("base policy already uses an incompatible episodic-memory size")
    model_config["memory_size"] = memory_runtime.latent_size
    model = UnifiedCombatPolicy(**model_config).to(device)
    incompatible = model.load_state_dict(
        base_checkpoint["model_state_dict"],
        strict=False,
    )
    allowed_missing: set[str] = set()
    if configured_memory_size == 0:
        allowed_missing.update({
            "episodic_memory_projection.weight",
            "episodic_memory_projection.bias",
        })
    if set(incompatible.missing_keys) != allowed_missing or incompatible.unexpected_keys:
        raise ValueError(
            "base policy checkpoint is incompatible with memory conditioning: "
            f"missing={incompatible.missing_keys} unexpected={incompatible.unexpected_keys}"
        )

    train_loader = DataLoader(
        Subset(conditioned_dataset, training_indices.tolist()),
        batch_size=args.batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        Subset(conditioned_dataset, validation_indices.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")
    started = time.perf_counter()
    print(
        f"memory_conditioned_training_started samples={len(dataset)} "
        f"train={training_indices.size} validation={validation_indices.size} "
        f"memory_entries={memory_runtime.entry_count} latent_size={memory_runtime.latent_size} "
        f"epochs={args.epochs} device={device}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        training_loss = train_epoch(model, train_loader, optimizer, device)
        validation_loss = evaluate(model, validation_loader, device)
        print(
            f"epoch={epoch} train_loss={training_loss:.6f} "
            f"validation_loss={validation_loss:.6f} "
            f"seconds={time.perf_counter() - started:.2f}",
            flush=True,
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            candidate = dict(base_checkpoint)
            candidate["model_config"] = model_config
            candidate["model_state_dict"] = model.state_dict()
            candidate["memory_conditioning"] = {
                "enabled": True,
                "latent_size": memory_runtime.latent_size,
                "top_k": 5,
                "retrieval": "cosine_similarity_softmax_temperature_0.1",
                "temporal_filter": "strictly_earlier_game_time",
                "query_schema_fingerprint": dataset.schema_fingerprint,
                "validation_loss": best_validation_loss,
                "epochs": epoch,
            }
            candidate["recent_sequence_working_memory"] = {
                "enabled": True,
                "history_size": RECENT_SEQUENCE_HISTORY_SIZE,
                "feature_size": 16,
                "initialized_from_legacy": history_checkpoint_upgraded,
                "gate_value": float(model.recent_history_gate.detach().cpu().item()),
                "requires_reinforce_finetuning": True,
            }
            torch.save(candidate, args.output)

    print(
        f"saved_candidate={args.output} "
        f"best_validation_loss={best_validation_loss:.6f} "
        f"total_seconds={time.perf_counter() - started:.2f}",
        flush=True,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodic-query-checkpoint", type=Path, required=True)
    parser.add_argument("--episodic-memory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--query-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.query_batch_size < 1:
        raise ValueError("epochs and batch sizes must be positive")
    if args.learning_rate <= 0.0 or args.weight_decay < 0.0:
        raise ValueError("learning-rate must be positive and weight-decay non-negative")
    train(args)


if __name__ == "__main__":
    main()
