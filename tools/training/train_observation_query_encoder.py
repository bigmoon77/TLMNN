#!/usr/bin/env python3
"""Train a current-observation encoder aligned to the episodic-memory latent space."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from episodic_memory import (
    EpisodicMemoryAutoencoder,
    ObservationQueryEncoder,
    build_episode_descriptors,
    fit_descriptor_normalizer,
    normalize_descriptors,
    split_episodes_by_maid_time,
)


def encode_teacher_targets(
    model: EpisodicMemoryAutoencoder,
    descriptors: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Encode full training episodes into normalized teacher targets."""
    parts: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, indices.size, batch_size):
            batch_indices = indices[start:start + batch_size]
            batch = torch.from_numpy(descriptors[batch_indices]).to(device)
            latent = model.encode(batch)
            latent = torch.nn.functional.normalize(latent, p=2, dim=1, eps=1.0e-8)
            parts.append(latent.cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--episodic-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 2 or args.learning_rate <= 0.0:
        parser.error("epochs and learning-rate must be positive; batch-size must be at least 2")
    if not 0.0 < args.validation_fraction < 0.5:
        parser.error("--validation-fraction must be between zero and 0.5")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    with np.load(args.dataset, allow_pickle=False) as dataset:
        descriptors = build_episode_descriptors(dataset)
        states = np.asarray(dataset["states"], dtype=np.float32)
        maid_uuids = dataset["maid_uuids"].astype(str)
        game_times = dataset["game_times"].astype(np.int64)
        fingerprint = str(np.asarray(dataset["schema_fingerprint"]).item())

    teacher_checkpoint = torch.load(
        args.episodic_checkpoint, map_location=device, weights_only=True
    )
    if teacher_checkpoint.get("schema_fingerprint") != fingerprint:
        parser.error("dataset and episodic checkpoint schema fingerprints differ")
    if teacher_checkpoint.get("split_strategy") != "per_maid_chronological":
        parser.error("episodic checkpoint must use per-maid chronological splitting")
    if states.ndim != 2 or states.shape[0] != descriptors.shape[0]:
        parser.error("dataset states do not match episode descriptors")
    if int(teacher_checkpoint["descriptor_size"]) != descriptors.shape[1]:
        parser.error("dataset descriptor size does not match episodic checkpoint")

    try:
        training_indices, validation_indices = split_episodes_by_maid_time(
            maid_uuids,
            game_times,
            validation_fraction=float(teacher_checkpoint["validation_fraction"]),
        )
    except (KeyError, ValueError) as error:
        parser.error(f"cannot reproduce episodic checkpoint split: {error}")
    if training_indices.tolist() != teacher_checkpoint.get("training_indices"):
        parser.error("training split differs from episodic checkpoint")
    if validation_indices.tolist() != teacher_checkpoint.get("validation_indices"):
        parser.error("validation split differs from episodic checkpoint")

    teacher = EpisodicMemoryAutoencoder(
        descriptor_size=int(teacher_checkpoint["descriptor_size"]),
        latent_size=int(teacher_checkpoint["latent_size"]),
    ).to(device)
    teacher_state = teacher_checkpoint["model_state_dict"]
    if not any(name.startswith("reward_predictor.") for name in teacher_state):
        parser.error("episodic checkpoint must contain the reward-aware model")
    teacher.load_state_dict(teacher_state, strict=True)
    teacher.eval()

    descriptor_mean = np.asarray(teacher_checkpoint["normalization_mean"], dtype=np.float32)
    descriptor_std = np.asarray(teacher_checkpoint["normalization_std"], dtype=np.float32)
    normalized_descriptors = normalize_descriptors(
        descriptors, descriptor_mean, descriptor_std
    )
    teacher_targets = encode_teacher_targets(
        teacher, normalized_descriptors, training_indices, device, args.batch_size
    )

    training_states = states[training_indices]
    state_mean, state_std = fit_descriptor_normalizer(training_states)
    normalized_states = normalize_descriptors(states, state_mean, state_std)
    query_inputs = torch.from_numpy(normalized_states[training_indices])
    query_targets = torch.from_numpy(teacher_targets)
    loader = DataLoader(
        TensorDataset(query_inputs, query_targets),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )

    model = ObservationQueryEncoder(
        observation_size=states.shape[1],
        latent_size=int(teacher_checkpoint["latent_size"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    started = time.perf_counter()
    print(
        f"[ObservationQueryEncoder] start train={training_indices.size} "
        f"validation={validation_indices.size} observation_size={states.shape[1]} "
        f"latent_size={model.latent_size} epochs={args.epochs} device={device}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_cosine = 0.0
        batch_count = 0
        for input_batch, target_batch in loader:
            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)
            predicted = model(input_batch)
            cosine = torch.sum(predicted * target_batch, dim=1)
            loss = (1.0 - cosine).mean() + 0.1 * torch.nn.functional.mse_loss(
                predicted, target_batch
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach().item())
            total_cosine += float(cosine.detach().mean().item())
            batch_count += 1
        print(
            f"[ObservationQueryEncoder] epoch={epoch} "
            f"loss={total_loss / batch_count:.6f} "
            f"teacher_cosine={total_cosine / batch_count:.6f} "
            f"seconds={time.perf_counter() - started:.2f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "schema_fingerprint": fingerprint,
            "observation_size": int(states.shape[1]),
            "latent_size": int(model.latent_size),
            "episodic_checkpoint": str(args.episodic_checkpoint.resolve()),
            "training_indices": training_indices.tolist(),
            "validation_indices": validation_indices.tolist(),
            "split_strategy": "per_maid_chronological",
            "normalization_mean": state_mean.tolist(),
            "normalization_std": state_std.tolist(),
            "model_state_dict": model.state_dict(),
            "training": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "teacher_alignment": "cosine_plus_mse",
            },
        },
        args.output,
    )
    print(
        f"[ObservationQueryEncoder] saved={args.output} "
        f"total_seconds={time.perf_counter() - started:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
