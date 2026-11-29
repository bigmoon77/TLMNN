#!/usr/bin/env python3
"""Train and export the small auxiliary episodic-memory autoencoder."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from episodic_memory import (
    EpisodicMemoryAutoencoder,
    build_episode_descriptors,
    fit_descriptor_normalizer,
    normalize_descriptors,
    vicreg_regularization_loss,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="converted combat sequence NPZ")
    parser.add_argument("--checkpoint", type=Path, required=True, help="output autoencoder checkpoint")
    parser.add_argument("--memory", type=Path, required=True, help="output latent episode bank NPZ")
    parser.add_argument("--latent-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--variance-weight", type=float, default=0.1)
    parser.add_argument("--covariance-weight", type=float, default=0.01)
    parser.add_argument("--minimum-feature-std", type=float, default=0.05)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size < 2 or args.learning_rate <= 0:
        parser.error("epochs and learning-rate must be positive; batch-size must be at least 2")
    if args.variance_weight < 0 or args.covariance_weight < 0 or args.minimum_feature_std <= 0:
        parser.error("regularization weights must be non-negative and minimum-feature-std positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    with np.load(args.dataset, allow_pickle=False) as dataset:
        descriptors = build_episode_descriptors(dataset)
        maid_uuids = dataset["maid_uuids"].astype(str)
        game_times = dataset["game_times"].astype(np.int64)
        rewards = dataset["rewards"].astype(np.float32)
        fingerprint = str(dataset["schema_fingerprint"])
    if descriptors.shape[0] < 2:
        parser.error("at least two experiences are required to train episodic memory")

    normalization_mean, normalization_std = fit_descriptor_normalizer(
        descriptors, minimum_std=args.minimum_feature_std
    )
    normalized_descriptors = normalize_descriptors(
        descriptors, normalization_mean, normalization_std
    )
    tensor = torch.from_numpy(normalized_descriptors)
    loader = DataLoader(
        TensorDataset(tensor),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    model = EpisodicMemoryAutoencoder(descriptors.shape[1], args.latent_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    started = time.perf_counter()
    print(
        f"[EpisodicMemory] start samples={len(descriptors)} descriptor_size={descriptors.shape[1]} "
        f"latent_size={args.latent_size} epochs={args.epochs} device={device} "
        f"variance_weight={args.variance_weight} covariance_weight={args.covariance_weight}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        total_loss = 0.0
        sample_total = 0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, latent = model(batch)
            reconstruction_loss = model.reconstruction_loss(reconstruction, batch)
            if latent.shape[0] >= 2:
                variance_loss, covariance_loss = vicreg_regularization_loss(latent)
            else:
                variance_loss = latent.new_zeros(())
                covariance_loss = latent.new_zeros(())
            loss = (
                reconstruction_loss
                + args.variance_weight * variance_loss
                + args.covariance_weight * covariance_loss
            )
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * batch.shape[0]
            sample_total += batch.shape[0]
        print(
            f"[EpisodicMemory] epoch={epoch}/{args.epochs} "
            f"loss={total_loss / max(1, sample_total):.8f} "
            f"seconds={time.perf_counter() - epoch_started:.2f}",
            flush=True,
        )

    model.eval()
    with torch.no_grad():
        latent_vectors = []
        for (batch,) in DataLoader(TensorDataset(tensor), batch_size=args.batch_size):
            latent_vectors.append(model.encode(batch.to(device)).cpu().numpy())
    vectors = np.concatenate(latent_vectors, axis=0).astype(np.float16)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.memory.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "descriptor_size": model.descriptor_size,
            "latent_size": model.latent_size,
            "schema_fingerprint": fingerprint,
            "normalization_mean": normalization_mean.tolist(),
            "normalization_std": normalization_std.tolist(),
            "normalization_minimum_std": args.minimum_feature_std,
            "variance_weight": args.variance_weight,
            "covariance_weight": args.covariance_weight,
            "model_state_dict": model.state_dict(),
        },
        args.checkpoint,
    )
    np.savez_compressed(
        args.memory,
        vectors=vectors,
        maid_uuids=maid_uuids,
        game_times=game_times,
        rewards=rewards,
        schema_fingerprint=np.asarray(fingerprint),
    )
    print(
        f"[EpisodicMemory] saved checkpoint={args.checkpoint} memory={args.memory} "
        f"latent_bytes={vectors.nbytes} total_seconds={time.perf_counter() - started:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
