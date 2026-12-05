#!/usr/bin/env python3
"""Train and export the small auxiliary episodic-memory autoencoder."""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from training_telemetry import format_host_memory_metrics
from sequence_dataset_io import open_sequence_dataset
from episodic_memory import (
    EpisodicMemoryAutoencoder,
    build_episode_descriptors,
    fit_descriptor_normalizer,
    normalize_descriptors,
    semantic_contrastive_loss,
    split_episodes_by_maid_time,
    vicreg_regularization_loss,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="converted combat sequence NPZ or memory-mappable NPY directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="output autoencoder checkpoint")
    parser.add_argument("--memory", type=Path, required=True, help="output latent episode bank NPZ")
    parser.add_argument("--latent-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--variance-weight", type=float, default=0.1)
    parser.add_argument("--covariance-weight", type=float, default=0.01)
    parser.add_argument("--minimum-feature-std", type=float, default=0.05)
    parser.add_argument("--contrastive-weight", type=float, default=0.05)
    parser.add_argument("--reward-weight", type=float, default=0.2)
    parser.add_argument("--contrastive-temperature", type=float, default=0.1)
    parser.add_argument("--target-temperature", type=float, default=0.2)
    parser.add_argument("--reward-similarity-scale", type=float, default=0.25)
    parser.add_argument("--state-similarity-weight", type=float, default=0.5)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size < 2 or args.learning_rate <= 0:
        parser.error("epochs and learning-rate must be positive; batch-size must be at least 2")
    if (
        args.variance_weight < 0 or args.covariance_weight < 0
        or args.contrastive_weight < 0 or args.reward_weight < 0
        or args.minimum_feature_std <= 0 or args.contrastive_temperature <= 0
        or args.target_temperature <= 0 or args.reward_similarity_scale <= 0
        or not 0.0 <= args.state_similarity_weight <= 1.0
        or not 0.0 < args.validation_fraction < 0.5
    ):
        parser.error("loss weights must be non-negative; scales/temperatures positive; state-similarity-weight in [0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    descriptor_staging = tempfile.TemporaryDirectory(
        prefix="episodic_descriptors_",
        dir=args.checkpoint.parent if args.checkpoint.parent.exists() else None,
    )
    descriptor_path = Path(descriptor_staging.name) / "descriptors.npy"
    with open_sequence_dataset(args.dataset) as dataset:
        descriptors = build_episode_descriptors(
            dataset,
            batch_size=args.batch_size,
            output_path=str(descriptor_path),
        )
        maid_uuids = dataset["maid_uuids"].astype(str)
        game_times = dataset["game_times"].astype(np.int64)
        rewards = dataset["rewards"].astype(np.float32)
        fingerprint = str(np.asarray(dataset["schema_fingerprint"]).item())
    sample_count, descriptor_size = descriptors.shape
    observation_size = (descriptor_size - 290) // 2
    if sample_count < 3:
        parser.error("at least three experiences are required for train/validation splitting")

    try:
        training_indices, validation_indices = split_episodes_by_maid_time(
            maid_uuids, game_times, validation_fraction=args.validation_fraction
        )
    except ValueError as error:
        parser.error(str(error))

    training_descriptors = descriptors[training_indices]
    del descriptors
    descriptor_staging.cleanup()
    training_rewards = rewards[training_indices]
    training_maid_uuids = maid_uuids[training_indices]
    training_game_times = game_times[training_indices]
    normalization_mean, normalization_std = fit_descriptor_normalizer(
        training_descriptors, minimum_std=args.minimum_feature_std
    )
    # Normalize the selected training matrix in place. Keeping both the raw
    # subset and a second normalized copy doubles the largest host allocation.
    training_descriptors -= normalization_mean[None, :]
    training_descriptors /= normalization_std[None, :]
    training_descriptor_bytes = training_descriptors.nbytes
    tensor = torch.from_numpy(training_descriptors)
    del training_descriptors
    reward_tensor = torch.from_numpy(np.tanh(training_rewards).astype(np.float32).reshape(-1, 1))
    loader = DataLoader(
        TensorDataset(tensor, reward_tensor),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    model = EpisodicMemoryAutoencoder(descriptor_size, args.latent_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    started = time.perf_counter()
    print(
        f"[EpisodicMemory] start samples={sample_count} train={len(training_indices)} "
        f"validation={len(validation_indices)} validation_fraction={args.validation_fraction:.3f} "
        f"split=per_maid_chronological "
        f"descriptor_size={descriptor_size} latent_size={args.latent_size} "
        f"epochs={args.epochs} device={device} "
        f"variance_weight={args.variance_weight} covariance_weight={args.covariance_weight} "
        f"contrastive_weight={args.contrastive_weight} reward_weight={args.reward_weight} "
        f"descriptor_bytes={training_descriptor_bytes} "
        f"tensor_bytes={tensor.numel() * tensor.element_size()} "
        f"{format_host_memory_metrics()}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        total_loss = 0.0
        reconstruction_total = 0.0
        variance_total = 0.0
        covariance_total = 0.0
        contrastive_total = 0.0
        reward_total = 0.0
        sample_total = 0
        for batch, reward_target in loader:
            batch = batch.to(device)
            reward_target = reward_target.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, latent = model(batch)
            reconstruction_loss = model.reconstruction_loss(reconstruction, batch)
            reward_prediction_loss = torch.nn.functional.mse_loss(
                model.predict_reward(latent), reward_target
            )
            if latent.shape[0] >= 2:
                contrastive_loss = semantic_contrastive_loss(
                    latent,
                    batch[:, :observation_size],
                    reward_target,
                    temperature=args.contrastive_temperature,
                    target_temperature=args.target_temperature,
                    reward_scale=args.reward_similarity_scale,
                    state_weight=args.state_similarity_weight,
                )
            else:
                contrastive_loss = latent.new_zeros(())
            if latent.shape[0] >= 2:
                variance_loss, covariance_loss = vicreg_regularization_loss(latent)
            else:
                variance_loss = latent.new_zeros(())
                covariance_loss = latent.new_zeros(())
            loss = (
                reconstruction_loss
                + args.variance_weight * variance_loss
                + args.covariance_weight * covariance_loss
                + args.contrastive_weight * contrastive_loss
                + args.reward_weight * reward_prediction_loss
            )
            loss.backward()
            optimizer.step()
            batch_count = batch.shape[0]
            total_loss += float(loss.detach()) * batch_count
            reconstruction_total += float(reconstruction_loss.detach()) * batch_count
            variance_total += float(variance_loss.detach()) * batch_count
            covariance_total += float(covariance_loss.detach()) * batch_count
            contrastive_total += float(contrastive_loss.detach()) * batch_count
            reward_total += float(reward_prediction_loss.detach()) * batch_count
            sample_total += batch_count
        print(
            f"[EpisodicMemory] epoch={epoch}/{args.epochs} "
            f"loss={total_loss / max(1, sample_total):.8f} "
            f"reconstruction={reconstruction_total / max(1, sample_total):.6f} "
            f"variance={variance_total / max(1, sample_total):.6f} "
            f"covariance={covariance_total / max(1, sample_total):.6f} "
            f"contrastive={contrastive_total / max(1, sample_total):.6f} "
            f"reward={reward_total / max(1, sample_total):.6f} "
            f"seconds={time.perf_counter() - epoch_started:.2f} "
            f"{format_host_memory_metrics()}",
            flush=True,
        )

    model.eval()
    # Preallocate the compact float16 bank and write each encoded batch directly.
    # A list of float32 batch arrays followed by concatenate temporarily held
    # both the complete float32 bank and the final float16 bank.
    vectors = np.empty((len(tensor), args.latent_size), dtype=np.float16)
    offset = 0
    with torch.inference_mode():
        export_loader = DataLoader(
            TensorDataset(tensor, reward_tensor),
            batch_size=args.batch_size,
            shuffle=False,
        )
        for batch, _ in export_loader:
            encoded = model.encode(batch.to(device)).cpu().numpy()
            batch_end = offset + encoded.shape[0]
            vectors[offset:batch_end] = encoded
            offset = batch_end
    if offset != len(tensor):
        raise RuntimeError(
            f"episodic memory export wrote {offset} of {len(tensor)} vectors"
        )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.memory.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "descriptor_size": model.descriptor_size,
            "latent_size": model.latent_size,
            "schema_fingerprint": fingerprint,
            "training_indices": training_indices.tolist(),
            "validation_indices": validation_indices.tolist(),
            "validation_fraction": args.validation_fraction,
            "split_strategy": "per_maid_chronological",
            "normalization_mean": normalization_mean.tolist(),
            "normalization_std": normalization_std.tolist(),
            "normalization_minimum_std": args.minimum_feature_std,
            "variance_weight": args.variance_weight,
            "covariance_weight": args.covariance_weight,
            "contrastive_weight": args.contrastive_weight,
            "reward_weight": args.reward_weight,
            "contrastive_temperature": args.contrastive_temperature,
            "target_temperature": args.target_temperature,
            "reward_similarity_scale": args.reward_similarity_scale,
            "state_similarity_weight": args.state_similarity_weight,
            "model_state_dict": model.state_dict(),
        },
        args.checkpoint,
    )
    np.savez_compressed(
        args.memory,
        vectors=vectors,
        maid_uuids=training_maid_uuids,
        game_times=training_game_times,
        rewards=training_rewards,
        sample_indices=training_indices,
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
