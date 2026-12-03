#!/usr/bin/env python3
"""Train a reward-aware episodic memory using current observations only."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from training_telemetry import format_device_memory_metrics, reset_peak_device_memory

from episodic_memory import (
    ObservationQueryTwoHeadEncoder,
    fit_descriptor_normalizer,
    normalize_descriptors,
    semantic_contrastive_loss,
    split_episodes_by_maid_time,
    fit_reward_transform_scale,
    transform_reward_targets,
)


def encode_observations(
    model: ObservationQueryTwoHeadEncoder,
    observations: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Encode observations into the exact vector space used by live queries."""
    parts: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, indices.size, batch_size):
            batch_indices = indices[start:start + batch_size]
            batch = torch.from_numpy(observations[batch_indices]).to(device)
            parts.append(model(batch).cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory-output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--reward-weight", type=float, default=1.0)
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--contrastive-temperature", type=float, default=0.1)
    parser.add_argument("--target-temperature", type=float, default=0.2)
    parser.add_argument(
        "--state-similarity-weight", type=float, default=0.75,
        help="weight of state similarity in retrieval targets; the remainder uses reward similarity",
    )
    parser.add_argument(
        "--reward-similarity-scale", type=float, default=0.25,
        help="distance scale for transformed-reward similarity in retrieval targets",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 2 or args.learning_rate <= 0.0:
        parser.error("epochs and learning-rate must be positive; batch-size must be at least 2")
    if args.reward_weight < 0.0 or args.contrastive_weight < 0.0:
        parser.error("loss weights must be non-negative")
    if not 0.0 <= args.state_similarity_weight <= 1.0:
        parser.error("--state-similarity-weight must be between zero and one")
    if args.reward_similarity_scale <= 0.0:
        parser.error("--reward-similarity-scale must be positive")
    if not 0.0 < args.validation_fraction < 0.5:
        parser.error("--validation-fraction must be between zero and 0.5")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    with np.load(args.dataset, allow_pickle=False) as dataset:
        states = np.asarray(dataset["states"], dtype=np.float32)
        rewards = np.asarray(dataset["rewards"], dtype=np.float32).reshape(-1)
        maid_uuids = dataset["maid_uuids"].astype(str)
        game_times = np.asarray(dataset["game_times"], dtype=np.int64)
        fingerprint = str(np.asarray(dataset["schema_fingerprint"]).item())

    if states.ndim != 2 or states.shape[0] != rewards.size:
        parser.error("states and rewards have incompatible dimensions")
    if not np.isfinite(states).all() or not np.isfinite(rewards).all():
        parser.error("dataset contains non-finite values")
    try:
        training_indices, validation_indices = split_episodes_by_maid_time(
            maid_uuids, game_times, validation_fraction=args.validation_fraction
        )
    except ValueError as error:
        parser.error(f"cannot create chronological holdout split: {error}")

    training_states = states[training_indices]
    state_mean, state_std = fit_descriptor_normalizer(training_states)
    normalized_states = normalize_descriptors(states, state_mean, state_std)
    reward_transform_scale = fit_reward_transform_scale(rewards[training_indices])
    reward_targets = transform_reward_targets(rewards, reward_transform_scale)

    train_inputs = torch.from_numpy(normalized_states[training_indices])
    train_rewards = torch.from_numpy(reward_targets[training_indices, None])
    train_states = torch.from_numpy(normalized_states[training_indices])
    loader = DataLoader(
        TensorDataset(train_inputs, train_rewards, train_states),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )

    model = ObservationQueryTwoHeadEncoder(
        observation_size=states.shape[1],
        latent_size=64,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    reset_peak_device_memory(device)
    started = time.perf_counter()
    print(
        f"[ObservationQueryTwoHead] start train={training_indices.size} "
        f"validation={validation_indices.size} observation_size={states.shape[1]} "
        f"latent_size={model.latent_size} epochs={args.epochs} device={device} "
        f"objective=independent_state_retrieval_reward_prediction "
        f"reward_transform=log_tanh reward_transform_scale={reward_transform_scale:.6f} "
        f"state_similarity_weight={args.state_similarity_weight:.3f} "
        f"reward_similarity_scale={args.reward_similarity_scale:.3f}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_reward_loss = 0.0
        total_contrastive_loss = 0.0
        total_reward_mae = 0.0
        batch_count = 0
        for input_batch, reward_batch, state_batch in loader:
            input_batch = input_batch.to(device)
            reward_batch = reward_batch.to(device)
            state_batch = state_batch.to(device)
            latent = model(input_batch)
            reward_prediction = model.predict_reward(input_batch)
            reward_loss = torch.nn.functional.mse_loss(reward_prediction, reward_batch)
            if latent.shape[0] >= 2:
                contrastive_loss = semantic_contrastive_loss(
                    latent,
                    state_batch,
                    reward_batch,
                    temperature=args.contrastive_temperature,
                    target_temperature=args.target_temperature,
                    reward_scale=args.reward_similarity_scale,
                    state_weight=args.state_similarity_weight,
                )
            else:
                contrastive_loss = latent.new_zeros(())
            loss = (
                args.reward_weight * reward_loss
                + args.contrastive_weight * contrastive_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach().item())
            total_reward_loss += float(reward_loss.detach().item())
            total_contrastive_loss += float(contrastive_loss.detach().item())
            total_reward_mae += float(
                torch.mean(torch.abs(reward_prediction.detach() - reward_batch)).item()
            )
            batch_count += 1
        print(
            f"[ObservationQueryTwoHead] epoch={epoch} "
            f"loss={total_loss / batch_count:.6f} "
            f"reward_loss={total_reward_loss / batch_count:.6f} "
            f"contrastive_loss={total_contrastive_loss / batch_count:.6f} "
            f"reward_mae={total_reward_mae / batch_count:.6f} "
            f"seconds={time.perf_counter() - started:.2f} "
            f"{format_device_memory_metrics(device)}",
            flush=True,
        )

    training_vectors = encode_observations(
        model, normalized_states, training_indices, device, args.batch_size
    )
    validation_vectors = encode_observations(
        model, normalized_states, validation_indices, device, args.batch_size
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.memory_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 4,
            "model_architecture": "independent_state_reward_heads",
            "schema_fingerprint": fingerprint,
            "observation_size": int(states.shape[1]),
            "latent_size": int(model.latent_size),
            "training_indices": training_indices.tolist(),
            "validation_indices": validation_indices.tolist(),
            "split_strategy": "per_maid_chronological",
            "validation_fraction": args.validation_fraction,
            "normalization_mean": state_mean.tolist(),
            "normalization_std": state_std.tolist(),
            "reward_transform_scale": reward_transform_scale,
            "model_state_dict": model.state_dict(),
            "training": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "reward_weight": args.reward_weight,
                "contrastive_weight": args.contrastive_weight,
                "contrastive_temperature": args.contrastive_temperature,
                "target_temperature": args.target_temperature,
                "reward_similarity_scale": args.reward_similarity_scale,
                "objective": "state_reward_semantic_contrastive_plus_independent_reward_head",
                "state_similarity_weight": args.state_similarity_weight,
                "reward_transform": "signed_log1p_tanh",
                "reward_transform_scale": reward_transform_scale,
            },
        },
        args.output,
    )
    np.savez_compressed(
        args.memory_output,
        vectors=training_vectors,
        maid_uuids=maid_uuids[training_indices],
        game_times=game_times[training_indices],
        rewards=rewards[training_indices],
        sample_indices=training_indices,
        schema_fingerprint=np.asarray(fingerprint),
    )
    print(
        f"[ObservationQueryTwoHead] validation_vectors={validation_vectors.shape[0]} "
        f"saved={args.output} memory={args.memory_output} "
        f"memory_bytes={args.memory_output.stat().st_size} "
        f"total_seconds={time.perf_counter() - started:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
