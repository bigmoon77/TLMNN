#!/usr/bin/env python3
"""Evaluate live-observation queries against a training-only episodic memory bank."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from episodic_memory import (
    ObservationQueryEncoder,
    normalize_descriptors,
    split_episodes_by_maid_time,
)
from evaluate_episodic_memory import (
    build_action_histograms,
    compute_reward_prediction_metrics,
)
from evaluate_episodic_memory_holdout import compute_holdout_retrieval_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--query-checkpoint", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query-index", type=int, help="validation-relative query index")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    with np.load(args.dataset, allow_pickle=False) as dataset:
        states = np.asarray(dataset["states"], dtype=np.float32)
        maid_uuids = dataset["maid_uuids"].astype(str)
        game_times = dataset["game_times"].astype(np.int64)
        rewards = np.asarray(dataset["rewards"], dtype=np.float32)
        action_histograms = build_action_histograms(dataset)
        fingerprint = str(np.asarray(dataset["schema_fingerprint"]).item())

    query_checkpoint = torch.load(args.query_checkpoint, map_location=device, weights_only=True)
    if int(query_checkpoint.get("format_version", 0)) < 2:
        parser.error("query checkpoint must use the reward-aware current-observation format")
    if query_checkpoint.get("schema_fingerprint") != fingerprint:
        parser.error("dataset and query checkpoint schema fingerprints differ")
    if query_checkpoint.get("split_strategy") != "per_maid_chronological":
        parser.error("query checkpoint does not use chronological holdout splitting")
    try:
        expected_training, expected_validation = split_episodes_by_maid_time(
            maid_uuids,
            game_times,
            validation_fraction=float(query_checkpoint["validation_fraction"]),
        )
    except (KeyError, ValueError) as error:
        parser.error(f"cannot reproduce query checkpoint split: {error}")
    training_indices = np.asarray(query_checkpoint["training_indices"], dtype=np.int64)
    validation_indices = np.asarray(query_checkpoint["validation_indices"], dtype=np.int64)
    if not np.array_equal(training_indices, expected_training):
        parser.error("query checkpoint training split does not match dataset chronology")
    if not np.array_equal(validation_indices, expected_validation):
        parser.error("query checkpoint validation split does not match dataset chronology")
    if np.any(training_indices < 0) or np.any(training_indices >= states.shape[0]):
        parser.error("query checkpoint training indices are outside the dataset")
    if np.any(validation_indices < 0) or np.any(validation_indices >= states.shape[0]):
        parser.error("query checkpoint validation indices are outside the dataset")
    if np.intersect1d(training_indices, validation_indices).size:
        parser.error("training and validation indices overlap")
    if int(query_checkpoint["observation_size"]) != states.shape[1]:
        parser.error("observation size does not match query checkpoint")

    with np.load(args.memory, allow_pickle=False) as memory:
        bank_vectors = memory["vectors"].astype(np.float32)
        bank_rewards = memory["rewards"].astype(np.float32)
        bank_indices = memory["sample_indices"].astype(np.int64)
        bank_maid_uuids = memory["maid_uuids"].astype(str)
        bank_game_times = memory["game_times"].astype(np.int64)
        memory_fingerprint = str(np.asarray(memory["schema_fingerprint"]).item())

    if memory_fingerprint != fingerprint:
        parser.error("dataset and memory bank schema fingerprints differ")
    if not np.array_equal(bank_indices, training_indices):
        parser.error("memory bank does not exactly match the query encoder training split")
    if not np.array_equal(bank_maid_uuids, maid_uuids[training_indices]):
        parser.error("memory bank maid metadata does not match training indices")
    if not np.array_equal(bank_game_times, game_times[training_indices]):
        parser.error("memory bank game-time metadata does not match training indices")
    if not np.allclose(bank_rewards, rewards[training_indices], rtol=0.0, atol=1.0e-6):
        parser.error("memory bank reward metadata does not match training indices")
    if bank_vectors.shape != (training_indices.size, int(query_checkpoint["latent_size"])):
        parser.error("memory bank shape does not match query checkpoint")

    state_mean = np.asarray(query_checkpoint["normalization_mean"], dtype=np.float32)
    state_std = np.asarray(query_checkpoint["normalization_std"], dtype=np.float32)
    normalized_states = normalize_descriptors(states, state_mean, state_std)
    model = ObservationQueryEncoder(
        observation_size=int(query_checkpoint["observation_size"]),
        latent_size=int(query_checkpoint["latent_size"]),
    ).to(device)
    model.load_state_dict(query_checkpoint["model_state_dict"], strict=True)
    model.eval()

    with torch.inference_mode():
        query_tensor = torch.from_numpy(normalized_states[validation_indices]).to(device)
        query_latents = []
        query_reward_predictions = []
        for start in range(0, query_tensor.shape[0], 256):
            latent_batch = model(query_tensor[start:start + 256])
            query_latents.append(latent_batch.cpu())
            query_reward_predictions.append(
                model.predict_reward(latent_batch).cpu().numpy()
            )
        query_vectors = torch.cat(query_latents, dim=0).to(device)
        query_reward_predictions = np.concatenate(query_reward_predictions, axis=0)
        bank_tensor = torch.from_numpy(bank_vectors).to(device)
        normalized_bank = torch.nn.functional.normalize(bank_tensor, p=2, dim=1, eps=1.0e-8)
        similarities = (query_vectors @ normalized_bank.transpose(0, 1)).cpu().numpy()

    reward_metrics = compute_reward_prediction_metrics(
        query_reward_predictions, rewards[validation_indices]
    )
    metrics, neighbors, similarities = compute_holdout_retrieval_metrics(
        similarities,
        rewards[validation_indices],
        bank_rewards,
        action_histograms[validation_indices],
        action_histograms[training_indices],
        args.top_k,
    )
    print(
        f"[ObservationQueryEval] train_samples={training_indices.size} "
        f"validation_samples={validation_indices.size} "
        f"query_source=current_observation_only device={device}"
    )
    print(
        "[ObservationQueryEval] validation_reward_prediction "
        + " ".join(f"{name}={value:.6f}" for name, value in reward_metrics.items())
    )
    print(
        f"[ObservationQueryEval] neighbor_similarity_mean={metrics['neighbor_similarity_mean']:.6f} "
        f"retrieved_reward_mean={metrics['retrieved_reward_mean']:.6f} "
        f"validation_reward_mean={metrics['validation_reward_mean']:.6f}"
    )
    print(
        f"[ObservationQueryEval] retrieved_positive_reward_rate={metrics['retrieved_positive_reward_rate']:.4f} "
        f"validation_positive_reward_rate={metrics['validation_positive_reward_rate']:.4f} "
        f"action_histogram_cosine_mean={metrics['action_histogram_cosine_mean']:.6f}"
    )
    print(
        f"[ObservationQueryEval] random_baseline_reward_mean={metrics['random_neighbor_reward_mean']:.6f} "
        f"positive_rate={metrics['random_neighbor_positive_reward_rate']:.4f} "
        f"action_histogram_cosine_mean={metrics['random_neighbor_action_histogram_cosine_mean']:.6f}"
    )

    if args.query_index is not None:
        if not 0 <= args.query_index < validation_indices.size:
            parser.error(f"--query-index must be between 0 and {validation_indices.size - 1}")
        source_index = int(validation_indices[args.query_index])
        print(
            f"[ObservationQueryEval] query validation_index={args.query_index} "
            f"dataset_index={source_index} maid={maid_uuids[source_index]} "
            f"game_time={game_times[source_index]} reward={rewards[source_index]:.6f}"
        )
        for rank, bank_index in enumerate(neighbors[args.query_index], start=1):
            dataset_index = int(training_indices[bank_index])
            print(
                f"[ObservationQueryEval] neighbor rank={rank} dataset_index={dataset_index} "
                f"similarity={similarities[args.query_index, bank_index]:.6f} "
                f"maid={maid_uuids[dataset_index]} game_time={game_times[dataset_index]} "
                f"reward={rewards[dataset_index]:.6f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
