#!/usr/bin/env python3
"""Evaluate held-out episodic-memory retrieval against a training-only memory bank."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from episodic_memory import (
    EpisodicMemoryAutoencoder,
    build_episode_descriptors,
    normalize_descriptors,
    split_episodes_by_maid_time,
)
from evaluate_episodic_memory import (
    build_action_histograms,
    compute_reconstruction_metrics,
    compute_reward_prediction_metrics,
)


def top_k_cross_indices(similarities: np.ndarray, top_k: int) -> np.ndarray:
    """Return sorted training-bank indices for each validation query."""
    values = np.asarray(similarities, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] == 0 or top_k <= 0:
        raise ValueError("similarities must be a non-empty matrix and top_k must be positive")
    count = min(top_k, values.shape[1])
    candidates = np.argpartition(-values, count - 1, axis=1)[:, :count]
    rows = np.arange(values.shape[0])[:, None]
    order = np.argsort(-values[rows, candidates], axis=1)
    return candidates[rows, order]


def compute_holdout_retrieval_metrics(
    similarities: np.ndarray,
    query_rewards: np.ndarray,
    bank_rewards: np.ndarray,
    query_action_histograms: np.ndarray,
    bank_action_histograms: np.ndarray,
    top_k: int,
    seed: int = 11,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Compare nearest training episodes with a deterministic random-bank baseline."""
    query_reward_values = np.asarray(query_rewards, dtype=np.float32).reshape(-1)
    bank_reward_values = np.asarray(bank_rewards, dtype=np.float32).reshape(-1)
    query_actions = np.asarray(query_action_histograms, dtype=np.float32)
    bank_actions = np.asarray(bank_action_histograms, dtype=np.float32)
    matrix = np.asarray(similarities, dtype=np.float32)
    if matrix.shape != (query_reward_values.size, bank_reward_values.size):
        raise ValueError("similarity matrix dimensions do not match reward arrays")
    if query_actions.shape[0] != query_reward_values.size or bank_actions.shape[0] != bank_reward_values.size:
        raise ValueError("action histogram counts do not match reward arrays")
    if query_reward_values.size == 0 or bank_reward_values.size == 0 or top_k <= 0:
        raise ValueError("holdout retrieval requires non-empty query and bank sets")

    neighbors = top_k_cross_indices(matrix, top_k)
    row_indices = np.arange(query_reward_values.size)[:, None]
    retrieved_rewards = bank_reward_values[neighbors]
    retrieved_actions = bank_actions[neighbors]
    action_similarities = np.sum(
        retrieved_actions * query_actions[:, None, :], axis=2
    )
    rng = np.random.default_rng(seed)
    random_neighbors = np.empty_like(neighbors)
    for row in range(query_reward_values.size):
        random_neighbors[row] = rng.choice(
            bank_reward_values.size, size=neighbors.shape[1], replace=False
        )
    random_rewards = bank_reward_values[random_neighbors]
    random_actions = bank_actions[random_neighbors]
    random_action_similarities = np.sum(
        random_actions * query_actions[:, None, :], axis=2
    )
    metrics = {
        "retrieved_reward_mean": float(np.mean(retrieved_rewards)),
        "validation_reward_mean": float(np.mean(query_reward_values)),
        "retrieved_positive_reward_rate": float(np.mean(retrieved_rewards > 0.0)),
        "validation_positive_reward_rate": float(np.mean(query_reward_values > 0.0)),
        "action_histogram_cosine_mean": float(np.mean(action_similarities)),
        "random_neighbor_reward_mean": float(np.mean(random_rewards)),
        "random_neighbor_positive_reward_rate": float(np.mean(random_rewards > 0.0)),
        "random_neighbor_action_histogram_cosine_mean": float(np.mean(random_action_similarities)),
        "neighbor_similarity_mean": float(np.mean(matrix[row_indices, neighbors])),
    }
    return metrics, neighbors, matrix


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query-index", type=int, help="validation-relative query index to print")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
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
        descriptors = build_episode_descriptors(dataset)
        fingerprint = str(np.asarray(dataset["schema_fingerprint"]).item())
        maid_uuids = dataset["maid_uuids"].astype(str)
        game_times = dataset["game_times"].astype(np.int64)
        rewards = dataset["rewards"].astype(np.float32)
        action_histograms = build_action_histograms(dataset)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get("schema_fingerprint") != fingerprint:
        parser.error("dataset and checkpoint schema fingerprints differ")
    if int(checkpoint["descriptor_size"]) != descriptors.shape[1]:
        parser.error("dataset descriptor size does not match checkpoint")
    if checkpoint.get("split_strategy") != "per_maid_chronological":
        parser.error("checkpoint does not contain a supported chronological holdout split")

    try:
        training_indices, validation_indices = split_episodes_by_maid_time(
            maid_uuids,
            game_times,
            validation_fraction=float(checkpoint["validation_fraction"]),
        )
    except (KeyError, ValueError) as error:
        parser.error(f"cannot reproduce checkpoint split: {error}")
    if training_indices.tolist() != checkpoint.get("training_indices"):
        parser.error("recomputed training split differs from checkpoint metadata")
    if validation_indices.tolist() != checkpoint.get("validation_indices"):
        parser.error("recomputed validation split differs from checkpoint metadata")

    with np.load(args.memory, allow_pickle=False) as memory:
        bank_vectors = memory["vectors"].astype(np.float32)
        bank_maid_uuids = memory["maid_uuids"].astype(str)
        bank_game_times = memory["game_times"].astype(np.int64)
        bank_rewards = memory["rewards"].astype(np.float32)
        bank_indices = memory["sample_indices"].astype(np.int64)
        memory_fingerprint = str(np.asarray(memory["schema_fingerprint"]).item())

    if memory_fingerprint != fingerprint:
        parser.error("dataset and memory-bank schema fingerprints differ")
    if not np.array_equal(bank_indices, training_indices):
        parser.error("memory bank does not contain exactly the training split in dataset order")
    if not np.array_equal(bank_maid_uuids, maid_uuids[training_indices]):
        parser.error("memory bank maid UUID metadata does not match training split")
    if not np.array_equal(bank_game_times, game_times[training_indices]):
        parser.error("memory bank game-time metadata does not match training split")
    if not np.allclose(bank_rewards, rewards[training_indices], rtol=0.0, atol=1.0e-6):
        parser.error("memory bank rewards do not match training split")
    if bank_vectors.shape != (training_indices.size, int(checkpoint["latent_size"])):
        parser.error("memory bank dimensions do not match checkpoint/training split")

    normalization_mean = np.asarray(checkpoint["normalization_mean"], dtype=np.float32)
    normalization_std = np.asarray(checkpoint["normalization_std"], dtype=np.float32)
    normalized_descriptors = normalize_descriptors(
        descriptors, normalization_mean, normalization_std
    )
    model = EpisodicMemoryAutoencoder(
        descriptor_size=int(checkpoint["descriptor_size"]),
        latent_size=int(checkpoint["latent_size"]),
    ).to(device)
    checkpoint_state = checkpoint["model_state_dict"]
    if not any(name.startswith("reward_predictor.") for name in checkpoint_state):
        parser.error("holdout evaluation requires a reward-aware episodic-memory checkpoint")
    model.load_state_dict(checkpoint_state, strict=True)
    model.eval()

    def encode_indices(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        latent_parts: list[np.ndarray] = []
        reconstruction_parts: list[np.ndarray] = []
        reward_parts: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, indices.size, 256):
                batch_indices = indices[start:start + 256]
                batch = torch.from_numpy(normalized_descriptors[batch_indices]).to(device)
                reconstruction, latent = model(batch)
                latent_parts.append(latent.cpu().numpy())
                reconstruction_parts.append(reconstruction.cpu().numpy())
                reward_parts.append(model.predict_reward(latent).cpu().numpy())
        return (
            np.concatenate(latent_parts, axis=0).astype(np.float32),
            np.concatenate(reconstruction_parts, axis=0).astype(np.float32),
            np.concatenate(reward_parts, axis=0).astype(np.float32),
        )

    train_latents, _, _ = encode_indices(training_indices)
    validation_latents, validation_reconstructions, validation_reward_predictions = encode_indices(
        validation_indices
    )
    stored_norms = np.linalg.norm(bank_vectors, axis=1)
    encoded_norms = np.linalg.norm(train_latents, axis=1)
    valid_norms = (stored_norms > 1.0e-8) & (encoded_norms > 1.0e-8)
    if not np.any(valid_norms):
        parser.error("all training memory vectors have near-zero magnitude")
    stored_normalized = bank_vectors / np.maximum(stored_norms[:, None], 1.0e-8)
    encoded_normalized = train_latents / np.maximum(encoded_norms[:, None], 1.0e-8)
    bank_consistency = np.sum(stored_normalized * encoded_normalized, axis=1)

    torch_queries = torch.from_numpy(validation_latents).to(device)
    torch_bank = torch.from_numpy(bank_vectors).to(device)
    normalized_queries = torch.nn.functional.normalize(torch_queries, p=2, dim=1, eps=1.0e-8)
    normalized_bank = torch.nn.functional.normalize(torch_bank, p=2, dim=1, eps=1.0e-8)
    similarities = (normalized_queries @ normalized_bank.transpose(0, 1)).cpu().numpy()

    validation_rewards = rewards[validation_indices]
    validation_actions = action_histograms[validation_indices]
    training_actions = action_histograms[training_indices]
    retrieval_metrics, neighbors, similarities = compute_holdout_retrieval_metrics(
        similarities,
        validation_rewards,
        bank_rewards,
        validation_actions,
        training_actions,
        args.top_k,
    )
    reward_metrics = compute_reward_prediction_metrics(
        validation_reward_predictions, validation_rewards
    )
    observation_size = (descriptors.shape[1] - 290) // 2
    reconstruction_metrics = compute_reconstruction_metrics(
        descriptors[validation_indices],
        validation_reconstructions * normalization_std[None, :] + normalization_mean[None, :],
        observation_size,
    )

    print(
        f"[EpisodicMemoryHoldout] train_samples={training_indices.size} "
        f"validation_samples={validation_indices.size} "
        f"split=per_maid_chronological validation_fraction={checkpoint['validation_fraction']:.3f} "
        f"device={device}"
    )
    print(
        f"[EpisodicMemoryHoldout] bank_consistency_cosine_mean={float(np.mean(bank_consistency)):.6f} "
        f"min={float(np.min(bank_consistency)):.6f}"
    )
    print(
        "[EpisodicMemoryHoldout] validation_reward_prediction "
        + " ".join(f"{name}={value:.6f}" for name, value in reward_metrics.items())
    )
    print(
        "[EpisodicMemoryHoldout] validation_reconstruction_mse "
        + " ".join(f"{name}={value:.8f}" for name, value in reconstruction_metrics.items())
    )
    print(
        f"[EpisodicMemoryHoldout] neighbor_similarity_mean={retrieval_metrics['neighbor_similarity_mean']:.6f} "
        f"retrieved_reward_mean={retrieval_metrics['retrieved_reward_mean']:.6f} "
        f"validation_reward_mean={retrieval_metrics['validation_reward_mean']:.6f}"
    )
    print(
        f"[EpisodicMemoryHoldout] retrieved_positive_reward_rate={retrieval_metrics['retrieved_positive_reward_rate']:.4f} "
        f"validation_positive_reward_rate={retrieval_metrics['validation_positive_reward_rate']:.4f} "
        f"action_histogram_cosine_mean={retrieval_metrics['action_histogram_cosine_mean']:.6f}"
    )
    print(
        f"[EpisodicMemoryHoldout] random_baseline_reward_mean={retrieval_metrics['random_neighbor_reward_mean']:.6f} "
        f"positive_rate={retrieval_metrics['random_neighbor_positive_reward_rate']:.4f} "
        f"action_histogram_cosine_mean={retrieval_metrics['random_neighbor_action_histogram_cosine_mean']:.6f}"
    )

    if args.query_index is not None:
        if not 0 <= args.query_index < validation_indices.size:
            parser.error(
                f"--query-index must be between 0 and {validation_indices.size - 1} "
                "(validation-relative index)"
            )
        query_index = args.query_index
        source_index = int(validation_indices[query_index])
        print(
            f"[EpisodicMemoryHoldout] query validation_index={query_index} dataset_index={source_index} "
            f"maid={maid_uuids[source_index]} game_time={game_times[source_index]} "
            f"reward={rewards[source_index]:.6f}"
        )
        for rank, bank_index in enumerate(neighbors[query_index], start=1):
            dataset_index = int(training_indices[bank_index])
            print(
                f"[EpisodicMemoryHoldout] neighbor rank={rank} dataset_index={dataset_index} "
                f"similarity={similarities[query_index, bank_index]:.6f} "
                f"maid={maid_uuids[dataset_index]} game_time={game_times[dataset_index]} "
                f"reward={rewards[dataset_index]:.6f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
