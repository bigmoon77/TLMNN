#!/usr/bin/env python3
"""Evaluate leave-one-out retrieval quality for the offline episodic-memory bank."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from episodic_memory import (
    MAX_STEPS,
    EpisodicMemoryAutoencoder,
    build_episode_descriptors,
    denormalize_descriptors,
    normalize_descriptors,
    transform_reward_targets,
    ACTION_TYPE_COUNT,
)


def scalar_string(value: np.ndarray) -> str:
    return str(np.asarray(value).item())


def build_action_histograms(dataset: object) -> np.ndarray:
    action_types = np.asarray(dataset["action_types"], dtype=np.int64)
    action_mask = np.asarray(dataset["action_mask"], dtype=np.bool_)
    histograms = np.zeros((action_types.shape[0], ACTION_TYPE_COUNT), dtype=np.float32)
    for action_id in range(ACTION_TYPE_COUNT):
        histograms[:, action_id] = np.sum(
            (action_types == action_id) & action_mask, axis=1
        )
    totals = np.sum(histograms, axis=1, keepdims=True)
    histograms = histograms / np.maximum(totals, 1.0)
    norms = np.linalg.norm(histograms, axis=1, keepdims=True)
    return histograms / np.maximum(norms, 1.0e-8)


def top_k_indices(similarities: np.ndarray, query_index: int, top_k: int) -> np.ndarray:
    row = similarities[query_index].copy()
    row[query_index] = -np.inf
    count = min(top_k, row.shape[0] - 1)
    candidates = np.argpartition(-row, count - 1)[:count]
    return candidates[np.argsort(-row[candidates])]



def compute_latent_statistics(vectors: np.ndarray, pair_sample_count: int = 100_000, seed: int = 7) -> dict[str, float | int]:
    """Measure latent spread, effective dimensionality, and random-pair similarity."""
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] == 0:
        raise ValueError("latent vectors must be a 2D array with at least two rows")
    if not np.isfinite(values).all() or pair_sample_count <= 0:
        raise ValueError("latent vectors must be finite and pair_sample_count positive")
    norms = np.linalg.norm(values, axis=1)
    normalized = values / np.maximum(norms[:, None], 1.0e-8)
    dimension_std = np.std(values, axis=0)
    centered = torch.from_numpy(values - np.mean(values, axis=0, keepdims=True))
    covariance = centered.transpose(0, 1).matmul(centered) / max(1, values.shape[0] - 1)
    eigenvalues = torch.clamp(torch.linalg.eigvalsh(covariance), min=0.0).numpy()
    eigenvalue_sum = float(np.sum(eigenvalues))
    effective_rank = eigenvalue_sum ** 2 / max(float(np.sum(eigenvalues ** 2)), 1.0e-20)
    rng = np.random.default_rng(seed)
    first = rng.integers(0, values.shape[0], size=pair_sample_count)
    second = rng.integers(0, values.shape[0] - 1, size=pair_sample_count)
    second += second >= first
    pair_cosines = np.sum(normalized[first] * normalized[second], axis=1)
    return {
        "latent_norm_mean": float(np.mean(norms)),
        "latent_norm_std": float(np.std(norms)),
        "latent_dimension_std_mean": float(np.mean(dimension_std)),
        "latent_dimension_std_min": float(np.min(dimension_std)),
        "latent_dimension_std_max": float(np.max(dimension_std)),
        "latent_active_dimensions": int(np.count_nonzero(dimension_std > max(float(np.max(dimension_std)) * 1.0e-3, 1.0e-8))),
        "latent_effective_rank": float(effective_rank),
        "random_pair_cosine_mean": float(np.mean(pair_cosines)),
        "random_pair_cosine_std": float(np.std(pair_cosines)),
        "random_pair_cosine_p95": float(np.percentile(pair_cosines, 95)),
        "random_pair_cosine_p99": float(np.percentile(pair_cosines, 99)),
    }


def compute_reward_prediction_metrics(
    predictions: np.ndarray,
    rewards: np.ndarray,
    reward_transform_scale: float | None = None,
) -> dict[str, float]:
    """Compare reward-head predictions using the checkpoint target transform."""
    predicted = np.asarray(predictions, dtype=np.float32).reshape(-1)
    reward_values = np.asarray(rewards, dtype=np.float32).reshape(-1)
    targets = (
        np.tanh(reward_values)
        if reward_transform_scale is None
        else transform_reward_targets(reward_values, reward_transform_scale)
    )
    if predicted.shape != targets.shape or predicted.size == 0:
        raise ValueError("reward predictions and targets must be non-empty matching arrays")
    errors = predicted - targets
    correlation = 0.0
    if float(np.std(predicted)) > 1.0e-8 and float(np.std(targets)) > 1.0e-8:
        predicted_centered = predicted - float(np.mean(predicted))
        targets_centered = targets - float(np.mean(targets))
        covariance = float(np.mean(predicted_centered * targets_centered))
        denominator = float(np.sqrt(
            np.mean(predicted_centered ** 2) * np.mean(targets_centered ** 2)
        ))
        correlation = covariance / max(denominator, 1.0e-12)
    baseline = np.full_like(targets, float(np.mean(targets)))
    return {
        "reward_prediction_mae": float(np.mean(np.abs(errors))),
        "reward_prediction_rmse": float(np.sqrt(np.mean(errors ** 2))),
        "reward_prediction_correlation": correlation,
        "reward_mean_baseline_mae": float(np.mean(np.abs(baseline - targets))),
    }


def compute_reconstruction_metrics(descriptors: np.ndarray, reconstruction: np.ndarray, observation_size: int) -> dict[str, float]:
    """Report reconstruction error for each semantic section of an episode descriptor."""
    target = np.asarray(descriptors, dtype=np.float32)
    predicted = np.asarray(reconstruction, dtype=np.float32)
    action_end = 2 * observation_size + MAX_STEPS * 9
    if target.ndim != 2 or target.shape != predicted.shape or observation_size <= 0 or action_end + 2 != target.shape[1]:
        raise ValueError("descriptor shapes do not match the expected episode layout")
    sections = {
        "state": (0, observation_size),
        "next_state": (observation_size, 2 * observation_size),
        "actions": (2 * observation_size, action_end),
        "reward": (action_end, action_end + 1),
        "terminal": (action_end + 1, action_end + 2),
    }
    return {
        name: float(np.mean((predicted[:, start:end] - target[:, start:end]) ** 2))
        for name, (start, end) in sections.items()
    }


def compute_random_neighbor_baseline(rewards: np.ndarray, action_histograms: np.ndarray, top_k: int, seed: int = 11) -> dict[str, float]:
    """Estimate reward/action metrics for uniformly random leave-one-out neighbors."""
    reward_values = np.asarray(rewards, dtype=np.float32)
    histograms = np.asarray(action_histograms, dtype=np.float32)
    if reward_values.ndim != 1 or histograms.ndim != 2 or histograms.shape[0] != reward_values.shape[0]:
        raise ValueError("reward and action histogram sample counts must match")
    if reward_values.shape[0] < 2 or top_k <= 0:
        raise ValueError("random baseline requires at least two samples and positive top_k")
    count = min(top_k, reward_values.shape[0] - 1)
    rng = np.random.default_rng(seed)
    selected_rewards = np.empty((reward_values.shape[0], count), dtype=np.float32)
    selected_action_similarities = np.empty_like(selected_rewards)
    all_indices = np.arange(reward_values.shape[0])
    for query_index in range(reward_values.shape[0]):
        candidates = np.concatenate((all_indices[:query_index], all_indices[query_index + 1:]))
        selected = rng.choice(candidates, size=count, replace=False)
        selected_rewards[query_index] = reward_values[selected]
        selected_action_similarities[query_index] = np.sum(
            histograms[selected] * histograms[query_index][None, :], axis=1
        )
    return {
        "random_neighbor_reward_mean": float(np.mean(selected_rewards)),
        "random_neighbor_positive_reward_rate": float(np.mean(selected_rewards > 0.0)),
        "random_neighbor_action_histogram_cosine_mean": float(np.mean(selected_action_similarities)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query-index", type=int, help="print detailed neighbors for one sample")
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
        dataset_fingerprint = scalar_string(dataset["schema_fingerprint"])
        dataset_maid_uuids = dataset["maid_uuids"].astype(str)
        dataset_game_times = dataset["game_times"].astype(np.int64)
        dataset_rewards = dataset["rewards"].astype(np.float32)
        action_histograms = build_action_histograms(dataset)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint["schema_fingerprint"] != dataset_fingerprint:
        parser.error("dataset and autoencoder checkpoint schema fingerprints differ")
    if int(checkpoint["descriptor_size"]) != descriptors.shape[1]:
        parser.error("dataset descriptor size does not match autoencoder checkpoint")

    with np.load(args.memory, allow_pickle=False) as memory:
        vectors = memory["vectors"].astype(np.float32)
        memory_maid_uuids = memory["maid_uuids"].astype(str)
        memory_game_times = memory["game_times"].astype(np.int64)
        memory_rewards = memory["rewards"].astype(np.float32)
        memory_fingerprint = scalar_string(memory["schema_fingerprint"])

    sample_count = descriptors.shape[0]
    if sample_count < 2:
        parser.error("at least two episodes are required for leave-one-out evaluation")
    if memory_fingerprint != dataset_fingerprint:
        parser.error("dataset and latent memory schema fingerprints differ")
    if vectors.shape != (sample_count, int(checkpoint["latent_size"])):
        parser.error("latent memory shape does not match dataset/checkpoint")
    if not np.array_equal(memory_maid_uuids, dataset_maid_uuids):
        parser.error("latent memory maid UUID order does not match dataset")
    if not np.array_equal(memory_game_times, dataset_game_times):
        parser.error("latent memory game-time order does not match dataset")
    if not np.allclose(memory_rewards, dataset_rewards, rtol=0.0, atol=1.0e-6):
        parser.error("latent memory rewards do not match dataset")

    model = EpisodicMemoryAutoencoder(
        descriptor_size=int(checkpoint["descriptor_size"]),
        latent_size=int(checkpoint["latent_size"]),
    ).to(device)
    checkpoint_state = checkpoint["model_state_dict"]
    has_reward_head = any(name.startswith("reward_predictor.") for name in checkpoint_state)
    model.load_state_dict(checkpoint_state, strict=False)
    normalization_mean = checkpoint.get("normalization_mean")
    normalization_std = checkpoint.get("normalization_std")
    if normalization_mean is None or normalization_std is None:
        normalized_descriptors = descriptors
        print("[EpisodicMemoryEval] normalization=legacy_identity")
    else:
        normalized_descriptors = normalize_descriptors(
            descriptors,
            np.asarray(normalization_mean, dtype=np.float32),
            np.asarray(normalization_std, dtype=np.float32),
        )
        print("[EpisodicMemoryEval] normalization=checkpoint_feature_standardization")
    model.eval()
    with torch.inference_mode():
        encoded_parts = []
        reconstruction_parts = []
        reward_prediction_parts = []
        for start in range(0, sample_count, 256):
            batch = torch.from_numpy(normalized_descriptors[start:start + 256]).to(device)
            reconstruction, latent = model(batch)
            encoded_parts.append(latent.cpu().numpy())
            reconstruction_parts.append(reconstruction.cpu().numpy())
            if has_reward_head:
                reward_prediction_parts.append(model.predict_reward(latent).cpu().numpy())
    reencoded = np.concatenate(encoded_parts, axis=0).astype(np.float32)
    reconstructions = np.concatenate(reconstruction_parts, axis=0).astype(np.float32)
    reward_prediction_metrics = None
    if has_reward_head:
        reward_predictions = np.concatenate(reward_prediction_parts, axis=0).astype(np.float32)
        reward_prediction_metrics = compute_reward_prediction_metrics(
            reward_predictions, dataset_rewards
        )
    if normalization_mean is not None and normalization_std is not None:
        reconstructions = denormalize_descriptors(
            reconstructions,
            np.asarray(normalization_mean, dtype=np.float32),
            np.asarray(normalization_std, dtype=np.float32),
        )

    stored_norms = np.linalg.norm(vectors, axis=1)
    encoded_norms = np.linalg.norm(reencoded, axis=1)
    valid_norms = (stored_norms > 1.0e-8) & (encoded_norms > 1.0e-8)
    if not np.any(valid_norms):
        parser.error("all latent vectors have near-zero magnitude")
    stored_normalized = vectors / np.maximum(stored_norms[:, None], 1.0e-8)
    encoded_normalized = reencoded / np.maximum(encoded_norms[:, None], 1.0e-8)
    bank_consistency = np.sum(stored_normalized * encoded_normalized, axis=1)

    # Keep the large similarity matrix multiplication inside PyTorch. On Windows,
    # NumPy MKL and the PyTorch OpenMP runtime can load separate libiomp copies.
    torch_vectors = torch.from_numpy(vectors).to(device)
    normalized_vectors = torch.nn.functional.normalize(torch_vectors, p=2, dim=1, eps=1.0e-8)
    similarities = (normalized_vectors @ normalized_vectors.transpose(0, 1)).cpu().numpy()
    np.fill_diagonal(similarities, -np.inf)

    reward_means = []
    positive_rates = []
    action_similarities = []
    neighbor_similarities = []
    for query_index in range(sample_count):
        neighbors = top_k_indices(similarities, query_index, args.top_k)
        neighbor_similarities.extend(similarities[query_index, neighbors].tolist())
        reward_means.append(float(np.mean(dataset_rewards[neighbors])))
        positive_rates.append(float(np.mean(dataset_rewards[neighbors] > 0.0)))
        query_actions = action_histograms[query_index]
        neighbor_actions = action_histograms[neighbors]
        action_similarities.extend(
            np.sum(neighbor_actions * query_actions[None, :], axis=1).tolist()
        )

    global_reward_mean = float(np.mean(dataset_rewards))
    global_positive_rate = float(np.mean(dataset_rewards > 0.0))
    latent_statistics = compute_latent_statistics(vectors)
    reconstruction_metrics = compute_reconstruction_metrics(
        descriptors, reconstructions, observation_size=(descriptors.shape[1] - (MAX_STEPS * 9 + 2)) // 2
    )
    random_baseline = compute_random_neighbor_baseline(dataset_rewards, action_histograms, args.top_k)
    print(
        f"[EpisodicMemoryEval] samples={sample_count} latent_size={vectors.shape[1]} "
        f"top_k={min(args.top_k, sample_count - 1)} device={device}"
    )
    print(
        f"[EpisodicMemoryEval] bank_consistency_cosine_mean={float(np.mean(bank_consistency)):.6f} "
        f"min={float(np.min(bank_consistency)):.6f}"
    )
    print(
        f"[EpisodicMemoryEval] latent_norm_mean={latent_statistics['latent_norm_mean']:.6f} "
        f"std={latent_statistics['latent_norm_std']:.6f} "
        f"dimension_std_mean={latent_statistics['latent_dimension_std_mean']:.6f} "
        f"dimension_std_min={latent_statistics['latent_dimension_std_min']:.6f} "
        f"dimension_std_max={latent_statistics['latent_dimension_std_max']:.6f}"
    )
    print(
        f"[EpisodicMemoryEval] latent_active_dimensions={latent_statistics['latent_active_dimensions']}/{vectors.shape[1]} "
        f"effective_rank={latent_statistics['latent_effective_rank']:.3f} "
        f"random_pair_cosine_mean={latent_statistics['random_pair_cosine_mean']:.6f} "
        f"std={latent_statistics['random_pair_cosine_std']:.6f} "
        f"p95={latent_statistics['random_pair_cosine_p95']:.6f} "
        f"p99={latent_statistics['random_pair_cosine_p99']:.6f}"
    )
    print(
        "[EpisodicMemoryEval] reconstruction_mse "
        + " ".join(f"{name}={value:.8f}" for name, value in reconstruction_metrics.items())
    )
    if reward_prediction_metrics is not None:
        print(
            "[EpisodicMemoryEval] reward_prediction "
            + " ".join(f"{name}={value:.6f}" for name, value in reward_prediction_metrics.items())
        )
    else:
        print("[EpisodicMemoryEval] reward_prediction=unavailable_legacy_checkpoint")
    print(
        f"[EpisodicMemoryEval] neighbor_similarity_mean={float(np.mean(neighbor_similarities)):.6f} "
        f"retrieved_reward_mean={float(np.mean(reward_means)):.6f} "
        f"global_reward_mean={global_reward_mean:.6f}"
    )
    print(
        f"[EpisodicMemoryEval] retrieved_positive_reward_rate={float(np.mean(positive_rates)):.4f} "
        f"global_positive_reward_rate={global_positive_rate:.4f} "
        f"action_histogram_cosine_mean={float(np.mean(action_similarities)):.6f}"
    )
    print(
        f"[EpisodicMemoryEval] random_baseline_reward_mean={random_baseline['random_neighbor_reward_mean']:.6f} "
        f"positive_rate={random_baseline['random_neighbor_positive_reward_rate']:.4f} "
        f"action_histogram_cosine_mean={random_baseline['random_neighbor_action_histogram_cosine_mean']:.6f}"
    )

    if args.query_index is not None:
        if not 0 <= args.query_index < sample_count:
            parser.error(f"--query-index must be between 0 and {sample_count - 1}")
        query_index = args.query_index
        neighbors = top_k_indices(similarities, query_index, args.top_k)
        print(
            f"[EpisodicMemoryEval] query index={query_index} "
            f"maid={dataset_maid_uuids[query_index]} game_time={dataset_game_times[query_index]} "
            f"reward={dataset_rewards[query_index]:.6f}"
        )
        for rank, neighbor_index in enumerate(neighbors, start=1):
            print(
                f"[EpisodicMemoryEval] neighbor rank={rank} index={neighbor_index} "
                f"similarity={similarities[query_index, neighbor_index]:.6f} "
                f"maid={dataset_maid_uuids[neighbor_index]} "
                f"game_time={dataset_game_times[neighbor_index]} "
                f"reward={dataset_rewards[neighbor_index]:.6f}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
