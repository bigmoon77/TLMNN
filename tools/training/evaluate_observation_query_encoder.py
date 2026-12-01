#!/usr/bin/env python3
"""Evaluate live-observation queries against a training-only episodic memory bank."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from episodic_memory import (
    ObservationQueryEncoder,
    ObservationQueryTwoHeadEncoder,
    normalize_descriptors,
    split_episodes_by_maid_time,
)
from evaluate_episodic_memory import (
    build_action_histograms,
    compute_reward_prediction_metrics,
)
from evaluate_episodic_memory_holdout import compute_holdout_retrieval_metrics



def compute_reward_distribution(rewards: np.ndarray) -> dict[str, float]:
    """Summarize reward skew without fitting any model parameters."""
    values = np.asarray(rewards, dtype=np.float32).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("rewards must be a non-empty finite array")
    quantiles = np.percentile(values, [10, 25, 50, 75, 90, 95, 99])
    return {
        "count": int(values.size), "mean": float(np.mean(values)),
        "std": float(np.std(values)), "min": float(np.min(values)),
        "p10": float(quantiles[0]), "p25": float(quantiles[1]),
        "median": float(quantiles[2]), "p75": float(quantiles[3]),
        "p90": float(quantiles[4]), "p95": float(quantiles[5]),
        "p99": float(quantiles[6]), "max": float(np.max(values)),
        "positive_rate": float(np.mean(values > 0.0)),
    }


def compute_high_reward_retrieval_metrics(
    neighbors: np.ndarray,
    bank_rewards: np.ndarray,
    query_rewards: np.ndarray,
) -> dict[str, float]:
    """Measure top-decile memory retrieval overall and for top-decile queries."""
    indices = np.asarray(neighbors, dtype=np.int64)
    bank_values = np.asarray(bank_rewards, dtype=np.float32).reshape(-1)
    query_values = np.asarray(query_rewards, dtype=np.float32).reshape(-1)
    if indices.ndim != 2 or indices.shape[0] != query_values.size:
        raise ValueError("neighbor indices must match query reward count")
    if indices.size == 0 or bank_values.size == 0:
        raise ValueError("retrieval diagnostics require non-empty queries and memory")
    if np.any(indices < 0) or np.any(indices >= bank_values.size):
        raise ValueError("neighbor indices are outside the memory bank")

    bank_threshold = float(np.percentile(bank_values, 90))
    query_threshold = float(np.percentile(query_values, 90))
    high_bank_mask = bank_values >= bank_threshold
    retrieved_rewards = bank_values[indices]
    retrieved_high_mask = high_bank_mask[indices]
    high_query_mask = query_values >= query_threshold
    ordinary_query_mask = ~high_query_mask

    def group_metrics(mask: np.ndarray) -> tuple[float, float]:
        if not np.any(mask):
            return float("nan"), float("nan")
        return float(np.mean(retrieved_rewards[mask])), float(np.mean(retrieved_high_mask[mask]))

    high_query_reward, high_query_precision = group_metrics(high_query_mask)
    ordinary_query_reward, ordinary_query_precision = group_metrics(ordinary_query_mask)
    return {
        "bank_top_decile_threshold": bank_threshold,
        "query_top_decile_threshold": query_threshold,
        "bank_top_decile_fraction": float(np.mean(high_bank_mask)),
        "retrieved_top_decile_precision_at_k": float(np.mean(retrieved_high_mask)),
        "random_top_decile_precision_at_k": float(np.mean(high_bank_mask)),
        "high_reward_query_count": int(np.count_nonzero(high_query_mask)),
        "high_reward_query_retrieved_reward_mean": high_query_reward,
        "high_reward_query_precision_at_k": high_query_precision,
        "ordinary_query_count": int(np.count_nonzero(ordinary_query_mask)),
        "ordinary_query_retrieved_reward_mean": ordinary_query_reward,
        "ordinary_query_precision_at_k": ordinary_query_precision,
    }


def compute_reward_reranking_sweep(
    similarities: np.ndarray,
    bank_rewards: np.ndarray,
    query_rewards: np.ndarray,
    query_action_histograms: np.ndarray,
    bank_action_histograms: np.ndarray,
    top_k: int,
    candidate_sizes: tuple[int, ...] = (100, 250, 500, 1000),
    reward_weights: tuple[float, ...] = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
) -> list[dict[str, float]]:
    """Evaluate reward reranking and its high-reward/behavioral trade-offs."""
    matrix = np.asarray(similarities, dtype=np.float32)
    rewards = np.asarray(bank_rewards, dtype=np.float32).reshape(-1)
    query_reward_values = np.asarray(query_rewards, dtype=np.float32).reshape(-1)
    query_actions = np.asarray(query_action_histograms, dtype=np.float32)
    bank_actions = np.asarray(bank_action_histograms, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != rewards.size:
        raise ValueError("similarities and bank rewards have incompatible shapes")
    if matrix.shape[0] != query_reward_values.size:
        raise ValueError("query rewards do not match similarity rows")
    if query_actions.shape[0] != matrix.shape[0] or bank_actions.shape[0] != rewards.size:
        raise ValueError("action histogram counts do not match similarities")
    if query_actions.ndim != 2 or bank_actions.ndim != 2 or query_actions.shape[1] != bank_actions.shape[1]:
        raise ValueError("query and bank action histograms must have matching feature widths")
    if matrix.shape[0] == 0 or rewards.size == 0 or top_k <= 0:
        raise ValueError("reranking requires non-empty queries and bank")
    if top_k > rewards.size:
        raise ValueError("top_k cannot exceed the memory bank size")
    if not np.isfinite(matrix).all() or not np.isfinite(rewards).all():
        raise ValueError("similarities and bank rewards must be finite")
    if not np.isfinite(query_reward_values).all():
        raise ValueError("query rewards must be finite")
    if not np.isfinite(query_actions).all() or not np.isfinite(bank_actions).all():
        raise ValueError("action histograms must be finite")
    if any(size < top_k for size in candidate_sizes):
        raise ValueError("candidate sizes must be at least top_k")
    if any(weight < 0.0 for weight in reward_weights):
        raise ValueError("reward weights must be non-negative")
    if not candidate_sizes or not reward_weights:
        raise ValueError("candidate sizes and reward weights must be non-empty")

    high_reward_mask = rewards >= float(np.percentile(rewards, 90))
    high_query_mask = query_reward_values >= float(np.percentile(query_reward_values, 90))
    ordinary_query_mask = ~high_query_mask
    high_reward_count = max(int(np.count_nonzero(high_reward_mask)), 1)
    results: list[dict[str, float]] = []
    for candidate_size in candidate_sizes:
        pool_size = min(candidate_size, rewards.size)
        candidate_indices = np.argpartition(matrix, -pool_size, axis=1)[:, -pool_size:]
        candidate_similarities = np.take_along_axis(matrix, candidate_indices, axis=1)
        candidate_rewards = rewards[candidate_indices]
        similarity_mean = np.mean(candidate_similarities, axis=1, keepdims=True)
        similarity_std = np.std(candidate_similarities, axis=1, keepdims=True)
        similarity_scores = (
            candidate_similarities - similarity_mean
        ) / np.maximum(similarity_std, 1.0e-6)
        reward_order = np.argsort(np.argsort(candidate_rewards, axis=1), axis=1)
        reward_scores = reward_order.astype(np.float32) / max(pool_size - 1, 1)
        candidate_high_reward_count = np.sum(
            high_reward_mask[candidate_indices], axis=1
        )
        candidate_high_reward_recall = float(
            np.mean(candidate_high_reward_count / high_reward_count)
        )
        candidate_high_reward_precision = float(
            np.mean(candidate_high_reward_count / pool_size)
        )
        random_candidate_high_reward_precision = float(np.mean(high_reward_mask))

        for reward_weight in reward_weights:
            combined_scores = similarity_scores + reward_weight * (reward_scores - 0.5)
            selected_positions = np.argpartition(
                combined_scores, -top_k, axis=1
            )[:, -top_k:]
            selected_scores = np.take_along_axis(combined_scores, selected_positions, axis=1)
            selected_order = np.argsort(selected_scores, axis=1)[:, ::-1]
            selected_positions = np.take_along_axis(
                selected_positions, selected_order, axis=1
            )
            selected_indices = np.take_along_axis(
                candidate_indices, selected_positions, axis=1
            )
            selected_rewards = rewards[selected_indices]
            selected_high_reward = high_reward_mask[selected_indices]
            selected_actions = bank_actions[selected_indices]
            action_cosines = np.sum(
                selected_actions * query_actions[:, None, :], axis=2
            )
            selected_similarity = matrix[
                np.arange(matrix.shape[0])[:, None], selected_indices
            ]

            def group_mean(values: np.ndarray, mask: np.ndarray) -> float:
                if not np.any(mask):
                    return float("nan")
                return float(np.mean(values[mask]))

            results.append({
                "candidate_size": int(pool_size),
                "reward_weight": float(reward_weight),
                "query_count": int(matrix.shape[0]),
                "high_reward_query_count": int(np.count_nonzero(high_query_mask)),
                "ordinary_query_count": int(np.count_nonzero(ordinary_query_mask)),
                "candidate_top_decile_recall": candidate_high_reward_recall,
                "candidate_top_decile_precision": candidate_high_reward_precision,
                "random_candidate_top_decile_precision": random_candidate_high_reward_precision,
                "candidate_top_decile_precision_lift": (
                    candidate_high_reward_precision / random_candidate_high_reward_precision
                    if random_candidate_high_reward_precision > 0.0 else float("nan")
                ),
                "retrieved_reward_mean": float(np.mean(selected_rewards)),
                "retrieved_positive_reward_rate": float(np.mean(selected_rewards > 0.0)),
                "top_decile_precision_at_k": float(np.mean(selected_high_reward)),
                "action_histogram_cosine_mean": float(np.mean(action_cosines)),
                "neighbor_similarity_mean": float(np.mean(selected_similarity)),
                "high_reward_query_retrieved_reward_mean": group_mean(
                    selected_rewards, high_query_mask
                ),
                "high_reward_query_top_decile_precision_at_k": group_mean(
                    selected_high_reward, high_query_mask
                ),
                "high_reward_query_action_histogram_cosine_mean": group_mean(
                    action_cosines, high_query_mask
                ),
                "ordinary_query_retrieved_reward_mean": group_mean(
                    selected_rewards, ordinary_query_mask
                ),
                "ordinary_query_top_decile_precision_at_k": group_mean(
                    selected_high_reward, ordinary_query_mask
                ),
                "ordinary_query_action_histogram_cosine_mean": group_mean(
                    action_cosines, ordinary_query_mask
                ),
            })

    baseline_by_candidate = {
        int(result["candidate_size"]): result
        for result in results if result["reward_weight"] == 0.0
    }
    for result in results:
        baseline = baseline_by_candidate.get(int(result["candidate_size"]))
        if baseline is None:
            continue
        for metric in (
            "retrieved_reward_mean",
            "top_decile_precision_at_k",
            "action_histogram_cosine_mean",
            "neighbor_similarity_mean",
            "high_reward_query_retrieved_reward_mean",
            "high_reward_query_top_decile_precision_at_k",
            "ordinary_query_retrieved_reward_mean",
            "ordinary_query_top_decile_precision_at_k",
        ):
            result[f"delta_{metric}"] = float(result[metric] - baseline[metric])
    return results


def write_reward_reranking_csv(
    results: list[dict[str, float]],
    output_path: Path,
) -> None:
    """Persist the complete reranking sweep as a flat, spreadsheet-friendly CSV."""
    if not results:
        raise ValueError("reranking results must not be empty")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys())
    with output_path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def compute_state_reward_relationship(
    normalized_states: np.ndarray,
    rewards: np.ndarray,
    pair_sample_count: int = 50_000,
    seed: int = 23,
) -> dict[str, float]:
    """Estimate whether highly similar training states also have similar rewards."""
    states = np.asarray(normalized_states, dtype=np.float32)
    reward_values = np.asarray(rewards, dtype=np.float32).reshape(-1)
    if states.ndim != 2 or states.shape[0] != reward_values.size or states.shape[0] < 2:
        raise ValueError("states and rewards must have matching rows and at least two samples")
    if not np.isfinite(states).all() or not np.isfinite(reward_values).all():
        raise ValueError("states and rewards must be finite")
    rng = np.random.default_rng(seed)
    sample_count = min(pair_sample_count, states.shape[0] * (states.shape[0] - 1) // 2)
    first = rng.integers(0, states.shape[0], size=sample_count)
    second = rng.integers(0, states.shape[0] - 1, size=sample_count)
    second += second >= first
    normalized = states / np.maximum(np.linalg.norm(states, axis=1, keepdims=True), 1.0e-8)
    state_cosines = np.sum(normalized[first] * normalized[second], axis=1)
    reward_gaps = np.abs(reward_values[first] - reward_values[second])
    cosine_centered = state_cosines - float(np.mean(state_cosines))
    gap_centered = reward_gaps - float(np.mean(reward_gaps))
    denominator = float(np.sqrt(np.mean(cosine_centered ** 2) * np.mean(gap_centered ** 2)))
    correlation = float(np.mean(cosine_centered * gap_centered) / denominator) if denominator > 1.0e-12 else 0.0
    similar_mask = state_cosines >= float(np.percentile(state_cosines, 75))
    return {
        "sampled_pairs": int(sample_count),
        "state_cosine_mean": float(np.mean(state_cosines)),
        "reward_gap_mean": float(np.mean(reward_gaps)),
        "state_cosine_reward_gap_correlation": correlation,
        "similar_state_pair_reward_gap_mean": float(np.mean(reward_gaps[similar_mask])),
        "similar_state_pair_fraction": float(np.mean(similar_mask)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--query-checkpoint", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query-index", type=int, help="validation-relative query index")
    parser.add_argument("--reranking-csv", type=Path, help="optional CSV output for the complete reranking sweep")
    parser.add_argument(
        "--reranking-candidate-sizes", type=int, nargs="+", default=(100, 250, 500, 1000),
        help="state-similarity candidate pool sizes used before reward reranking",
    )
    parser.add_argument(
        "--reranking-reward-weights", type=float, nargs="+",
        default=(0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
        help="historical reward-percentile weights used during reranking",
    )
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
    model_class = (
        ObservationQueryTwoHeadEncoder
        if int(query_checkpoint.get("format_version", 0)) >= 4
        else ObservationQueryEncoder
    )
    model = model_class(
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
            reward_input = (
                query_tensor[start:start + 256]
                if int(query_checkpoint.get("format_version", 0)) >= 4
                else latent_batch
            )
            query_reward_predictions.append(
                model.predict_reward(reward_input).cpu().numpy()
            )
        query_vectors = torch.cat(query_latents, dim=0).to(device)
        query_reward_predictions = np.concatenate(query_reward_predictions, axis=0)
        bank_tensor = torch.from_numpy(bank_vectors).to(device)
        normalized_bank = torch.nn.functional.normalize(bank_tensor, p=2, dim=1, eps=1.0e-8)
        similarities = (query_vectors @ normalized_bank.transpose(0, 1)).cpu().numpy()

    reward_transform_scale = (
        float(query_checkpoint["reward_transform_scale"])
        if int(query_checkpoint.get("format_version", 0)) >= 3 else None
    )
    reward_metrics = compute_reward_prediction_metrics(
        query_reward_predictions,
        rewards[validation_indices],
        reward_transform_scale=reward_transform_scale,
    )
    metrics, neighbors, similarities = compute_holdout_retrieval_metrics(
        similarities,
        rewards[validation_indices],
        bank_rewards,
        action_histograms[validation_indices],
        action_histograms[training_indices],
        args.top_k,
    )
    training_reward_distribution = compute_reward_distribution(bank_rewards)
    validation_reward_distribution = compute_reward_distribution(rewards[validation_indices])
    high_reward_metrics = compute_high_reward_retrieval_metrics(
        neighbors, bank_rewards, rewards[validation_indices]
    )
    state_reward_metrics = compute_state_reward_relationship(
        normalized_states[training_indices], bank_rewards
    )
    reranking_results = compute_reward_reranking_sweep(
        similarities,
        bank_rewards,
        rewards[validation_indices],
        action_histograms[validation_indices],
        action_histograms[training_indices],
        args.top_k,
        candidate_sizes=tuple(args.reranking_candidate_sizes),
        reward_weights=tuple(args.reranking_reward_weights),
    )
    if args.reranking_csv is not None:
        write_reward_reranking_csv(reranking_results, args.reranking_csv)
        print(f"[ObservationQueryEval] reward_reranking_csv={args.reranking_csv}")
    print(
        f"[ObservationQueryEval] train_samples={training_indices.size} "
        f"validation_samples={validation_indices.size} "
        f"query_source=current_observation_only device={device} "
        f"reward_transform_scale={reward_transform_scale if reward_transform_scale is not None else 'legacy_tanh'}"
    )
    print(
        "[ObservationQueryEval] reward_distribution "
        + " ".join(f"train_{name}={value:.6f}" for name, value in training_reward_distribution.items())
        + " "
        + " ".join(f"validation_{name}={value:.6f}" for name, value in validation_reward_distribution.items())
    )
    print(
        "[ObservationQueryEval] high_reward_retrieval "
        + " ".join(f"{name}={value:.6f}" for name, value in high_reward_metrics.items())
    )
    for result in reranking_results:
        print(
            "[ObservationQueryEval] reward_reranking "
            + " ".join(f"{name}={value:.6f}" for name, value in result.items())
        )
    print(
        "[ObservationQueryEval] state_reward_relationship "
        + " ".join(f"{name}={value:.6f}" for name, value in state_reward_metrics.items())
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
