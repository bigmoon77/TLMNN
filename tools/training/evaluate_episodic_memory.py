#!/usr/bin/env python3
"""Evaluate leave-one-out retrieval quality for the offline episodic-memory bank."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from episodic_memory import EpisodicMemoryAutoencoder, build_episode_descriptors


def scalar_string(value: np.ndarray) -> str:
    return str(np.asarray(value).item())


def build_action_histograms(dataset: object) -> np.ndarray:
    action_types = np.asarray(dataset["action_types"], dtype=np.int64)
    action_mask = np.asarray(dataset["action_mask"], dtype=np.bool_)
    histograms = np.zeros((action_types.shape[0], 4), dtype=np.float32)
    for action_id in range(4):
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
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        encoded_parts = []
        for start in range(0, sample_count, 256):
            batch = torch.from_numpy(descriptors[start:start + 256]).to(device)
            encoded_parts.append(model.encode(batch).cpu().numpy())
    reencoded = np.concatenate(encoded_parts, axis=0).astype(np.float32)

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
    print(
        f"[EpisodicMemoryEval] samples={sample_count} latent_size={vectors.shape[1]} "
        f"top_k={min(args.top_k, sample_count - 1)} device={device}"
    )
    print(
        f"[EpisodicMemoryEval] bank_consistency_cosine_mean={float(np.mean(bank_consistency)):.6f} "
        f"min={float(np.min(bank_consistency)):.6f}"
    )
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
