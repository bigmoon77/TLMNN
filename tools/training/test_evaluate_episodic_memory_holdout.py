"""Tests for held-out episodic-memory retrieval evaluation."""
import unittest

import numpy as np

from evaluate_episodic_memory_holdout import (
    compute_holdout_retrieval_metrics,
    top_k_cross_indices,
)
from episodic_memory import split_episodes_by_maid_time


class EpisodicMemoryHoldoutTests(unittest.TestCase):
    def test_split_holds_out_latest_samples_per_maid(self):
        maid_uuids = np.asarray(["a", "a", "a", "a", "b", "b", "b", "solo"])
        game_times = np.asarray([10, 20, 30, 40, 5, 15, 25, 1])
        training, validation = split_episodes_by_maid_time(
            maid_uuids, game_times, validation_fraction=0.25
        )
        self.assertEqual(training.tolist(), [0, 1, 2, 4, 5, 7])
        self.assertEqual(validation.tolist(), [3, 6])
        self.assertEqual(set(training).intersection(validation), set())
        self.assertEqual(sorted(np.concatenate((training, validation)).tolist()), list(range(8)))

    def test_split_is_chronological_even_when_input_order_is_shuffled(self):
        maid_uuids = np.asarray(["a", "a", "a", "a"])
        game_times = np.asarray([30, 10, 40, 20])
        training, validation = split_episodes_by_maid_time(
            maid_uuids, game_times, validation_fraction=0.25
        )
        self.assertEqual(training.tolist(), [0, 1, 3])
        self.assertEqual(validation.tolist(), [2])

    def test_split_rejects_data_without_validation_group(self):
        with self.assertRaises(ValueError):
            split_episodes_by_maid_time(
                np.asarray(["a", "b"]), np.asarray([1, 2])
            )

    def test_top_k_cross_indices_returns_sorted_bank_indices(self):
        similarities = np.asarray([[0.1, 0.9, 0.4], [0.8, 0.2, 0.5]])
        indices = top_k_cross_indices(similarities, top_k=2)
        self.assertEqual(indices.tolist(), [[1, 2], [0, 2]])

    def test_holdout_retrieval_compares_with_random_training_bank(self):
        similarities = np.asarray([[0.9, 0.1, 0.2], [0.1, 0.8, 0.2]])
        query_rewards = np.asarray([1.0, 1.0])
        bank_rewards = np.asarray([1.0, -1.0, -1.0])
        query_actions = np.asarray([[1.0, 0.0], [1.0, 0.0]])
        bank_actions = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        metrics, neighbors, _ = compute_holdout_retrieval_metrics(
            similarities,
            query_rewards,
            bank_rewards,
            query_actions,
            bank_actions,
            top_k=1,
            seed=4,
        )
        self.assertEqual(neighbors.tolist(), [[0], [1]])
        self.assertEqual(metrics["retrieved_reward_mean"], 0.0)
        self.assertEqual(metrics["validation_reward_mean"], 1.0)
        self.assertEqual(metrics["action_histogram_cosine_mean"], 0.5)
        self.assertTrue(np.isfinite(metrics["random_neighbor_reward_mean"]))


if __name__ == "__main__":
    unittest.main()
