"""Tests for current-observation episodic-memory evaluation diagnostics."""
import unittest

import numpy as np

from evaluate_observation_query_encoder import (
    compute_high_reward_retrieval_metrics,
    compute_reward_distribution,
    compute_state_reward_relationship,
)


class ObservationQueryEvaluationTests(unittest.TestCase):
    def test_reward_distribution_reports_quantiles_and_positive_rate(self):
        metrics = compute_reward_distribution(np.asarray([-1.0, 0.0, 1.0, 2.0, 6.0]))
        self.assertEqual(metrics["count"], 5)
        self.assertEqual(metrics["median"], 1.0)
        self.assertEqual(metrics["max"], 6.0)
        self.assertEqual(metrics["positive_rate"], 0.6)

    def test_high_reward_retrieval_compares_with_random_precision(self):
        bank_rewards = np.asarray([0.0, 1.0, 2.0, 3.0, 4.0, 10.0])
        query_rewards = np.asarray([1.0, 20.0])
        neighbors = np.asarray([[5, 4], [0, 1]])
        metrics = compute_high_reward_retrieval_metrics(
            neighbors, bank_rewards, query_rewards
        )
        self.assertEqual(metrics["retrieved_top_decile_precision_at_k"], 0.25)
        self.assertAlmostEqual(metrics["random_top_decile_precision_at_k"], 1.0 / 6.0)
        self.assertEqual(metrics["high_reward_query_count"], 1)
        self.assertEqual(metrics["high_reward_query_precision_at_k"], 0.0)
        self.assertEqual(metrics["ordinary_query_precision_at_k"], 0.5)

    def test_state_reward_relationship_is_finite_and_deterministic(self):
        states = np.asarray([
            [1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9],
        ], dtype=np.float32)
        rewards = np.asarray([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
        first = compute_state_reward_relationship(states, rewards, pair_sample_count=100)
        second = compute_state_reward_relationship(states, rewards, pair_sample_count=100)
        self.assertEqual(first, second)
        self.assertTrue(np.isfinite(list(first.values())).all())


if __name__ == "__main__":
    unittest.main()
