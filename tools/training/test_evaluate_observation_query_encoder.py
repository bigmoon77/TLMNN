"""Tests for current-observation episodic-memory evaluation diagnostics."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate_observation_query_encoder import (
    compute_high_reward_retrieval_metrics,
    compute_reward_distribution,
    compute_reward_reranking_sweep,
    compute_state_reward_relationship,
    write_reward_reranking_csv,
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

    def test_reward_reranking_sweep_reports_tradeoff(self):
        similarities = np.asarray([
            [0.99, 0.98, 0.97, 0.96, 0.95, 0.94],
            [0.94, 0.95, 0.96, 0.97, 0.98, 0.99],
        ], dtype=np.float32)
        rewards = np.asarray([0.0, 1.0, 2.0, 3.0, 4.0, 20.0])
        query_actions = np.asarray([[1.0, 0.0], [0.0, 1.0]])
        bank_actions = np.asarray([
            [1.0, 0.0], [1.0, 0.0], [0.0, 1.0],
            [0.0, 1.0], [0.0, 1.0], [0.0, 1.0],
        ])
        results = compute_reward_reranking_sweep(
            similarities,
            rewards,
            np.asarray([10.0, -1.0]),
            query_actions,
            bank_actions,
            top_k=2,
            candidate_sizes=(3,),
            reward_weights=(0.0, 1.0),
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["candidate_size"], 3)
        self.assertEqual(results[0]["reward_weight"], 0.0)
        self.assertEqual(results[0]["high_reward_query_count"], 1)
        self.assertEqual(results[0]["ordinary_query_count"], 1)
        self.assertIn("candidate_top_decile_recall", results[0])
        self.assertIn("candidate_top_decile_precision", results[0])
        self.assertIn("random_candidate_top_decile_precision", results[0])
        self.assertIn("candidate_top_decile_precision_lift", results[0])
        self.assertGreaterEqual(results[0]["candidate_top_decile_precision"], 0.0)
        self.assertGreater(results[0]["candidate_top_decile_precision_lift"], 0.0)
        self.assertIn("high_reward_query_action_histogram_cosine_mean", results[0])
        self.assertIn("ordinary_query_retrieved_reward_mean", results[0])
        self.assertIn("delta_action_histogram_cosine_mean", results[1])
        self.assertTrue(np.isfinite([
            value for result in results for value in result.values()
            if not np.isnan(value)
        ]).all())

    def test_reward_reranking_rejects_top_k_larger_than_bank(self):
        with self.assertRaisesRegex(ValueError, "top_k cannot exceed"):
            compute_reward_reranking_sweep(
                np.ones((2, 3), dtype=np.float32),
                np.asarray([0.0, 1.0, 2.0]),
                np.asarray([1.0, -1.0]),
                np.ones((2, 2), dtype=np.float32),
                np.ones((3, 2), dtype=np.float32),
                top_k=4,
            )

    def test_reward_reranking_csv_preserves_all_metrics(self):
        results = [{
            "candidate_size": 20,
            "reward_weight": 0.5,
            "retrieved_reward_mean": 3.25,
            "delta_action_histogram_cosine_mean": -0.02,
        }]
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "nested" / "reranking.csv"
            write_reward_reranking_csv(results, output_path)
            with output_path.open("r", encoding="utf-8-sig", newline="") as input_file:
                rows = list(csv.DictReader(input_file))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["candidate_size"], "20")
        self.assertEqual(rows[0]["retrieved_reward_mean"], "3.25")
        self.assertEqual(rows[0]["delta_action_histogram_cosine_mean"], "-0.02")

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
