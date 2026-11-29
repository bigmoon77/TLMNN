"""Tests for leave-one-out episodic-memory evaluation helpers."""
import unittest

import numpy as np

from evaluate_episodic_memory import (
    build_action_histograms,
    compute_latent_statistics,
    compute_random_neighbor_baseline,
    compute_reconstruction_metrics,
    compute_reward_prediction_metrics,
    top_k_indices,
)


class EpisodicMemoryEvaluationTests(unittest.TestCase):
    def test_top_k_excludes_query_itself(self):
        similarities = np.asarray(
            [[1.0, 0.9, 0.2], [0.9, 1.0, 0.1], [0.2, 0.1, 1.0]],
            dtype=np.float32,
        )
        neighbors = top_k_indices(similarities, query_index=0, top_k=2)
        self.assertEqual(neighbors.tolist(), [1, 2])
        self.assertNotIn(0, neighbors.tolist())


    def test_latent_statistics_detect_collapsed_dimensions(self):
        rng = np.random.default_rng(3)
        vectors = np.column_stack((rng.normal(size=128), np.zeros((128, 3)))).astype(np.float32)
        metrics = compute_latent_statistics(vectors, pair_sample_count=1000)
        self.assertEqual(metrics["latent_active_dimensions"], 1)
        self.assertAlmostEqual(metrics["latent_effective_rank"], 1.0, places=5)
        self.assertLess(metrics["latent_effective_rank"], 1.01)
        self.assertTrue(np.isfinite(metrics["random_pair_cosine_mean"]))

    def test_reconstruction_metrics_split_descriptor_sections(self):
        descriptor = np.zeros((2, 2 * 5 + 32 * 9 + 2), dtype=np.float32)
        reconstruction = descriptor.copy()
        reconstruction[:, :5] = 1.0
        metrics = compute_reconstruction_metrics(descriptor, reconstruction, observation_size=5)
        self.assertEqual(metrics["state"], 1.0)
        self.assertEqual(metrics["next_state"], 0.0)
        self.assertEqual(metrics["actions"], 0.0)
        self.assertEqual(metrics["reward"], 0.0)
        self.assertEqual(metrics["terminal"], 0.0)

    def test_random_baseline_is_deterministic(self):
        rewards = np.asarray([1.0, -1.0], dtype=np.float32)
        histograms = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        first = compute_random_neighbor_baseline(rewards, histograms, top_k=1, seed=5)
        second = compute_random_neighbor_baseline(rewards, histograms, top_k=1, seed=5)
        self.assertEqual(first, second)
        self.assertEqual(first["random_neighbor_reward_mean"], 0.0)
        self.assertEqual(first["random_neighbor_positive_reward_rate"], 0.5)
        self.assertEqual(first["random_neighbor_action_histogram_cosine_mean"], 0.0)

    def test_reward_prediction_metrics_compute_correlation_without_blas(self):
        rewards = np.asarray([-1.0, 0.0, 1.0], dtype=np.float32)
        predictions = np.tanh(rewards)
        metrics = compute_reward_prediction_metrics(predictions, rewards)
        self.assertLess(metrics["reward_prediction_mae"], 1.0e-6)
        self.assertAlmostEqual(metrics["reward_prediction_correlation"], 1.0, places=5)
        self.assertGreater(metrics["reward_mean_baseline_mae"], 0.0)

    def test_reward_prediction_metrics_accept_robust_transform_scale(self):
        from episodic_memory import fit_reward_transform_scale, transform_reward_targets

        rewards = np.asarray([0.01, 1.0, 12.0, 14.0, 126.0], dtype=np.float32)
        scale = fit_reward_transform_scale(rewards)
        predictions = transform_reward_targets(rewards, scale)
        metrics = compute_reward_prediction_metrics(
            predictions, rewards, reward_transform_scale=scale
        )
        self.assertLess(metrics["reward_prediction_mae"], 1.0e-6)
        self.assertAlmostEqual(metrics["reward_prediction_correlation"], 1.0, places=5)

    def test_action_histograms_are_l2_normalized(self):
        dataset = {
            "action_types": np.asarray([[0, 0, 1, 3], [0, 2, 2, 3]], dtype=np.int64),
            "action_mask": np.asarray(
                [[True, True, True, True], [True, True, True, False]],
                dtype=np.bool_,
            ),
        }
        histograms = build_action_histograms(dataset)
        norms = np.linalg.norm(histograms, axis=1)
        np.testing.assert_allclose(norms, np.ones(2), atol=1.0e-6)
        self.assertGreater(float(histograms[0] @ histograms[1]), 0.0)


if __name__ == "__main__":
    unittest.main()
