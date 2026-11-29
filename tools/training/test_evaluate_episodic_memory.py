"""Tests for leave-one-out episodic-memory evaluation helpers."""
import unittest

import numpy as np

from evaluate_episodic_memory import build_action_histograms, top_k_indices


class EpisodicMemoryEvaluationTests(unittest.TestCase):
    def test_top_k_excludes_query_itself(self):
        similarities = np.asarray(
            [[1.0, 0.9, 0.2], [0.9, 1.0, 0.1], [0.2, 0.1, 1.0]],
            dtype=np.float32,
        )
        neighbors = top_k_indices(similarities, query_index=0, top_k=2)
        self.assertEqual(neighbors.tolist(), [1, 2])
        self.assertNotIn(0, neighbors.tolist())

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
