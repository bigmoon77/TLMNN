"""Tests for the small trainable episodic memory prototype."""
import unittest

import numpy as np
import torch

from episodic_memory import (
    EpisodicMemoryAutoencoder,
    EpisodicMemoryIndex,
    build_episode_descriptors,
)


class EpisodicMemoryTests(unittest.TestCase):
    def make_dataset(self, count=3, input_size=5):
        return {
            "states": np.zeros((count, input_size), dtype=np.float32),
            "next_states": np.ones((count, input_size), dtype=np.float32),
            "action_types": np.zeros((count, 32), dtype=np.int64),
            "move_grid_x": np.zeros((count, 32), dtype=np.int8),
            "move_grid_z": np.zeros((count, 32), dtype=np.int8),
            "target_indices": np.full((count, 32), -1, dtype=np.int16),
            "wait_ticks": np.zeros((count, 32), dtype=np.int16),
            "action_mask": np.zeros((count, 32), dtype=np.bool_),
            "rewards": np.asarray([0.0, 1.0, -1.0][:count], dtype=np.float32),
            "terminals": np.zeros(count, dtype=np.bool_),
        }

    def test_descriptor_contains_state_action_reward_and_terminal(self):
        dataset = self.make_dataset()
        dataset["action_mask"][0, 0] = True
        descriptors = build_episode_descriptors(dataset)
        self.assertEqual(descriptors.shape, (3, 2 * 5 + 32 * 9 + 2))
        self.assertTrue(np.isfinite(descriptors).all())

    def test_autoencoder_compresses_and_reconstructs_descriptor(self):
        descriptors = torch.randn(4, 64)
        model = EpisodicMemoryAutoencoder(descriptor_size=64, latent_size=8)
        reconstruction, latent = model(descriptors)
        loss = model.reconstruction_loss(reconstruction, descriptors)
        loss.backward()
        self.assertEqual(latent.shape, (4, 8))
        self.assertEqual(reconstruction.shape, descriptors.shape)
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.encoder[0].weight.grad)

    def test_index_returns_most_similar_episode(self):
        vectors = np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
        index = EpisodicMemoryIndex(
            vectors,
            np.asarray(["maid-a", "maid-b", "maid-c"]),
            np.asarray([10, 20, 30]),
            np.asarray([1.0, 0.0, -1.0]),
        )
        results = index.query(np.asarray([0.9, 0.1]), top_k=2)
        self.assertEqual(results[0].maid_uuid, "maid-a")
        self.assertGreater(results[0].similarity, results[1].similarity)

    def test_index_can_exclude_query_episode(self):
        index = EpisodicMemoryIndex(
            np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32),
            np.asarray(["self", "similar", "other"]),
            np.asarray([1, 2, 3]),
            np.asarray([0.0, 1.0, -1.0]),
        )
        results = index.query(
            np.asarray([1.0, 0.0]), top_k=2, exclude_indices={0}
        )
        self.assertEqual([item.maid_uuid for item in results], ["similar", "other"])

    def test_index_returns_empty_when_all_entries_are_excluded(self):
        index = EpisodicMemoryIndex(
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            np.asarray(["maid-a"]),
            np.asarray([10]),
            np.asarray([1.0]),
        )
        self.assertEqual(
            index.query(np.asarray([1.0, 0.0]), exclude_indices={0}), []
        )


if ( __name__ == "__main__"):
    unittest.main()
