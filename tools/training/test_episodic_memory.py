"""Tests for the small trainable episodic memory prototype."""
import unittest

import numpy as np
import torch

from episodic_memory import (
    EpisodicMemoryAutoencoder,
    EpisodicMemoryIndex,
    ObservationQueryEncoder,
    ObservationQueryTwoHeadEncoder,
    build_episode_descriptors,
    denormalize_descriptors,
    fit_descriptor_normalizer,
    fit_reward_transform_scale,
    normalize_descriptors,
    semantic_contrastive_loss,
    transform_reward_targets,
    vicreg_regularization_loss,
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
            "rewards": np.linspace(-1.0, 1.0, count, dtype=np.float32),
            "terminals": np.zeros(count, dtype=np.bool_),
        }

    def test_descriptor_contains_state_action_reward_and_terminal(self):
        dataset = self.make_dataset()
        dataset["action_mask"][0, 0] = True
        descriptors = build_episode_descriptors(dataset)
        self.assertEqual(descriptors.shape, (3, 2 * 5 + 32 * 11 + 2))
        self.assertTrue(np.isfinite(descriptors).all())

    def test_chunked_descriptor_build_matches_resident_ram_output(self):
        dataset = self.make_dataset(count=5, input_size=7)
        dataset["action_types"][1, 3] = 2
        dataset["move_grid_x"][1, 3] = 4
        dataset["action_mask"][1, 3] = True
        expected = build_episode_descriptors(dataset, batch_size=5)
        actual = build_episode_descriptors(dataset, batch_size=2)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)
        self.assertIsInstance(actual, np.ndarray)
        self.assertNotIsInstance(actual, np.memmap)
        self.assertEqual(actual.shape, expected.shape)

    def test_descriptor_builder_rejects_non_positive_batch_size(self):
        with self.assertRaises(ValueError):
            build_episode_descriptors(self.make_dataset(), batch_size=0)

    def test_descriptor_normalization_round_trip(self):
        descriptors = np.asarray(
            [[1.0, 0.0, 4.0], [3.0, 1.0, 4.0], [5.0, 0.0, 4.0]],
            dtype=np.float32,
        )
        mean, std = fit_descriptor_normalizer(descriptors, minimum_std=0.05)
        normalized = normalize_descriptors(descriptors, mean, std)
        restored = denormalize_descriptors(normalized, mean, std)
        np.testing.assert_allclose(restored, descriptors, atol=1.0e-6)
        self.assertTrue(np.isfinite(normalized).all())
        self.assertGreaterEqual(float(np.min(std)), 0.05)

    def test_descriptor_normalizer_uses_only_selected_training_rows(self):
        descriptors = np.asarray(
            [[1.0, 10.0], [3.0, 30.0], [100.0, 1000.0], [5.0, 50.0]],
            dtype=np.float32,
        )
        indices = np.asarray([0, 1, 3], dtype=np.int64)
        mean, std = fit_descriptor_normalizer(
            descriptors, indices=indices, batch_size=2
        )
        np.testing.assert_allclose(mean, descriptors[indices].mean(axis=0), atol=1e-6)
        np.testing.assert_allclose(std, descriptors[indices].std(axis=0), atol=1e-5)

    def test_reward_transform_preserves_order_and_separates_large_rewards(self):
        rewards = np.asarray([0.01, 1.0, 12.0, 14.0, 126.0], dtype=np.float32)
        scale = fit_reward_transform_scale(rewards)
        transformed = transform_reward_targets(rewards, scale)
        self.assertTrue(np.all(np.diff(transformed) > 0.0))
        self.assertGreater(float(transformed[2] - transformed[0]), 0.5)
        self.assertLess(float(transformed[-1]), 1.0)
        self.assertTrue(np.isfinite(transformed).all())

    def test_reward_transform_scale_is_fit_from_reward_magnitudes(self):
        scale = fit_reward_transform_scale(np.asarray([-20.0, 0.0, 1.0, 12.0]))
        self.assertGreaterEqual(scale, 1.0)
        transformed = transform_reward_targets(
            np.asarray([-20.0, 0.0, 1.0, 12.0]), scale
        )
        self.assertLess(float(transformed[0]), 0.0)
        self.assertAlmostEqual(float(transformed[1]), 0.0, places=7)
        self.assertGreater(float(transformed[-1]), 0.0)

    def test_vicreg_regularization_penalizes_collapsed_latent_dimensions(self):
        latent = torch.zeros(8, 4, requires_grad=True)
        variance_loss, covariance_loss = vicreg_regularization_loss(latent)
        total = variance_loss + covariance_loss
        total.backward()
        self.assertGreater(float(variance_loss), 0.0)
        self.assertAlmostEqual(float(covariance_loss), 0.0, places=7)
        self.assertTrue(torch.isfinite(latent.grad).all())

    def test_vicreg_regularization_accepts_batch_and_backpropagates(self):
        latent = torch.randn(16, 8, requires_grad=True)
        variance_loss, covariance_loss = vicreg_regularization_loss(latent)
        (variance_loss + covariance_loss).backward()
        self.assertTrue(torch.isfinite(variance_loss))
        self.assertTrue(torch.isfinite(covariance_loss))
        self.assertIsNotNone(latent.grad)

    def test_semantic_contrastive_loss_backpropagates(self):
        latent = torch.randn(8, 6, requires_grad=True)
        states = torch.randn(8, 10)
        rewards = torch.linspace(-1.0, 1.0, 8)
        loss = semantic_contrastive_loss(latent, states, rewards)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(latent.grad)
        self.assertTrue(torch.isfinite(latent.grad).all())

    def test_semantic_contrastive_loss_supports_state_reward_candidate_targets(self):
        latent = torch.randn(12, 8, requires_grad=True)
        states = torch.randn(12, 16)
        rewards = torch.linspace(-1.0, 1.0, 12)
        loss = semantic_contrastive_loss(
            latent,
            states,
            rewards,
            reward_scale=0.25,
            state_weight=0.75,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(latent.grad)
        self.assertTrue(torch.isfinite(latent.grad).all())

    def test_semantic_contrastive_loss_excludes_diagonal_targets(self):
        latent = torch.randn(8, 6, requires_grad=True)
        states = torch.randn(8, 10)
        rewards = torch.arange(8, dtype=torch.float32) * 100.0
        loss = semantic_contrastive_loss(
            latent,
            states,
            rewards,
            reward_scale=0.01,
            state_weight=0.0,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertLess(float(loss), 10.0)
        self.assertIsNotNone(latent.grad)
        self.assertTrue(torch.isfinite(latent.grad).all())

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
        reward_latent = model.encode(descriptors)
        reward_prediction = model.predict_reward(reward_latent)
        reward_loss = torch.nn.functional.mse_loss(
            reward_prediction, torch.zeros(4, 1)
        )
        reward_loss.backward()
        self.assertEqual(reward_prediction.shape, (4, 1))
        self.assertIsNotNone(model.reward_predictor[0].weight.grad)

    def test_observation_query_encoder_outputs_normalized_latent(self):
        observations = torch.randn(5, 12, requires_grad=True)
        model = ObservationQueryEncoder(observation_size=12, latent_size=4)
        latent = model(observations)
        loss = latent.square().mean()
        loss.backward()
        self.assertEqual(latent.shape, (5, 4))
        torch.testing.assert_close(
            torch.linalg.vector_norm(latent, dim=1),
            torch.ones(5),
            atol=1.0e-5,
            rtol=1.0e-5,
        )
        self.assertIsNotNone(model.network[0].weight.grad)
        model.zero_grad(set_to_none=True)
        reward_latent = model(observations.detach())
        reward_prediction = model.predict_reward(reward_latent)
        reward_loss = torch.nn.functional.mse_loss(
            reward_prediction, torch.zeros(5, 1)
        )
        reward_loss.backward()
        self.assertEqual(reward_prediction.shape, (5, 1))
        self.assertIsNotNone(model.reward_predictor[0].weight.grad)

    def test_two_head_encoder_separates_reward_and_state_gradients(self):
        observations = torch.randn(6, 12)
        model = ObservationQueryTwoHeadEncoder(observation_size=12, latent_size=4)
        latent = model(observations)
        self.assertEqual(latent.shape, (6, 4))
        torch.testing.assert_close(torch.linalg.vector_norm(latent, dim=1), torch.ones(6))
        reward_prediction = model.predict_reward(observations)
        self.assertEqual(reward_prediction.shape, (6, 1))
        torch.nn.functional.mse_loss(reward_prediction, torch.zeros(6, 1)).backward()
        self.assertIsNotNone(model.reward_network[0].weight.grad)
        self.assertIsNone(model.state_network[0].weight.grad)
        model.zero_grad(set_to_none=True)
        state_loss = semantic_contrastive_loss(
            model(observations), observations, torch.zeros(6), state_weight=1.0
        )
        state_loss.backward()
        self.assertIsNotNone(model.state_network[0].weight.grad)
        self.assertIsNone(model.reward_network[0].weight.grad)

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
