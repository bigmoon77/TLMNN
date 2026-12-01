from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from episodic_memory import ObservationQueryTwoHeadEncoder
from memory_conditioning import EpisodicMemoryRuntime, compute_memory_features


class EpisodicMemoryRuntimeTests(unittest.TestCase):
    def _create_runtime(self, directory: Path) -> EpisodicMemoryRuntime:
        fingerprint = "test-schema"
        encoder = ObservationQueryTwoHeadEncoder(observation_size=3, latent_size=2)
        checkpoint_path = directory / "query.pt"
        memory_path = directory / "memory.npz"
        training_indices = np.asarray([0, 1, 2], dtype=np.int64)
        torch.save(
            {
                "format_version": 4,
                "schema_fingerprint": fingerprint,
                "observation_size": 3,
                "latent_size": 2,
                "training_indices": training_indices.tolist(),
                "normalization_mean": [0.0, 0.0, 0.0],
                "normalization_std": [1.0, 1.0, 1.0],
                "model_state_dict": encoder.state_dict(),
            },
            checkpoint_path,
        )
        np.savez_compressed(
            memory_path,
            schema_fingerprint=np.asarray(fingerprint),
            vectors=np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32),
            maid_uuids=np.asarray(["maid-a", "maid-b", "maid-c"]),
            game_times=np.asarray([10, 20, 30], dtype=np.int64),
            rewards=np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
            sample_indices=training_indices,
        )
        return EpisodicMemoryRuntime(
            checkpoint_path,
            memory_path,
            fingerprint,
            3,
            torch.device("cpu"),
        )

    def test_retrieval_excludes_same_tick_and_future_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            runtime = self._create_runtime(Path(temporary_directory))
            context, memories = runtime.retrieve(
                np.asarray([1.0, 0.0], dtype=np.float32),
                game_time=20,
                top_k=5,
            )

            self.assertEqual(len(memories), 1)
            self.assertEqual(memories[0]["gameTime"], 10)
            np.testing.assert_allclose(context, [1.0, 0.0], atol=1.0e-6)

    def test_retrieval_returns_zero_context_when_no_history_exists(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            runtime = self._create_runtime(Path(temporary_directory))
            context, memories = runtime.retrieve(
                np.asarray([1.0, 0.0], dtype=np.float32),
                game_time=10,
                top_k=5,
            )

            self.assertEqual(memories, [])
            np.testing.assert_array_equal(context, np.zeros(2, dtype=np.float32))

    def test_offline_features_are_built_from_prior_memory_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            runtime = self._create_runtime(Path(temporary_directory))
            states = np.asarray(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                dtype=np.float32,
            )
            features = compute_memory_features(
                states,
                np.asarray([15, 25], dtype=np.int64),
                runtime,
                batch_size=1,
            )

            self.assertEqual(features.shape, (2, 2))
            self.assertGreater(float(np.linalg.norm(features[0])), 0.99)
            self.assertGreater(float(np.linalg.norm(features[1])), 0.99)
            self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
