"""Tests for legacy and memory-mappable sequence dataset loading."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sequence_dataset_io import open_sequence_dataset


class SequenceDatasetIOTests(unittest.TestCase):
    def test_npy_directory_keeps_arrays_memory_mapped(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            np.save(root / "states.npy", np.arange(12, dtype=np.float32).reshape(3, 4))
            np.save(root / "rewards.npy", np.asarray([1.0, 2.0, 3.0], dtype=np.float32))

            with open_sequence_dataset(root) as dataset:
                self.assertIsInstance(dataset["states"], np.memmap)
                self.assertEqual(dataset["states"].shape, (3, 4))
                np.testing.assert_array_equal(dataset["rewards"], [1.0, 2.0, 3.0])

            self.assertTrue(dataset["states"]._mmap.closed)

    def test_legacy_npz_remains_supported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "dataset.npz"
            np.savez_compressed(
                path,
                states=np.ones((2, 3), dtype=np.float32),
                rewards=np.asarray([0.5, -0.5], dtype=np.float32),
            )

            with open_sequence_dataset(path) as dataset:
                self.assertEqual(dataset["states"].shape, (2, 3))
                np.testing.assert_array_equal(dataset["rewards"], [0.5, -0.5])

    def test_empty_npy_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "no .npy arrays"):
                with open_sequence_dataset(Path(temporary_directory)):
                    pass


if __name__ == "__main__":
    unittest.main()
