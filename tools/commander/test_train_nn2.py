import unittest

import numpy as np

from train_nn2 import zero_history_block


class HistoryDropoutTests(unittest.TestCase):
    def test_zeroes_only_history_block_on_sampled_rows(self):
        x = np.ones((1000, 101), dtype=np.float64)
        out = zero_history_block(x, 85, 16, 0.3, np.random.default_rng(7))
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(np.all(x == 1.0), "input must not be mutated")
        dropped = np.all(out[:, 85:101] == 0.0, axis=1)
        kept = np.all(out[:, 85:101] == 1.0, axis=1)
        self.assertTrue(np.all(dropped | kept))
        self.assertTrue(np.all(out[:, :85] == 1.0))
        self.assertGreater(dropped.mean(), 0.25)
        self.assertLess(dropped.mean(), 0.35)

    def test_zero_probability_keeps_history(self):
        x = np.ones((20, 101), dtype=np.float64)
        out = zero_history_block(x, 85, 16, 0.0, np.random.default_rng(1))
        self.assertTrue(np.array_equal(out, x))


if __name__ == "__main__":
    unittest.main()
