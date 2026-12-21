import unittest

import numpy as np

from train_nn2 import CommanderMlp2, parse_extra_dataset, zero_history_block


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

    def test_parse_extra_dataset_weight_spec(self):
        self.assertEqual(parse_extra_dataset("run/grade_S.json@2.0"),
                         ("run/grade_S.json", 2.0))
        self.assertEqual(parse_extra_dataset("run/grade_C.json"), ("run/grade_C.json", 1.0))

    def test_zero_weight_sample_does_not_affect_update(self):
        x = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float64)
        dest = np.array([[0.0, 0.0], [1.0, -1.0]], dtype=np.float64)
        roles = np.array([0, 1], dtype=np.int64)
        use = np.array([True, True], dtype=bool)
        weighted = CommanderMlp2(2, 4, 2, seed=3)
        named = CommanderMlp2(2, 4, 2, seed=3)
        weighted.train(x, dest, roles, use, epochs=2, batch=2, seed=9,
                       sample_weights=np.array([1.0, 0.0]))
        named.train(x[:1], dest[:1], roles[:1], use[:1], epochs=2, batch=1, seed=9,
                    sample_weights=np.array([1.0]))
        for a, b in zip(weighted.weights + [weighted.Wr, weighted.Wd],
                        named.weights + [named.Wr, named.Wd]):
            self.assertTrue(np.allclose(a, b))


if __name__ == "__main__":
    unittest.main()
