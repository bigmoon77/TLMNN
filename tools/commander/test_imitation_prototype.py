import os, sys, unittest
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from imitation_prototype import MLP, load_trajectory, make_dataset, teacher

class TestImitation(unittest.TestCase):
    def test_teacher_roles(self):
        c = np.zeros(3); m = np.array([1.0, 0, 0]); t = np.array([8.0, 0, 0])
        self.assertEqual(teacher(3, 0, m, c, 1.0, None)[0], "rally")
        self.assertEqual(teacher(3, 0, m, c, 1.0, t)[0], "engage")
        self.assertEqual(teacher(3, 0, m, c, 0.2, t)[0], "retreat")
    def test_dataset_shapes(self):
        X, Y, R = make_dataset(100)
        self.assertEqual(X.shape, (100, 8)); self.assertEqual(Y.shape, (100, 2))
    def test_training_learns(self):
        X, Y, R = make_dataset(12000)
        model = MLP().train(X[:10800], Y[:10800], R[:10800], epochs=60)
        mean_err, _, role_acc = model.evaluate(X[10800:], Y[10800:], R[10800:])
        self.assertLess(mean_err, 3.5); self.assertGreater(role_acc, 0.8)
    def test_sample_trajectory(self):
        path = os.path.join(os.path.dirname(__file__), "sample_trajectory.jsonl")
        rows = load_trajectory(path)
        self.assertGreater(len(rows), 0)
        self.assertIn("maids", rows[0])

if __name__ == "__main__":
    unittest.main()
