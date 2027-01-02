import json
import tempfile
import unittest
from pathlib import Path

from train_stage4_distill import build_model, load_teacher_rows


class Stage4DistillTest(unittest.TestCase):
    def test_load_teacher_rows_keeps_valid_v7_rows(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "teacher.jsonl"
            good = {"scope": "a", "episode": 1, "role": "rally",
                    "features": [0.0] * 117, "dest": [0.0, 0.0],
                    "use_destination": True}
            bad_len = dict(good, features=[0.0] * 109)
            bad_nan = dict(good, features=[float("nan")] + [0.0] * 116)
            path.write_text("\n".join(json.dumps(r) for r in
                                      [good, bad_len, bad_nan]) + "\n",
                            encoding="utf-8")
            rows, skipped = load_teacher_rows(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(skipped, 2)

    def test_build_model_expands_candidate_a_to_v7(self):
        base = {
            "roles": ["engage-ranged", "retreat", "rally", "engage"],
            "hidden_layers": [2], "hidden": 2,
            "W1": [[0.0] * 2 for _ in range(109)],
            "b1": [0.0, 0.0],
            "Wr": [[0.0] * 4 for _ in range(2)],
            "br": [0.0, 0.0, 0.0, -30.0],
            "Wd": [[0.0] * 8 for _ in range(2)],
            "bd": [0.0] * 8,
        }
        model = build_model(base, 1)
        self.assertEqual(model.weights[0].shape, (117, 2))
        self.assertTrue((model.weights[0][109:] == 0.0).all())


if __name__ == "__main__":
    unittest.main()
