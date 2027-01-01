import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from train_stage2 import FEATURE_NAMES_V7, build_model, load_decisions


class Stage2TrainingTest(unittest.TestCase):
    def test_feature_block_names_and_count(self):
        self.assertEqual(len(FEATURE_NAMES_V7), 8)
        self.assertEqual(len(set(FEATURE_NAMES_V7)), 8)

    def test_expanded_base_weights_match_candidate_a_logits(self):
        rng = np.random.default_rng(0)
        base = {
            "roles": ["engage-ranged", "retreat", "rally", "engage"],
            "hidden_layers": [4], "hidden": 4,
            "W1": rng.normal(size=(109, 4)).tolist(),
            "b1": rng.normal(size=4).tolist(),
            "Wr": rng.normal(size=(4, 4)).tolist(),
            "br": rng.normal(size=4).tolist(),
            "Wd": rng.normal(size=(4, 8)).tolist(),
            "bd": rng.normal(size=8).tolist(),
        }
        model = build_model(base, 1)
        self.assertEqual(model.weights[0].shape, (117, 4))
        self.assertTrue(np.all(model.weights[0][109:] == 0.0))
        x = rng.random((5, 117))
        x[:, 109:] = 0.0
        _, logits_a, dest_a = model.forward(x)
        h = np.tanh(x[:, :109] @ np.array(base["W1"]) + np.array(base["b1"]))
        logits_b = h @ np.array(base["Wr"]) + np.array(base["br"])
        dest_b = (h @ np.array(base["Wd"]) + np.array(base["bd"])).reshape(-1, 4, 2)
        np.testing.assert_allclose(logits_a, logits_b, atol=1e-9)
        np.testing.assert_allclose(dest_a, dest_b, atol=1e-9)

    def test_only_won_episode_decisions_are_used(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            eps = d / "episodes.jsonl"
            eps.write_text("\n".join([
                json.dumps({"arena": "a", "episode": 1, "result": "win"}),
                json.dumps({"arena": "a", "episode": 2, "result": "loss"}),
            ]) + "\n", encoding="utf-8")
            log = d / "log.jsonl"
            row = {"scope": "a", "episode": 1, "role": "rally",
                   "features": [0.0] * 117, "dest": [0.0, 0.0],
                   "use_destination": True}
            bad = dict(row, episode=2)
            log.write_text(json.dumps(row) + "\n" + json.dumps(bad) + "\n",
                           encoding="utf-8")
            from train_stage2 import load_episode_results
            results = load_episode_results(eps, 1, 2)
            rows, unmatched, _ = load_decisions(log, results)
            self.assertEqual(len(rows), 1)
            self.assertEqual(unmatched, 0)


if __name__ == "__main__":
    unittest.main()
