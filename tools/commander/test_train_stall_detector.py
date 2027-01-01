"""Tests for the Stage 1 learned stall detector trainer."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "commander" / "train_stall_detector.py"


class TrainStallDetectorTest(unittest.TestCase):
    def test_trains_seeded_detectors_and_preserves_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            teacher = tmp_path / "teacher.jsonl"
            with teacher.open("w", encoding="utf-8") as handle:
                for i in range(20):
                    # Separable synthetic data: positives have feature 0 high.
                    positive = i < 5
                    features = [1.0 if positive else 0.0] + [0.0] * 36
                    handle.write(json.dumps({
                        "label": 1 if positive else 0,
                        "episode": i,
                        "safety_eligible": True,
                        "features": features,
                    }) + "\n")
                handle.write(json.dumps({
                    "label": 1,
                    "episode": 99,
                    "safety_eligible": False,
                    "features": [1.0] + [0.0] * 36,
                }) + "\n")
            base = tmp_path / "base.json"
            base.write_text(json.dumps({
                "schema": "commander_nn2_v5",
                "stall_break_engage": {"enabled": True},
            }), encoding="utf-8")
            out_dir = tmp_path / "out"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--teacher", str(teacher),
                 "--base-weights", str(base), "--out-dir", str(out_dir),
                 "--prefix", "det", "--seeds", "1,2"],
                capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(0, result.returncode, result.stderr)
            summary = json.loads((out_dir / "det_summary.json").read_text(
                encoding="utf-8"))
            self.assertEqual(20, summary["eligible_rows"])
            self.assertEqual(5, summary["positives"])
            for seed in ("1", "2"):
                weights = json.loads(
                    (out_dir / f"det_s{seed}.json").read_text(encoding="utf-8"))
                stall = weights["stall_break_engage"]
                self.assertNotIn("training_log", stall)
                detector = stall["detector"]
                self.assertEqual("learned", detector["type"])
                self.assertEqual(37, len(detector["feature_indices"]))
                self.assertEqual(37, len(detector["mean"]))
                self.assertEqual(37, len(detector["std"]))
                self.assertEqual(37, len(detector["weights"]))
                self.assertGreater(detector["threshold"], 0.0)
                self.assertLess(detector["threshold"], 1.0)


if __name__ == "__main__":
    unittest.main()
