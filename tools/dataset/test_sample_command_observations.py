import json
import tempfile
import unittest
from pathlib import Path

from sample_command_observations import sample_observations


class SampleCommandObservationTests(unittest.TestCase):
    def test_samples_real_lines_at_a_fixed_interval_without_mutating_them(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            output = root / "sampled.jsonl"
            records = [
                {"experience": {"gameTime": index}, "payload": index}
                for index in range(10)
            ]
            source.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            report = sample_observations(source, output, every=3, offset=1)

            sampled = [
                json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([item["payload"] for item in sampled], [1, 4, 7])
            self.assertEqual(report["lines_read"], 10)
            self.assertEqual(report["selected_records"], 3)
            self.assertEqual(report["first_game_time"], 1)
            self.assertEqual(report["last_game_time"], 7)
            self.assertEqual(len(source.read_text(encoding="utf-8").splitlines()), 10)

    def test_rejects_invalid_sampling_configuration_and_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                sample_observations(source, root / "sample.jsonl", every=0)
            with self.assertRaises(ValueError):
                sample_observations(source, root / "sample.jsonl", every=3, offset=3)
            with self.assertRaises(ValueError):
                sample_observations(source, source, every=3, offset=1)


if __name__ == "__main__":
    unittest.main()
