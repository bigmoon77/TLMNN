"""Unit tests for MaidMind replay record validation."""

import unittest

from prepare_dataset import parse_record


class DatasetRecordTests(unittest.TestCase):
    def setUp(self):
        self.schema = {
            "schemaVersion": 1,
            "fingerprint": "test-fingerprint",
            "inputSize": 2,
            "featureNames": ["maid.health", "maid.inventory"],
        }
        self.vector = {
            "schemaVersion": 1,
            "schemaFingerprint": "test-fingerprint",
            "featureNames": ["maid.health", "maid.inventory"],
            "values": [0.5, 1.0],
        }

    def make_record(self, terminal=False):
        return {
            "schemaVersion": 2,
            "experience": {
                "maidUuid": "00000000-0000-0000-0000-000000000001",
                "gameTime": 120,
                "actionId": 3,
                "reward": 1.25,
                "terminal": terminal,
            },
            "observation": self.vector,
            "nextObservation": None if terminal else self.vector,
        }

    def test_non_terminal_record_is_parsed(self):
        parsed = parse_record(self.make_record(), self.schema)
        self.assertEqual(parsed[1], 3)
        self.assertEqual(parsed[2], 1.25)
        self.assertFalse(parsed[4])
        self.assertEqual(parsed[0], [0.5, 1.0])
        self.assertEqual(parsed[3], [0.5, 1.0])

    def test_terminal_record_uses_zero_next_state(self):
        parsed = parse_record(self.make_record(terminal=True), self.schema)
        self.assertTrue(parsed[4])
        self.assertEqual(parsed[3], [0.0, 0.0])

    def test_legacy_record_is_marked(self):
        self.assertEqual(parse_record({"schemaVersion": 1}, self.schema), "legacy")

    def test_schema_fingerprint_mismatch_is_rejected(self):
        record = self.make_record()
        record["observation"] = dict(self.vector, schemaFingerprint="wrong")
        with self.assertRaisesRegex(ValueError, "schemaFingerprint mismatch"):
            parse_record(record, self.schema)

    def test_non_finite_feature_is_rejected(self):
        record = self.make_record()
        record["observation"] = dict(self.vector, values=[float("nan"), 1.0])
        with self.assertRaisesRegex(ValueError, "not finite"):
            parse_record(record, self.schema)

    def test_invalid_action_is_rejected(self):
        record = self.make_record()
        record["experience"]["actionId"] = 9
        with self.assertRaisesRegex(ValueError, "unknown actionId"):
            parse_record(record, self.schema)

    def test_terminal_record_cannot_have_next_state(self):
        record = self.make_record(terminal=True)
        record["nextObservation"] = self.vector
        with self.assertRaisesRegex(ValueError, "must not contain nextObservation"):
            parse_record(record, self.schema)


if __name__ == "__main__":
    unittest.main()
