import json
import tempfile
import unittest
from pathlib import Path

from generate_command_teacher import generate


class CommandTeacherTests(unittest.TestCase):
    def setUp(self):
        feature_names = [
            "maid.holding_ranged_weapon",
            "maid.ranged_ammo_count",
            "entities[0].relative_x",
            "entities[0].relative_z",
            "entities[0].allied",
        ]
        feature_names.extend(
            f"terrain[{x},{z}].standable"
            for z in range(-8, 9)
            for x in range(-8, 9)
        )
        self.schema = {
            "schemaVersion": 2,
            "categoricalSchemaVersion": 2,
            "fingerprint": "teacher-test-schema",
            "inputSize": len(feature_names),
            "featureNames": feature_names,
        }
        values = [1.0, 1.0, 0.25, 0.0, 0.0] + [1.0] * 289
        self.observation = {
            "schemaVersion": 2,
            "categoricalSchemaVersion": 2,
            "schemaFingerprint": "teacher-test-schema",
            "featureNames": feature_names,
            "values": values,
            "entityTypeIds": ["minecraft:zombie"],
            "terrainGroundBlockIds": ["minecraft:stone"] * 289,
            "terrainFeetBlockIds": ["minecraft:air"] * 289,
            "terrainHeadBlockIds": ["minecraft:air"] * 289,
            "inventorySlots": [],
            "inventoryItemIds": [],
            "inventoryCounts": [],
        }
        self.record = {
            "schemaVersion": 1,
            "experience": {
                "maidUuid": "00000000-0000-0000-0000-000000000001",
                "gameTime": 100,
                "reward": 0.0,
                "terminal": True,
                "actions": [{
                    "actionType": "END_SEQUENCE",
                    "gridX": 0,
                    "gridZ": 0,
                    "targetIndex": -1,
                    "durationTicks": 0,
                }],
            },
            "observation": self.observation,
            "nextObservation": None,
        }

    def test_generates_six_command_families_with_valid_action_sequences(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schema_path = root / "schema.json"
            input_path = root / "source.jsonl"
            output_path = root / "teacher.jsonl"
            invalid_path = root / "invalid.jsonl"
            report_path = root / "report.json"
            schema_path.write_text(json.dumps(self.schema), encoding="utf-8")
            input_path.write_text(json.dumps(self.record) + "\n", encoding="utf-8")

            report = generate(
                input_path, schema_path, output_path, invalid_path, report_path, 4, 0
            )
            generated = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]

            self.assertEqual(report["accepted_by_command"], {
                "move_to_point": 1,
                "attack_target": 1,
                "hold_ranged_preferred": 1,
                "retreat": 1,
                "left_flank": 1,
                "right_flank": 1,
            })
            self.assertEqual(len(generated), 6)
            self.assertEqual(generated[0]["experience"]["actions"][0]["actionType"], "MOVE_TO_CELL")
            self.assertEqual(generated[0]["experience"]["actions"][-1]["actionType"], "END_SEQUENCE")
            self.assertEqual(generated[1]["experience"]["actions"][0]["targetIndex"], 0)
            self.assertEqual(generated[2]["command"]["approach"], "retreat")
            self.assertFalse(generated[5]["command"]["allow_melee"])
            self.assertEqual(generated[5]["command"]["engagement"], "ranged_preferred")

    def test_records_invalid_ranged_teacher_when_weapon_is_missing(self):
        self.observation["values"][0] = 0.0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schema_path = root / "schema.json"
            input_path = root / "source.jsonl"
            output_path = root / "teacher.jsonl"
            invalid_path = root / "invalid.jsonl"
            report_path = root / "report.json"
            schema_path.write_text(json.dumps(self.schema), encoding="utf-8")
            input_path.write_text(json.dumps(self.record) + "\n", encoding="utf-8")

            report = generate(
                input_path, schema_path, output_path, invalid_path, report_path, 4, 0
            )
            invalid = [json.loads(line) for line in invalid_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(report["accepted_by_command"], {
                "move_to_point": 1,
                "attack_target": 1,
                "retreat": 1,
                "left_flank": 1,
                "right_flank": 1,
            })
            self.assertTrue(any(item["reason"] == "ranged_weapon_missing" for item in invalid))


if __name__ == "__main__":
    unittest.main()
