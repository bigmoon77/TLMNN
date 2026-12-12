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
            self.assertEqual(generated[0]["teacher"]["rule_version"], "command_teacher_v2")
            self.assertEqual(report["ranged_preferred_eligibility"], {
                "observations_seen": 1,
                "ranged_weapon_observations": 1,
                "ranged_ammo_observations": 1,
                "weapon_and_ammo_observations": 1,
                "ineligible_observations": 0,
                "ineligible_reasons": {},
                "teacher_samples": 1,
                "status": "eligible",
            })
            self.assertEqual(generated[0]["experience"]["actions"][0]["actionType"], "MOVE_TO_CELL")
            self.assertEqual(generated[0]["experience"]["actions"][-1]["actionType"], "END_SEQUENCE")
            self.assertEqual(generated[1]["experience"]["actions"][0]["targetIndex"], 0)
            self.assertEqual(generated[2]["command"]["approach"], "retreat")
            self.assertFalse(generated[5]["command"]["allow_melee"])
            self.assertEqual(generated[5]["command"]["engagement"], "ranged_preferred")

    def test_skips_ranged_teacher_when_weapon_is_missing_without_invalidating_record(self):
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
            self.assertEqual(invalid, [])
            self.assertEqual(report["invalid_records"], 0)
            self.assertEqual(report["ranged_preferred_eligibility"]["weapon_and_ammo_observations"], 0)
            self.assertEqual(report["ranged_preferred_eligibility"]["ineligible_observations"], 1)
            self.assertEqual(
                report["ranged_preferred_eligibility"]["ineligible_reasons"],
                {"ranged_weapon_missing": 1},
            )
            self.assertEqual(
                report["ranged_preferred_eligibility"]["status"],
                "not_evaluable_no_observed_ranged_equipment",
            )

    def test_far_target_produces_distinct_flank_goals_inside_grid(self):
        from generate_command_teacher import _flank_goal
        left = _flank_goal(13.4, 14.75, "left")
        right = _flank_goal(13.4, 14.75, "right")
        self.assertNotEqual(left, right)
        self.assertTrue(all(-8 <= coordinate <= 8 for coordinate in left + right))

    def test_rejects_schema_without_ranged_equipment_evidence(self):
        self.schema["featureNames"].remove("maid.holding_ranged_weapon")
        self.schema["inputSize"] = len(self.schema["featureNames"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schema_path = root / "schema.json"
            input_path = root / "source.jsonl"
            schema_path.write_text(json.dumps(self.schema), encoding="utf-8")
            input_path.write_text(json.dumps(self.record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing ranged-equipment evidence"):
                generate(
                    input_path, schema_path, root / "teacher.jsonl",
                    root / "invalid.jsonl", root / "report.json", 4, 0
                )


if __name__ == "__main__":
    unittest.main()
