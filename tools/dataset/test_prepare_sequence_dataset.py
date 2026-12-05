"""Unit tests for unified combat action-sequence record validation."""

import base64
import copy
import json
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from prepare_sequence_dataset import (
    DatasetError,
    convert_dataset,
    default_output_path,
    default_schema_path,
    parse_record,
)


class SequenceDatasetRecordTests(unittest.TestCase):
    def test_versioned_input_uses_versioned_schema_and_dataset_paths(self):
        input_path = Path("combat_action_sequences_v7.jsonl")
        self.assertEqual(
            default_schema_path(input_path).name,
            "combat_feature_schema_v7.json",
        )
        self.assertEqual(
            default_output_path(input_path).name,
            "combat_sequence_dataset_v7.npz",
        )

    def test_legacy_input_keeps_generic_default_paths(self):
        input_path = Path("combat_action_sequences.jsonl")
        self.assertEqual(default_schema_path(input_path).name, "combat_feature_schema.json")
        self.assertEqual(default_output_path(input_path).name, "combat_sequence_dataset.npz")

    def setUp(self):
        self.schema = {
            "schemaVersion": 2,
            "categoricalSchemaVersion": 2,
            "fingerprint": "sequence-test-fingerprint",
            "inputSize": 2,
            "featureNames": ["maid.health", "maid.inventory"],
        }
        self.vector = {
            "schemaVersion": 2,
            "categoricalSchemaVersion": 2,
            "schemaFingerprint": "sequence-test-fingerprint",
            "featureNames": ["maid.health", "maid.inventory"],
            "values": [0.5, 1.0],
            "entityTypeIds": ["minecraft:zombie"],
            "terrainGroundBlockIds": ["minecraft:stone"] * 289,
            "terrainFeetBlockIds": ["minecraft:air"] * 289,
            "terrainHeadBlockIds": ["minecraft:air"] * 289,
            "inventorySlots": [0, 1],
            "inventoryItemIds": ["minecraft:iron_sword", "minecraft:shield"],
            "inventoryCounts": [1, 1],
        }

    def make_record(self, terminal=False):
        return {
            "schemaVersion": 1,
            "experience": {
                "maidUuid": "00000000-0000-0000-0000-000000000001",
                "gameTime": 120,
                "actions": [
                    {"actionType": "MOVE_TO_CELL", "gridX": 1, "gridZ": -1, "targetIndex": -1, "durationTicks": 0},
                    {"actionType": "ATTACK_TARGET", "gridX": 0, "gridZ": 0, "targetIndex": 0, "durationTicks": 0},
                    {"actionType": "WAIT", "gridX": 0, "gridZ": 0, "targetIndex": -1, "durationTicks": 10},
                    {"actionType": "END_SEQUENCE", "gridX": 0, "gridZ": 0, "targetIndex": -1, "durationTicks": 0},
                ],
                "reward": 1.25,
                "terminal": terminal,
            },
            "observation": self.vector,
            "nextObservation": None if terminal else self.vector,
        }

    def test_ordered_movement_and_attack_sequence_is_parsed(self):
        parsed = parse_record(self.make_record(), self.schema)
        self.assertEqual([action[0] for action in parsed["actions"]], [0, 1, 2, 3])
        self.assertEqual(parsed["actions"][0][1:3], (1, -1))
        self.assertEqual(parsed["actions"][1][3], 0)
        self.assertEqual(parsed["actions"][2][4], 10)
        self.assertEqual(parsed["state"]["inventory"][0], (0, "minecraft:iron_sword", 1))

    def test_shield_actions_are_parsed_as_distinct_tokens(self):
        record = self.make_record()
        record["experience"]["actions"] = [
            {"actionType": "RAISE_SHIELD", "gridX": 0, "gridZ": 0, "targetIndex": -1, "durationTicks": 0},
            {"actionType": "LOWER_SHIELD", "gridX": 0, "gridZ": 0, "targetIndex": -1, "durationTicks": 0},
            {"actionType": "END_SEQUENCE", "gridX": 0, "gridZ": 0, "targetIndex": -1, "durationTicks": 0},
        ]
        parsed = parse_record(record, self.schema)
        self.assertEqual([action[0] for action in parsed["actions"]], [4, 5, 3])

    def test_terminal_record_does_not_require_next_observation(self):
        parsed = parse_record(self.make_record(terminal=True), self.schema)
        self.assertTrue(parsed["terminal"])
        self.assertIsNone(parsed["next_state"])

    def test_unknown_action_type_is_rejected(self):
        record = self.make_record()
        record["experience"]["actions"][0]["actionType"] = "RETREAT"
        with self.assertRaisesRegex(ValueError, "unknown actionType"):
            parse_record(record, self.schema)

    def test_out_of_grid_waypoint_is_rejected(self):
        record = self.make_record()
        record["experience"]["actions"][0]["gridX"] = 9
        with self.assertRaisesRegex(ValueError, "outside the 17x17 grid"):
            parse_record(record, self.schema)

    def test_attack_target_slot_is_bounded(self):
        record = self.make_record()
        record["experience"]["actions"][1]["targetIndex"] = 32
        with self.assertRaisesRegex(ValueError, "invalid ATTACK_TARGET"):
            parse_record(record, self.schema)

    def test_wait_duration_is_bounded(self):
        record = self.make_record()
        record["experience"]["actions"][2]["durationTicks"] = 201
        with self.assertRaisesRegex(ValueError, "invalid WAIT"):
            parse_record(record, self.schema)

    def test_equipment_arrays_must_have_equal_lengths(self):
        record = self.make_record()
        record["observation"]["inventoryCounts"] = []
        with self.assertRaisesRegex(ValueError, "must have equal lengths"):
            parse_record(record, self.schema)

    def test_next_observation_required_for_non_terminal(self):
        record = self.make_record()
        record["nextObservation"] = None
        with self.assertRaisesRegex(ValueError, "nextObservation must be an object"):
            parse_record(record, self.schema)




    def test_attack_target_must_reference_an_observed_entity(self):
        record = self.make_record()
        record["experience"]["actions"][1]["targetIndex"] = 1
        with self.assertRaisesRegex(ValueError, "outside the observed entity slots"):
            parse_record(record, self.schema)

    def test_observation_can_omit_redundant_feature_names(self):
        record = self.make_record()
        del record["observation"]["featureNames"]

        parsed = parse_record(record, self.schema)

        self.assertEqual(parsed["state"]["values"], [0.5, 1.0])
        self.assertEqual(parsed["next_state"]["values"], [0.5, 1.0])

    def test_float32_base64_observation_is_supported(self):
        record = self.make_record()
        packed = struct.pack("<2f", 0.5, 1.0)
        record["schemaVersion"] = 2
        record["observation"]["values"] = base64.b64encode(packed).decode("ascii")
        record["nextObservation"]["values"] = base64.b64encode(packed).decode("ascii")

        parsed = parse_record(record, self.schema)

        self.assertEqual(parsed["state"]["values"], [0.5, 1.0])
        self.assertEqual(parsed["next_state"]["values"], [0.5, 1.0])

    def test_invalid_float32_payload_size_is_rejected(self):
        record = self.make_record()
        record["schemaVersion"] = 2
        record["observation"]["values"] = base64.b64encode(b"bad").decode("ascii")
        with self.assertRaisesRegex(ValueError, "float32 payload"):
            parse_record(record, self.schema)

    def test_categorical_fields_are_required(self):
        record = self.make_record()
        del record["observation"]["entityTypeIds"]
        with self.assertRaisesRegex(ValueError, "missing categorical fields"):
            parse_record(record, self.schema)


    def test_conversion_reads_only_captured_append_only_prefix(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "combat_action_sequences.jsonl"
            schema_path = root / "combat_feature_schema.json"
            output_path = root / "combat_sequence_dataset.npz"
            schema_path.write_text(json.dumps(self.schema), encoding="utf-8")
            first_line = json.dumps(self.make_record(), ensure_ascii=False) + "\n"
            second_record = self.make_record(terminal=True)
            second_record["experience"]["gameTime"] = 121
            second_line = json.dumps(second_record, ensure_ascii=False) + "\n"
            input_path.write_text(first_line + second_line, encoding="utf-8")
            captured_bytes = len(input_path.read_bytes().splitlines(keepends=True)[0])

            summary = convert_dataset(
                input_path,
                schema_path,
                output_path,
                strict=True,
                input_bytes=captured_bytes,
            )

            self.assertEqual(summary["counts"]["accepted"], 1)
            self.assertEqual(summary["input_bytes"], captured_bytes)
            with np.load(output_path, allow_pickle=False) as dataset:
                self.assertEqual(dataset["states"].shape[0], 1)

    def test_conversion_rejects_input_boundary_inside_record(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "combat_action_sequences.jsonl"
            schema_path = root / "combat_feature_schema.json"
            output_path = root / "combat_sequence_dataset.npz"
            schema_path.write_text(json.dumps(self.schema), encoding="utf-8")
            line = json.dumps(self.make_record(), ensure_ascii=False) + "\n"
            input_path.write_text(line, encoding="utf-8")
            actual_line_bytes = len(input_path.read_bytes())

            with self.assertRaisesRegex(DatasetError, "splits a JSONL record"):
                convert_dataset(
                    input_path,
                    schema_path,
                    output_path,
                    strict=True,
                    input_bytes=actual_line_bytes - 2,
                )

    def test_conversion_exports_sequence_and_categorical_terrain_arrays(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "combat_action_sequences.jsonl"
            schema_path = root / "combat_feature_schema.json"
            output_path = root / "combat_sequence_dataset.npz"
            schema_path.write_text(json.dumps(self.schema), encoding="utf-8")
            input_path.write_text(
                json.dumps(self.make_record(), ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            summary = convert_dataset(input_path, schema_path, output_path, strict=True)

            self.assertEqual(summary["counts"]["accepted"], 1)
            self.assertEqual(list(root.glob(".sequence_dataset_staging_*")), [])
            self.assertEqual(summary["total_action_tokens"], 4)
            self.assertEqual(
                {
                    name: item["count"]
                    for name, item in summary["action_distribution"].items()
                },
                {
                    "MOVE_TO_CELL": 1,
                    "ATTACK_TARGET": 1,
                    "WAIT": 1,
                    "END_SEQUENCE": 1,
                    "RAISE_SHIELD": 0,
                    "LOWER_SHIELD": 0,
                },
            )
            self.assertEqual(
                summary["action_distribution"]["ATTACK_TARGET"]["sequence_count"],
                1,
            )
            with np.load(output_path, allow_pickle=False) as dataset:
                self.assertEqual(dataset["states"].shape, (1, 2))
                self.assertEqual(dataset["action_types"].shape, (1, 32))
                self.assertEqual(dataset["terrain_block_indices"].shape, (1, 289, 3))
                self.assertEqual(dataset["next_terrain_block_indices"].shape, (1, 289, 3))
                self.assertEqual(int(dataset["categorical_schema_version"]), 2)
                self.assertEqual(dataset["action_types"][0, :4].tolist(), [0, 1, 2, 3])

    def test_conversion_builds_strictly_prior_per_maid_history(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "combat_action_sequences.jsonl"
            schema_path = root / "combat_feature_schema.json"
            output_path = root / "combat_sequence_dataset.npz"
            earlier = self.make_record()
            earlier["experience"]["gameTime"] = 100
            later = self.make_record(terminal=True)
            later["experience"]["gameTime"] = 120
            schema_path.write_text(json.dumps(self.schema), encoding="utf-8")
            input_path.write_text(
                json.dumps(later) + "\n" + json.dumps(earlier) + "\n",
                encoding="utf-8",
            )

            convert_dataset(input_path, schema_path, output_path, strict=True)

            with np.load(output_path, allow_pickle=False) as dataset:
                history = dataset["recent_history"]
                self.assertEqual(history.shape, (2, 30, 16))
                earlier_row = int(np.flatnonzero(dataset["game_times"] == 100)[0])
                later_row = int(np.flatnonzero(dataset["game_times"] == 120)[0])
                self.assertTrue(np.all(history[earlier_row] == 0.0))
                self.assertAlmostEqual(float(history[later_row, -1, 8]), 4.0 / 32.0)
                self.assertAlmostEqual(float(history[later_row, -1, 6]), np.tanh(1.25 / 5.0))


    def test_two_pass_conversion_preserves_action_sequence_counts_and_same_time_history(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "combat_action_sequences.jsonl"
            schema_path = root / "combat_feature_schema.json"
            output_path = root / "combat_sequence_dataset.npz"
            first = self.make_record()
            second = self.make_record(terminal=True)
            first["experience"]["gameTime"] = 100
            second["experience"]["gameTime"] = 100
            second["experience"]["actions"] = [
                {"actionType": "RAISE_SHIELD", "gridX": 0, "gridZ": 0, "targetIndex": -1, "durationTicks": 0},
                {"actionType": "END_SEQUENCE", "gridX": 0, "gridZ": 0, "targetIndex": -1, "durationTicks": 0},
            ]
            later = self.make_record(terminal=True)
            later["experience"]["gameTime"] = 120
            schema_path.write_text(json.dumps(self.schema), encoding="utf-8")
            input_path.write_text(
                "\n".join(json.dumps(item) for item in (first, second, later)) + "\n",
                encoding="utf-8",
            )

            summary = convert_dataset(input_path, schema_path, output_path, strict=True)

            self.assertEqual(summary["counts"]["accepted"], 3)
            self.assertEqual(summary["action_distribution"]["RAISE_SHIELD"]["sequence_count"], 1)
            with np.load(output_path, allow_pickle=False) as dataset:
                history = dataset["recent_history"]
                self.assertTrue(np.all(history[0] == 0.0))
                self.assertTrue(np.all(history[1] == 0.0))
                self.assertAlmostEqual(float(history[2, -2, 8]), 4.0 / 32.0)
                self.assertAlmostEqual(float(history[2, -1, 8]), 2.0 / 32.0)

    def test_end_token_must_be_last(self):
        record = self.make_record()
        end_token = record["experience"]["actions"].pop()
        record["experience"]["actions"].insert(0, end_token)
        with self.assertRaisesRegex(ValueError, "END_SEQUENCE must be the final token"):
            parse_record(record, self.schema)

    def test_end_token_is_required(self):
        record = self.make_record()
        record["experience"]["actions"].pop()
        with self.assertRaisesRegex(ValueError, "must end with END_SEQUENCE"):
            parse_record(record, self.schema)


    def test_profiles_preserve_current_arrays_and_exact_vocabulary_ids(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "combat_action_sequences.jsonl"
            schema_path = root / "combat_feature_schema.json"
            all_output = root / "all.npz"
            normal_output = root / "normal.npz"
            first = self.make_record()
            next_vector = dict(self.vector)
            next_vector["entityTypeIds"] = ["minecraft:blaze", "minecraft:zombie"]
            next_vector["terrainGroundBlockIds"] = ["minecraft:netherrack"] + ["minecraft:stone"] * 288
            next_vector["inventorySlots"] = [0, 1, 2]
            next_vector["inventoryItemIds"] = [
                "minecraft:iron_sword", "minecraft:shield", "minecraft:bow"
            ]
            next_vector["inventoryCounts"] = [1, 1, 1]
            first["nextObservation"] = next_vector
            second = self.make_record(terminal=True)
            second["experience"]["gameTime"] = 121
            schema_path.write_text(json.dumps(self.schema), encoding="utf-8")
            input_path.write_text(
                json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8"
            )

            all_summary = convert_dataset(input_path, schema_path, all_output, True, profile="all")
            normal_summary = convert_dataset(input_path, schema_path, normal_output, True, profile="normal")

            self.assertEqual(all_summary["counts"], normal_summary["counts"])
            self.assertEqual(
                all_summary["entity_type_vocabulary_size"],
                normal_summary["entity_type_vocabulary_size"],
            )
            self.assertEqual(
                all_summary["terrain_block_vocabulary_size"],
                normal_summary["terrain_block_vocabulary_size"],
            )
            self.assertEqual(
                all_summary["equipment_vocabulary_size"],
                normal_summary["equipment_vocabulary_size"],
            )
            with np.load(all_output, allow_pickle=False) as full, np.load(
                normal_output, allow_pickle=False
            ) as normal:
                self.assertFalse(any(name.startswith("next_") for name in normal.files))
                self.assertEqual(set(name for name in full.files if not name.startswith("next_")),
                                 set(normal.files))
                for name in normal.files:
                    np.testing.assert_array_equal(full[name], normal[name])
                self.assertEqual(
                    normal["entity_type_vocabulary"].tolist(),
                    ["<padding>", "minecraft:blaze", "minecraft:zombie"],
                )
                self.assertEqual(
                    normal["terrain_block_vocabulary"].tolist(),
                    ["<padding>", "minecraft:air", "minecraft:netherrack", "minecraft:stone"],
                )
                self.assertEqual(
                    normal["equipment_vocabulary"].tolist(),
                    ["<padding>", "minecraft:bow", "minecraft:iron_sword", "minecraft:shield"],
                )

    def test_normal_profile_skips_only_next_numeric_validation(self):
        record = self.make_record()
        record["nextObservation"] = copy.deepcopy(record["observation"])
        record["nextObservation"]["values"] = [float("nan")]
        with self.assertRaisesRegex(ValueError, "values must contain exactly 2 numbers"):
            parse_record(record, self.schema, profile="all")
        parsed = parse_record(record, self.schema, profile="normal")
        self.assertIsNone(parsed["next_state"])
        self.assertEqual(
            parsed["next_vocabulary"]["entity_types"], ["minecraft:zombie"]
        )

    def test_both_profiles_reject_invalid_next_categorical_data(self):
        record = self.make_record()
        record["nextObservation"]["inventoryCounts"] = []
        for profile in ("all", "normal"):
            with self.subTest(profile=profile):
                with self.assertRaisesRegex(ValueError, "must have equal lengths"):
                    parse_record(record, self.schema, profile=profile)


    def test_conversion_profiles_skip_the_same_invalid_next_categorical_records(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "combat_action_sequences.jsonl"
            schema_path = root / "combat_feature_schema.json"
            all_output = root / "all.npz"
            normal_output = root / "normal.npz"
            valid = copy.deepcopy(self.make_record())
            invalid = copy.deepcopy(self.make_record())
            invalid["experience"]["gameTime"] = 121
            invalid["nextObservation"]["inventoryCounts"] = []
            schema_path.write_text(json.dumps(self.schema), encoding="utf-8")
            input_path.write_text(
                json.dumps(valid) + "\n" + json.dumps(invalid) + "\n",
                encoding="utf-8",
            )

            all_summary = convert_dataset(input_path, schema_path, all_output, False, profile="all")
            normal_summary = convert_dataset(input_path, schema_path, normal_output, False, profile="normal")

            self.assertEqual(all_summary["counts"], normal_summary["counts"])
            self.assertEqual(all_summary["counts"]["accepted"], 1)
            self.assertEqual(all_summary["counts"]["invalid"], 1)
            with np.load(all_output, allow_pickle=False) as full, np.load(
                normal_output, allow_pickle=False
            ) as normal:
                for name in normal.files:
                    np.testing.assert_array_equal(full[name], normal[name])


    def test_normal_profile_keeps_terminal_validation_and_rejects_next_observation(self):
        terminal = self.make_record(terminal=True)
        parsed = parse_record(terminal, self.schema, profile="normal")
        self.assertTrue(parsed["terminal"])
        self.assertIsNone(parsed["next_state"])
        terminal["nextObservation"] = self.vector
        with self.assertRaisesRegex(ValueError, "terminal record must not contain"):
            parse_record(terminal, self.schema, profile="normal")

    def test_conversion_reports_stage_timings_and_omits_next_arrays_in_normal_profile(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "combat_action_sequences.jsonl"
            schema_path = root / "combat_feature_schema.json"
            output_path = root / "normal.npz"
            schema_path.write_text(json.dumps(self.schema), encoding="utf-8")
            input_path.write_text(json.dumps(self.make_record()) + "\n", encoding="utf-8")

            summary = convert_dataset(
                input_path, schema_path, output_path, True, profile="normal"
            )

            self.assertEqual(
                set(summary["stage_timings"]),
                {"pass1_seconds", "pass2_seconds", "npz_compression_write_seconds"},
            )
            self.assertIn("pass1", summary["stage_peak_rss"])
            self.assertIn("pass2", summary["stage_peak_rss"])
            self.assertIn("npz_compression_write", summary["stage_peak_rss"])
            self.assertEqual(summary["npz_bytes"], output_path.stat().st_size)
            with np.load(output_path, allow_pickle=False) as dataset:
                self.assertFalse(any(name.startswith("next_") for name in dataset.files))


    def test_profile_benchmark_on_fixed_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "benchmark.jsonl"
            schema_path = root / "schema.json"
            schema = dict(self.schema)
            schema["inputSize"] = 512
            schema["featureNames"] = [f"feature.{index}" for index in range(512)]
            vector = dict(self.vector)
            vector["featureNames"] = schema["featureNames"]
            vector["values"] = [0.25] * 512
            next_vector = dict(vector)
            next_vector["entityTypeIds"] = ["minecraft:blaze"]
            with input_path.open("w", encoding="utf-8") as writer:
                for index in range(512):
                    record = self.make_record()
                    record["experience"]["gameTime"] = index
                    record["observation"] = vector
                    record["nextObservation"] = next_vector
                    writer.write(json.dumps(record, separators=(",", ":")) + "\n")
            schema_path.write_text(json.dumps(schema), encoding="utf-8")

            # Separate child processes keep peak-RSS high-water marks comparable.
            measurements = {}
            for profile in ("all", "normal"):
                output_path = root / f"{profile}.npz"
                command = [
                    sys.executable,
                    str(Path(__file__).with_name("prepare_sequence_dataset.py")),
                    "--input", str(input_path),
                    "--schema", str(schema_path),
                    "--output", str(output_path),
                    "--profile", profile,
                    "--strict",
                ]
                started = time.perf_counter()
                completed = subprocess.run(
                    command, capture_output=True, text=True, check=False
                )
                wall_seconds = time.perf_counter() - started
                self.assertEqual(
                    completed.returncode, 0,
                    msg=f"{profile} benchmark failed: {completed.stderr}",
                )
                summary = json.loads(completed.stdout)
                measurements[profile] = {
                    "wall_seconds": wall_seconds,
                    "stage_timings": summary["stage_timings"],
                    "peak_rss_bytes": summary["peak_rss_bytes"],
                    "npz_bytes": summary["npz_bytes"],
                }

            reduction = 1.0 - (
                measurements["normal"]["wall_seconds"]
                / measurements["all"]["wall_seconds"]
            )
            print(
                "PROFILE_BENCHMARK "
                + json.dumps({
                    "fixture_records": 512,
                    "fixture_input_bytes": input_path.stat().st_size,
                    "wall_time_reduction_ratio": reduction,
                    "measurements": measurements,
                }, sort_keys=True)
            )


if __name__ == "__main__":
    unittest.main()
