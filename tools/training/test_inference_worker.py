"""Protocol and checkpoint compatibility tests for the inference worker."""

import tempfile
import unittest

import numpy as np
from pathlib import Path

import torch

from inference_worker import InferenceError, UnifiedPolicyInference
from unified_combat_policy import UnifiedCombatPolicy
from episodic_memory import ObservationQueryTwoHeadEncoder


class UnifiedPolicyInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.checkpoint_path = Path(self.temporary_directory.name) / "policy.pt"
        model_config = {
            "input_size": 9 + 32 * 12 + 17 * 17 * 9,
            "maid_feature_count": 9,
            "entity_vocabulary_size": 2,
            "terrain_block_vocabulary_size": 2,
            "equipment_vocabulary_size": 2,
            "inventory_slot_count": 4,
            "model_width": 32,
            "attention_heads": 4,
            "encoder_layers": 1,
            "decoder_layers": 1,
        }
        model = UnifiedCombatPolicy(**model_config)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "schema_version": 2,
                "categorical_schema_version": 2,
                "schema_fingerprint": "test-schema",
                "entity_type_vocabulary": ["<padding>", "minecraft:zombie"],
                "terrain_block_vocabulary": ["<padding>", "minecraft:stone"],
                "equipment_vocabulary": ["<padding>", "minecraft:iron_sword"],
            },
            self.checkpoint_path,
        )
        self.inference = UnifiedPolicyInference(self.checkpoint_path, "cpu")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def make_observation(self):
        return {
            "schemaVersion": 2,
            "categoricalSchemaVersion": 2,
            "schemaFingerprint": "test-schema",
            "values": [0.0] * (9 + 32 * 12 + 17 * 17 * 9),
            "entityTypeIds": [],
            "terrainGroundBlockIds": ["minecraft:stone"] * 289,
            "terrainFeetBlockIds": ["minecraft:stone"] * 289,
            "terrainHeadBlockIds": ["minecraft:air"] * 289,
            "inventorySlots": [1],
            "inventoryItemIds": ["minecraft:iron_sword"],
            "inventoryCounts": [1],
        }

    def test_command_conditioned_checkpoint_accepts_command_payload(self):
        input_size = 9 + 32 * 12 + 17 * 17 * 9
        model_config = {
            "input_size": input_size,
            "maid_feature_count": 9,
            "entity_vocabulary_size": 2,
            "terrain_block_vocabulary_size": 2,
            "equipment_vocabulary_size": 2,
            "inventory_slot_count": 4,
            "model_width": 32,
            "attention_heads": 4,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "command_conditioning_enabled": True,
        }
        model = UnifiedCombatPolicy(**model_config)
        checkpoint_path = Path(self.temporary_directory.name) / "command-policy.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "model_config": model_config,
            "schema_version": 2,
            "categorical_schema_version": 2,
            "schema_fingerprint": "test-schema",
            "command_schema_version": 1,
            "entity_type_vocabulary": ["<padding>", "minecraft:zombie"],
            "terrain_block_vocabulary": ["<padding>", "minecraft:stone"],
            "equipment_vocabulary": ["<padding>", "minecraft:iron_sword"],
        }, checkpoint_path)
        inference = UnifiedPolicyInference(checkpoint_path, "cpu")
        observation = self.make_observation()
        observation["command"] = {
            "command_schema_version": 1,
            "role": "flanker",
            "objective": "attack_target",
            "target_kind": "hostile",
            "target_slot": 0,
            "goal_dx": 2.0,
            "goal_dz": -1.0,
            "approach": "right_flank",
            "engagement": "ranged_preferred",
            "allow_melee": False,
            "retreat_health_ratio": 0.35,
            "priority": 0.9,
            "duration_ticks": 200,
        }

        response = inference.predict(observation)

        self.assertTrue(response["ok"])
        self.assertEqual(response["actions"][-1]["actionType"], "END_SEQUENCE")

    def test_legacy_checkpoint_rejects_non_neutral_command(self):
        observation = self.make_observation()
        observation["command"] = {
            "command_schema_version": 1,
            "role": "assault",
            "objective": "move_to_point",
            "target_kind": "position",
            "target_slot": -1,
            "goal_dx": 1.0,
            "goal_dz": 0.0,
            "approach": "direct",
            "engagement": "free",
            "allow_melee": True,
            "retreat_health_ratio": 0.0,
            "priority": 0.5,
            "duration_ticks": 100,
        }
        with self.assertRaisesRegex(InferenceError, "requires a command-conditioned checkpoint"):
            self.inference.predict(observation)

    def test_legacy_checkpoint_version_is_resolved(self):
        self.assertEqual(self.inference.model_format_version, 0)
        self.assertEqual(
            self.inference.checkpoint_metadata_source,
            "legacy_top_level_fields",
        )

    def test_legacy_checkpoint_is_upgraded_for_recent_history(self):
        self.assertTrue(self.inference.checkpoint_upgraded)
        self.assertEqual(
            self.inference.model_config["recent_history_feature_size"],
            16,
        )
        self.assertEqual(float(self.inference.model.recent_history_gate), 0.0)

        observation = self.make_observation()
        history_entry = [0.0] * 16
        history_entry[0] = 0.5
        history_entry[8] = 0.25
        observation["recentSequenceHistory"] = [history_entry]
        response = self.inference.predict(observation)
        self.assertTrue(response["ok"])

    def test_predict_returns_valid_sequence_protocol(self):
        response = self.inference.predict(self.make_observation())

        self.assertTrue(response["ok"])
        self.assertEqual(response["schemaVersion"], 2)
        self.assertEqual(response["schemaFingerprint"], "test-schema")
        self.assertGreaterEqual(response["inferenceTimeMs"], 0.0)
        for timing_key in (
            "preparationTimeMs",
            "memoryRetrievalTimeMs",
            "policyGenerateTimeMs",
            "predictTotalTimeMs",
        ):
            self.assertGreaterEqual(response[timing_key], 0.0)
        self.assertGreaterEqual(
            response["predictTotalTimeMs"],
            response["preparationTimeMs"],
        )
        self.assertEqual(response["actions"][-1]["actionType"], "END_SEQUENCE")
        self.assertLessEqual(len(response["actions"]), 32)

    def test_predict_reports_policy_distribution_diagnostics(self):
        response = self.inference.predict(self.make_observation())

        self.assertTrue(response["ok"])
        diagnostics = response["generationDiagnostics"]
        self.assertGreaterEqual(len(diagnostics), 1)
        for step in diagnostics:
            self.assertIn("actionTypeId", step)
            self.assertGreaterEqual(step["actionTypeEntropy"], 0.0)
            self.assertLessEqual(step["actionTypeTopProbability"], 1.0)
            self.assertGreaterEqual(step["selectedActionTypeProbability"], 0.0)
            self.assertLessEqual(step["selectedActionTypeProbability"], 1.0)
            if "conditionalEntropy" in step:
                self.assertGreaterEqual(step["conditionalEntropy"], 0.0)
                self.assertLessEqual(step["conditionalTopProbability"], 1.0)
                self.assertGreaterEqual(step["selectedConditionalProbability"], 0.0)
                self.assertLessEqual(step["selectedConditionalProbability"], 1.0)

    def test_predict_batch_runs_multiple_observations(self):
        observations = [self.make_observation(), self.make_observation()]
        history_entry = [0.0] * 16
        history_entry[0] = 0.5
        history_entry[8] = 0.25
        observations[1]["recentSequenceHistory"] = [history_entry]
        observations[1]["stochastic"] = True
        observations[1]["noiseScale"] = 0.2
        responses = self.inference.predict_batch(observations)
        self.assertEqual(len(responses), 2)
        self.assertTrue(all(response["ok"] for response in responses))
        self.assertTrue(all(response["batchSize"] == 2 for response in responses))
        self.assertTrue(
            all(
                response["actions"][-1]["actionType"] == "END_SEQUENCE"
                for response in responses
            )
        )

    def test_predict_accepts_recent_sequence_history(self):
        input_size = 9 + 32 * 12 + 17 * 17 * 9
        model_config = {
            "input_size": input_size,
            "maid_feature_count": 9,
            "entity_vocabulary_size": 2,
            "terrain_block_vocabulary_size": 2,
            "equipment_vocabulary_size": 2,
            "inventory_slot_count": 4,
            "model_width": 32,
            "attention_heads": 4,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "recent_history_feature_size": 16,
        }
        model = UnifiedCombatPolicy(**model_config)
        checkpoint_path = Path(self.temporary_directory.name) / "history-policy.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "schema_version": 2,
                "categorical_schema_version": 2,
                "schema_fingerprint": "test-schema",
                "entity_type_vocabulary": ["<padding>", "minecraft:zombie"],
                "terrain_block_vocabulary": ["<padding>", "minecraft:stone"],
                "equipment_vocabulary": ["<padding>", "minecraft:iron_sword"],
            },
            checkpoint_path,
        )
        inference = UnifiedPolicyInference(checkpoint_path, "cpu")
        observation = self.make_observation()
        summary = [0.0] * 16
        summary[0] = 0.75
        summary[6] = 0.2
        summary[8] = 0.25
        observation["recentSequenceHistory"] = [summary]

        response = inference.predict(observation)

        self.assertTrue(response["ok"])
        self.assertEqual(response["actions"][-1]["actionType"], "END_SEQUENCE")

    def test_predict_rejects_malformed_recent_sequence_history(self):
        observation = self.make_observation()
        observation["recentSequenceHistory"] = [[0.0] * 15]

        with self.assertRaisesRegex(InferenceError, "exactly 16 features"):
            self.inference.predict(observation)

    def test_predict_accepts_configured_logit_noise(self):
        observation = self.make_observation()
        observation["noiseScale"] = 1.25

        response = self.inference.predict(observation)

        self.assertTrue(response["ok"])
        self.assertEqual(response["actions"][-1]["actionType"], "END_SEQUENCE")

    def test_predict_rejects_negative_logit_noise(self):
        observation = self.make_observation()
        observation["noiseScale"] = -0.1

        with self.assertRaisesRegex(InferenceError, "noiseScale"):
            self.inference.predict(observation)

    def test_memory_conditioned_worker_uses_prior_retrieved_context(self):
        input_size = 9 + 32 * 12 + 17 * 17 * 9
        model_config = {
            "input_size": input_size,
            "maid_feature_count": 9,
            "entity_vocabulary_size": 2,
            "terrain_block_vocabulary_size": 2,
            "equipment_vocabulary_size": 2,
            "inventory_slot_count": 4,
            "model_width": 32,
            "attention_heads": 4,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "memory_size": 64,
        }
        policy = UnifiedCombatPolicy(**model_config)
        memory_policy_path = Path(self.temporary_directory.name) / "memory-policy.pt"
        torch.save(
            {
                "model_state_dict": policy.state_dict(),
                "model_config": model_config,
                "schema_version": 2,
                "categorical_schema_version": 2,
                "schema_fingerprint": "test-schema",
                "entity_type_vocabulary": ["<padding>", "minecraft:zombie"],
                "terrain_block_vocabulary": ["<padding>", "minecraft:stone"],
                "equipment_vocabulary": ["<padding>", "minecraft:iron_sword"],
            },
            memory_policy_path,
        )

        query_encoder = ObservationQueryTwoHeadEncoder(input_size, latent_size=64)
        state = torch.zeros(1, input_size)
        with torch.inference_mode():
            query_vector = query_encoder(state).cpu().numpy()[0]
        query_checkpoint_path = Path(self.temporary_directory.name) / "query.pt"
        torch.save(
            {
                "format_version": 4,
                "schema_fingerprint": "test-schema",
                "observation_size": input_size,
                "latent_size": 64,
                "training_indices": [0],
                "normalization_mean": [0.0] * input_size,
                "normalization_std": [1.0] * input_size,
                "model_state_dict": query_encoder.state_dict(),
            },
            query_checkpoint_path,
        )
        memory_path = Path(self.temporary_directory.name) / "memory.npz"
        np.savez_compressed(
            memory_path,
            schema_fingerprint=np.asarray("test-schema"),
            vectors=query_vector[None, :],
            maid_uuids=np.asarray(["maid-history"]),
            game_times=np.asarray([1], dtype=np.int64),
            rewards=np.asarray([2.0], dtype=np.float32),
            sample_indices=np.asarray([0], dtype=np.int64),
        )

        inference = UnifiedPolicyInference(
            memory_policy_path,
            "cpu",
            query_checkpoint_path,
            memory_path,
        )
        observation = self.make_observation()
        observation["gameTime"] = 10
        response = inference.predict(observation)

        self.assertTrue(response["ok"])
        self.assertEqual(len(response["memories"]), 1)
        self.assertEqual(response["memories"][0]["gameTime"], 1)
        self.assertEqual(response["memories"][0]["maidUuid"], "maid-history")

    def test_rejects_schema_fingerprint_mismatch(self):
        observation = self.make_observation()
        observation["schemaFingerprint"] = "different-schema"

        with self.assertRaisesRegex(InferenceError, "fingerprint mismatch"):
            self.inference.predict(observation)

    def test_rejects_inventory_slots_outside_checkpoint_shape(self):
        observation = self.make_observation()
        observation["inventorySlots"] = [4]
        observation["inventoryItemIds"] = ["minecraft:iron_sword"]
        observation["inventoryCounts"] = [1]

        with self.assertRaisesRegex(InferenceError, "outside checkpoint slot count"):
            self.inference.predict(observation)


if __name__ == "__main__":
    unittest.main()
