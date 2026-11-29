"""Protocol and checkpoint compatibility tests for the inference worker."""

import tempfile
import unittest
from pathlib import Path

import torch

from inference_worker import InferenceError, UnifiedPolicyInference
from unified_combat_policy import UnifiedCombatPolicy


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
        torch.save({
            "model_state_dict": model.state_dict(),
            "model_config": model_config,
            "schema_version": 2,
            "categorical_schema_version": 2,
            "schema_fingerprint": "test-schema",
            "entity_type_vocabulary": ["<padding>", "minecraft:zombie"],
            "terrain_block_vocabulary": ["<padding>", "minecraft:stone"],
            "equipment_vocabulary": ["<padding>", "minecraft:iron_sword"],
        }, self.checkpoint_path)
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

    def test_predict_returns_valid_sequence_protocol(self):
        response = self.inference.predict(self.make_observation())

        self.assertTrue(response["ok"])
        self.assertEqual(response["schemaVersion"], 2)
        self.assertEqual(response["schemaFingerprint"], "test-schema")
        self.assertGreaterEqual(response["inferenceTimeMs"], 0.0)
        self.assertEqual(response["actions"][-1]["actionType"], "END_SEQUENCE")
        self.assertLessEqual(len(response["actions"]), 32)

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
