"""Tests for v7-to-v8 cover-exposure checkpoint migration."""

import unittest

import torch

from checkpoint_metadata import build_checkpoint_metadata
from checkpoint_schema_upgrade_v8 import (
    CheckpointSchemaUpgradeError,
    upgrade_checkpoint_to_schema_v8,
)
from unified_combat_policy import END_SEQUENCE, UnifiedCombatPolicy


class CheckpointSchemaUpgradeV8Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.legacy_config = {
            "input_size": 17 + 32 * 16 + 17 * 17 * 9,
            "maid_feature_count": 17,
            "entity_feature_count": 16,
            "entity_vocabulary_size": 8,
            "terrain_block_vocabulary_size": 5,
            "equipment_vocabulary_size": 16,
            "inventory_slot_count": 4,
            "model_width": 24,
            "attention_heads": 4,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "recent_history_feature_size": 16,
        }
        model = UnifiedCombatPolicy(**self.legacy_config)
        self.legacy_state = model.state_dict()
        self.checkpoint = {
            "model_config": dict(self.legacy_config),
            "model_state_dict": self.legacy_state,
            "schema_version": 7,
            "categorical_schema_version": 2,
            "schema_fingerprint": "legacy-v7-test",
            "metadata": build_checkpoint_metadata(7, 2, "legacy-v7-test"),
            "entity_type_vocabulary": ["<padding>", "enemy"],
            "terrain_block_vocabulary": ["<padding>", "stone"],
            "equipment_vocabulary": ["<padding>", "bow"],
        }
        self.schema = {
            "schemaVersion": 8,
            "categoricalSchemaVersion": 2,
            "fingerprint": "v8-cover-test",
            "inputSize": 17 + 32 * 16 + 17 * 17 * 10,
            "featureNames": [
                f"feature_{index}"
                for index in range(17 + 32 * 16 + 17 * 17 * 10)
            ],
        }

    def test_preserves_legacy_projection_and_zero_initializes_cover_feature(self):
        upgraded = upgrade_checkpoint_to_schema_v8(self.checkpoint, self.schema)
        weight = upgraded["model_state_dict"]["terrain_projection.weight"]

        self.assertEqual(upgraded["schema_version"], 8)
        self.assertEqual(upgraded["schema_fingerprint"], self.schema["fingerprint"])
        self.assertEqual(upgraded["model_config"]["input_size"], self.schema["inputSize"])
        self.assertEqual(upgraded["model_config"]["terrain_feature_count"], 10)
        torch.testing.assert_close(
            weight[:, :9],
            self.legacy_state["terrain_projection.weight"],
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            weight[:, 9:],
            torch.zeros_like(weight[:, 9:]),
            rtol=0.0,
            atol=0.0,
        )
        self.assertTrue(
            upgraded["schema_migration"]["requires_reinforce_finetuning"]
        )

    def test_migrated_policy_matches_v7_when_cover_feature_is_zero(self):
        upgraded = upgrade_checkpoint_to_schema_v8(self.checkpoint, self.schema)
        legacy_model = UnifiedCombatPolicy(**self.legacy_config)
        legacy_model.load_state_dict(self.legacy_state, strict=True)
        migrated_model = UnifiedCombatPolicy(**upgraded["model_config"])
        migrated_model.load_state_dict(upgraded["model_state_dict"], strict=True)
        legacy_model.eval()
        migrated_model.eval()

        batch = 1
        maid_features = torch.randn(batch, 17)
        entities = torch.randn(batch, 32, 16)
        entities[:, :, 0] = 1.0
        legacy_terrain = torch.randn(batch, 17 * 17, 9)
        current_terrain = torch.zeros(batch, 17 * 17, 10)
        current_terrain[:, :, :9] = legacy_terrain
        legacy_states = torch.cat(
            (maid_features, entities.reshape(batch, -1), legacy_terrain.reshape(batch, -1)),
            dim=1,
        )
        migrated_states = torch.cat(
            (maid_features, entities.reshape(batch, -1), current_terrain.reshape(batch, -1)),
            dim=1,
        )

        entity_types = torch.ones(batch, 32, dtype=torch.long)
        terrain_blocks = torch.ones(batch, 17 * 17, 3, dtype=torch.long)
        equipment_items = torch.zeros(batch, 4, dtype=torch.long)
        equipment_counts = torch.zeros(batch, 4)
        action_types = torch.tensor([[END_SEQUENCE]])
        move_values = torch.zeros(batch, 1, dtype=torch.long)
        target_indices = torch.full((batch, 1), -1, dtype=torch.long)
        recent_history = torch.zeros(batch, 30, 16)

        with torch.no_grad():
            legacy_output = legacy_model(
                legacy_states, entity_types, terrain_blocks, equipment_items,
                equipment_counts, action_types, move_values, move_values,
                target_indices, move_values, recent_history=recent_history,
            )
            migrated_output = migrated_model(
                migrated_states, entity_types, terrain_blocks, equipment_items,
                equipment_counts, action_types, move_values, move_values,
                target_indices, move_values, recent_history=recent_history,
            )

        for key in legacy_output:
            torch.testing.assert_close(
                migrated_output[key], legacy_output[key], rtol=0.0, atol=0.0
            )

        generated = migrated_model.generate(
            migrated_states,
            entity_types,
            terrain_blocks,
            equipment_items,
            equipment_counts,
            max_steps=2,
            stochastic=False,
            recent_history=recent_history,
        )
        self.assertIsInstance(generated, list)
        self.assertGreaterEqual(len(generated), 1)

    def test_rejects_wrong_source_or_target_schema(self):
        checkpoint = dict(self.checkpoint)
        checkpoint["schema_version"] = 6
        with self.assertRaises(CheckpointSchemaUpgradeError):
            upgrade_checkpoint_to_schema_v8(checkpoint, self.schema)

        schema = dict(self.schema)
        schema["schemaVersion"] = 9
        with self.assertRaises(CheckpointSchemaUpgradeError):
            upgrade_checkpoint_to_schema_v8(self.checkpoint, schema)

    def test_rejects_categorical_schema_change(self):
        schema = dict(self.schema)
        schema["categoricalSchemaVersion"] = 3
        with self.assertRaises(CheckpointSchemaUpgradeError):
            upgrade_checkpoint_to_schema_v8(self.checkpoint, schema)


if __name__ == "__main__":
    unittest.main()
