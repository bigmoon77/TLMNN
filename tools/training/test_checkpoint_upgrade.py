"""Tests for backward-compatible recent-history checkpoint expansion."""

import unittest

import torch

from checkpoint_upgrade import upgrade_checkpoint_for_recent_history
from unified_combat_policy import END_SEQUENCE, UnifiedCombatPolicy


class CheckpointUpgradeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.legacy_config = {
            "input_size": 9 + 32 * 12 + 17 * 17 * 9,
            "maid_feature_count": 9,
            "entity_vocabulary_size": 3,
            "terrain_block_vocabulary_size": 3,
            "equipment_vocabulary_size": 3,
            "inventory_slot_count": 4,
            "model_width": 24,
            "attention_heads": 4,
            "encoder_layers": 1,
            "decoder_layers": 1,
        }
        legacy_model = UnifiedCombatPolicy(**self.legacy_config)
        self.legacy_state = legacy_model.state_dict()
        self.checkpoint = {
            "model_config": dict(self.legacy_config),
            "model_state_dict": self.legacy_state,
            "schema_version": 6,
            "categorical_schema_version": 2,
            "schema_fingerprint": "legacy-test",
        }

    def test_legacy_checkpoint_adds_history_path_and_zero_gate(self):
        upgraded, changed = upgrade_checkpoint_for_recent_history(self.checkpoint)

        self.assertTrue(changed)
        self.assertEqual(upgraded["model_config"]["recent_history_feature_size"], 16)
        self.assertEqual(float(upgraded["model_state_dict"]["recent_history_gate"]), 0.0)
        self.assertEqual(
            upgraded["recent_sequence_working_memory"]["history_size"],
            30,
        )
        self.assertIn("recent_history_gate", upgraded["model_state_dict"])

    def test_ten_entry_checkpoint_expands_and_preserves_recent_positions(self):
        config = dict(self.legacy_config)
        config["recent_history_feature_size"] = 16
        model = UnifiedCombatPolicy(**config)
        state_dict = model.state_dict()
        old_positions = state_dict["recent_history_position_embedding.weight"][:10].clone()
        state_dict["recent_history_position_embedding.weight"] = old_positions
        checkpoint = {
            "model_config": config,
            "model_state_dict": state_dict,
            "schema_version": 6,
            "categorical_schema_version": 2,
            "schema_fingerprint": "ten-entry-test",
        }

        upgraded, changed = upgrade_checkpoint_for_recent_history(checkpoint)

        self.assertTrue(changed)
        expanded = upgraded["model_state_dict"]["recent_history_position_embedding.weight"]
        self.assertEqual(tuple(expanded.shape), (30, config["model_width"]))
        torch.testing.assert_close(expanded[-10:], old_positions, rtol=0.0, atol=0.0)
        self.assertEqual(
            upgraded["recent_sequence_working_memory"]["expanded_from_history_size"],
            10,
        )

    def test_zero_gate_preserves_legacy_policy_output_with_history_present(self):
        upgraded, _ = upgrade_checkpoint_for_recent_history(self.checkpoint)
        legacy_model = UnifiedCombatPolicy(**self.legacy_config)
        legacy_model.load_state_dict(self.legacy_state)
        upgraded_model = UnifiedCombatPolicy(**upgraded["model_config"])
        upgraded_model.load_state_dict(upgraded["model_state_dict"])
        legacy_model.eval()
        upgraded_model.eval()

        input_size = self.legacy_config["input_size"]
        states = torch.zeros(1, input_size)
        entity_types = torch.zeros(1, 32, dtype=torch.long)
        terrain_blocks = torch.zeros(1, 289, 3, dtype=torch.long)
        equipment_items = torch.zeros(1, 4, dtype=torch.long)
        equipment_counts = torch.zeros(1, 4)
        action_types = torch.tensor([[END_SEQUENCE]])
        move_values = torch.zeros(1, 1, dtype=torch.long)
        target_indices = torch.full((1, 1), -1, dtype=torch.long)
        recent_history = torch.zeros(1, 30, 16)
        recent_history[0, -1, 0] = 0.75
        recent_history[0, -1, 8] = 0.25

        with torch.no_grad():
            legacy_output = legacy_model(
                states,
                entity_types,
                terrain_blocks,
                equipment_items,
                equipment_counts,
                action_types,
                move_values,
                move_values,
                target_indices,
                move_values,
            )
            upgraded_output = upgraded_model(
                states,
                entity_types,
                terrain_blocks,
                equipment_items,
                equipment_counts,
                action_types,
                move_values,
                move_values,
                target_indices,
                move_values,
                recent_history=recent_history,
            )

        for output_name in legacy_output:
            torch.testing.assert_close(
                upgraded_output[output_name],
                legacy_output[output_name],
                rtol=0.0,
                atol=0.0,
            )

    def test_history_gate_learns_from_nonempty_history(self):
        upgraded, _ = upgrade_checkpoint_for_recent_history(self.checkpoint)
        model = UnifiedCombatPolicy(**upgraded["model_config"])
        model.load_state_dict(upgraded["model_state_dict"])

        states = torch.zeros(1, self.legacy_config["input_size"])
        entity_types = torch.zeros(1, 32, dtype=torch.long)
        terrain_blocks = torch.zeros(1, 289, 3, dtype=torch.long)
        equipment_items = torch.zeros(1, 4, dtype=torch.long)
        equipment_counts = torch.zeros(1, 4)
        action_types = torch.tensor([[END_SEQUENCE]])
        move_values = torch.zeros(1, 1, dtype=torch.long)
        target_indices = torch.full((1, 1), -1, dtype=torch.long)
        recent_history = torch.randn(1, 30, 16)
        recent_history[:, :, 8] = 0.25

        output = model(
            states,
            entity_types,
            terrain_blocks,
            equipment_items,
            equipment_counts,
            action_types,
            move_values,
            move_values,
            target_indices,
            move_values,
            recent_history=recent_history,
        )
        output["action_types"][..., 0].sum().backward()

        self.assertIsNotNone(model.recent_history_gate.grad)
        self.assertGreater(abs(float(model.recent_history_gate.grad)), 0.0)
        self.assertIsNotNone(model.recent_history_projection.weight.grad)


if __name__ == "__main__":
    unittest.main()
