"""Tests for offline unified combat policy evaluation."""

import unittest

import torch

from evaluate_combat_policy import compute_metrics
from unified_combat_policy import UnifiedCombatPolicy


class CombatPolicyEvaluationTests(unittest.TestCase):
    def test_reports_action_and_sequence_metrics(self):
        input_size = 9 + 32 * 12 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=9,
            entity_vocabulary_size=2,
            terrain_block_vocabulary_size=2,
            equipment_vocabulary_size=2,
            inventory_slot_count=4,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
        )
        data = {
            "states": torch.zeros(2, input_size),
            "entity_type_indices": torch.zeros(2, 32, dtype=torch.long),
            "terrain_block_indices": torch.zeros(2, 289, 3, dtype=torch.long),
            "equipment_item_indices": torch.zeros(2, 4, dtype=torch.long),
            "equipment_counts": torch.zeros(2, 4),
            "action_types": torch.tensor([[2, 3], [2, 3]], dtype=torch.long),
            "move_grid_x": torch.zeros(2, 2, dtype=torch.long),
            "move_grid_z": torch.zeros(2, 2, dtype=torch.long),
            "target_indices": torch.full((2, 2), -1, dtype=torch.long),
            "wait_ticks": torch.tensor([[5, 0], [8, 0]], dtype=torch.long),
            "action_mask": torch.ones(2, 2, dtype=torch.bool),
            "rewards": torch.tensor([1.0, -2.0]),
        }

        metrics = compute_metrics(model, data, batch_size=2, device=torch.device("cpu"))

        self.assertEqual(metrics["sample_count"], 2)
        self.assertEqual(metrics["action_token_count"], 4)
        self.assertEqual(metrics["wait_count"], 2)
        self.assertEqual(metrics["movement_count"], 0)
        self.assertEqual(metrics["attack_count"], 0)
        self.assertIsNone(metrics["movement_cell_accuracy"])
        self.assertIsNone(metrics["attack_target_accuracy"])
        self.assertEqual(metrics["recorded_reward"]["mean"], -0.5)
        self.assertEqual(sum(map(sum, metrics["action_type_confusion_matrix"])), 4)
        self.assertGreaterEqual(metrics["full_sequence_exact_match_rate"], 0.0)
        self.assertLessEqual(metrics["full_sequence_exact_match_rate"], 1.0)

    def test_supports_memory_conditioned_batches(self):
        input_size = 9 + 32 * 12 + 17 * 17 * 9
        model = UnifiedCombatPolicy(
            input_size=input_size,
            maid_feature_count=9,
            entity_vocabulary_size=2,
            terrain_block_vocabulary_size=2,
            equipment_vocabulary_size=2,
            inventory_slot_count=1,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
            memory_size=4,
        )
        data = {
            "states": torch.zeros(1, input_size),
            "entity_type_indices": torch.zeros(1, 32, dtype=torch.long),
            "terrain_block_indices": torch.zeros(1, 289, 3, dtype=torch.long),
            "equipment_item_indices": torch.zeros(1, 1, dtype=torch.long),
            "equipment_counts": torch.zeros(1, 1),
            "action_types": torch.tensor([[3]], dtype=torch.long),
            "move_grid_x": torch.zeros(1, 1, dtype=torch.long),
            "move_grid_z": torch.zeros(1, 1, dtype=torch.long),
            "target_indices": torch.full((1, 1), -1, dtype=torch.long),
            "wait_ticks": torch.zeros(1, 1, dtype=torch.long),
            "action_mask": torch.ones(1, 1, dtype=torch.bool),
            "rewards": torch.tensor([0.0]),
            "episodic_memory": torch.ones(1, 4),
        }

        metrics = compute_metrics(model, data, batch_size=1, device=torch.device("cpu"))

        self.assertEqual(metrics["sample_count"], 1)


if __name__ == "__main__":
    unittest.main()
