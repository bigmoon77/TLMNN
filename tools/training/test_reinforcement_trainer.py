import unittest

import torch

from reinforcement_trainer import _sequence_log_probability
from unified_combat_policy import UnifiedCombatPolicy


class ReinforcementTrainerTests(unittest.TestCase):
    def test_sequence_log_probability_produces_finite_policy_gradients(self) -> None:
        model = UnifiedCombatPolicy(
            input_size=2994,
            maid_feature_count=9,
            entity_vocabulary_size=3,
            terrain_block_vocabulary_size=3,
            equipment_vocabulary_size=3,
            inventory_slot_count=36,
            model_width=24,
            attention_heads=4,
            encoder_layers=1,
            decoder_layers=1,
        )
        batch_size = 2
        sequence_length = 3
        batch = {
            "states": torch.zeros(batch_size, 2994),
            "entity_type_indices": torch.zeros(batch_size, 32, dtype=torch.long),
            "terrain_block_indices": torch.zeros(batch_size, 289, 3, dtype=torch.long),
            "equipment_item_indices": torch.zeros(batch_size, 36, dtype=torch.long),
            "equipment_counts": torch.zeros(batch_size, 36),
            "action_types": torch.tensor([
                [0, 1, 3],
                [2, 1, 3],
            ]),
            "move_grid_x": torch.tensor([
                [1, 0, 0],
                [0, 0, 0],
            ]),
            "move_grid_z": torch.tensor([
                [0, 0, 0],
                [0, 0, 0],
            ]),
            "target_indices": torch.tensor([
                [0, 0, -1],
                [-1, 0, -1],
            ]),
            "wait_ticks": torch.tensor([
                [0, 0, 0],
                [3, 0, 0],
            ]),
            "action_mask": torch.ones(batch_size, sequence_length, dtype=torch.bool),
        }
        log_probs, entropy = _sequence_log_probability(model, batch)
        loss = -log_probs.mean() - 0.01 * entropy.mean()
        loss.backward()

        self.assertEqual(tuple(log_probs.shape), (batch_size,))
        self.assertTrue(torch.isfinite(log_probs).all())
        self.assertTrue(torch.isfinite(entropy).all())
        self.assertTrue(any(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ))


if __name__ == "__main__":
    unittest.main()
