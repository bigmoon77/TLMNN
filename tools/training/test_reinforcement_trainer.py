import tempfile
import unittest
from pathlib import Path

import torch

import numpy as np

from reinforcement_trainer import (
    _compute_advantages,
    _filter_hostile_noop_samples,
    _move_batch_to_device,
    _move_training_tensors_to_device,
    _remap_vocabulary_indices,
    _save_unchanged_candidate,
    _sequence_log_probability,
)
from unified_combat_policy import UnifiedCombatPolicy


class ReinforcementTrainerTests(unittest.TestCase):
    def test_hostile_noop_samples_are_removed_from_reinforce_replay(self) -> None:
        states = np.zeros((4, 9 + 32 * 16 + 17 * 17 * 9), dtype=np.float32)
        entity_start = 9
        for row in (0, 2):
            states[row, entity_start] = 1.0
            states[row, entity_start + 7] = 1.0
            states[row, entity_start + 9] = 0.0
        arrays = {
            "states": states,
            "action_types": np.asarray([[3, 0], [3, 0], [2, 3], [0, 3]], dtype=np.int64),
            "action_mask": np.asarray([
                [True, False], [True, False], [True, True], [True, True]
            ]),
            "rewards": np.asarray([0.0, 0.0, -0.01, 0.0], dtype=np.float32),
        }

        filtered, filtered_count = _filter_hostile_noop_samples(
            arrays,
            {"maid_feature_count": 9, "entity_feature_count": 16},
        )

        self.assertEqual(filtered_count, 2)
        self.assertEqual(filtered["states"].shape[0], 2)
        self.assertEqual(filtered["action_types"][:, 0].tolist(), [3, 0])

    def test_constant_rewards_skip_reinforce_without_advantages(self) -> None:
        advantages, reward_std = _compute_advantages(
            torch.full((8,), -0.01),
            advantage_clip=2.0,
        )

        self.assertIsNone(advantages)
        self.assertLess(float(reward_std), 1.0e-6)

    def test_constant_rewards_preserve_checkpoint_as_valid_candidate(self) -> None:
        checkpoint = {
            "schema_version": 8,
            "model_state_dict": {"weight": torch.tensor([1.0, 2.0])},
        }
        rewards = torch.full((4,), -0.01)
        reward_std = rewards.std(unbiased=False)
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "candidate.pt"
            _save_unchanged_candidate(checkpoint, output, rewards, reward_std)
            saved = torch.load(output, map_location="cpu", weights_only=False)

        torch.testing.assert_close(
            saved["model_state_dict"]["weight"],
            checkpoint["model_state_dict"]["weight"],
            rtol=0.0,
            atol=0.0,
        )
        self.assertNotIn("reinforcement_learning", saved)

    def test_varied_rewards_produce_finite_clipped_advantages(self) -> None:
        advantages, reward_std = _compute_advantages(
            torch.tensor([-1.0, 0.0, 1.0, 2.0]),
            advantage_clip=1.0,
        )

        self.assertIsNotNone(advantages)
        self.assertGreater(float(reward_std), 0.0)
        self.assertTrue(torch.isfinite(advantages).all())
        self.assertLessEqual(float(advantages.abs().max()), 1.0)

    def test_training_tensors_and_advantages_move_to_same_device(self) -> None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        data = {"states": torch.zeros(4, 3), "action_mask": torch.ones(4, 2, dtype=torch.bool)}
        advantages = torch.tensor([-1.0, 0.0, 0.5, 1.0])

        moved_data, moved_advantages = _move_training_tensors_to_device(
            data,
            advantages,
            device,
        )

        self.assertEqual(moved_advantages.device, device)
        self.assertTrue(all(value.device == device for value in moved_data.values()))
        indices = torch.randperm(4, device=device)
        self.assertEqual(moved_advantages[indices].device, device)


    def test_reinforce_moves_only_selected_minibatch_to_device(self) -> None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        data = {
            "states": torch.arange(30, dtype=torch.float32).reshape(10, 3),
            "action_mask": torch.ones(10, 2, dtype=torch.bool),
            "rewards": torch.arange(10, dtype=torch.float32),
        }
        advantages = torch.arange(10, dtype=torch.float32)
        indices = torch.tensor([2, 7, 9], dtype=torch.int64)

        batch, batch_advantages = _move_batch_to_device(
            data,
            advantages,
            indices,
            device,
        )

        self.assertEqual(batch["states"].shape, (3, 3))
        self.assertEqual(batch["action_mask"].shape, (3, 2))
        self.assertEqual(batch_advantages.shape, (3,))
        self.assertEqual(batch["states"].device, device)
        self.assertEqual(batch_advantages.device, device)
        torch.testing.assert_close(
            batch["states"].cpu(),
            torch.tensor([[6.0, 7.0, 8.0], [21.0, 22.0, 23.0], [27.0, 28.0, 29.0]]),
        )
        torch.testing.assert_close(
            batch_advantages.cpu(),
            torch.tensor([2.0, 7.0, 9.0]),
        )

    def test_vocabulary_indices_are_remapped_to_checkpoint_and_unknowns_use_padding(self) -> None:
        indices = np.asarray([0, 1, 2, 3], dtype=np.int64)
        source = ["<padding>", "minecraft:zombie", "minecraft:slime", "minecraft:creeper"]
        target = ["<padding>", "minecraft:slime", "minecraft:zombie"]

        remapped = _remap_vocabulary_indices(
            indices,
            source,
            target,
            "entity_type_vocabulary",
        )

        np.testing.assert_array_equal(remapped, np.asarray([0, 2, 1, 0]))

    def test_vocabulary_indices_reject_out_of_range_source_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside its vocabulary"):
            _remap_vocabulary_indices(
                np.asarray([2], dtype=np.int64),
                ["<padding>", "minecraft:zombie"],
                ["<padding>", "minecraft:zombie"],
                "entity_type_vocabulary",
            )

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
