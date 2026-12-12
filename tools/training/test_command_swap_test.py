import unittest
from types import SimpleNamespace

import numpy as np
import torch

from command_swap_test import (
    _find_target_slot, _flank_directional_metrics, _generate, _has_flank_teacher_pair, _has_ranged_weapon_and_ammo, build_command_pairs,
)
from command_schema import encode_command, flank_goal


class CommandSwapTests(unittest.TestCase):
    def test_three_swap_pairs_are_valid_and_distinct(self):
        pairs = build_command_pairs(3)
        self.assertEqual(
            set(pairs),
            {"attack_vs_retreat", "free_vs_ranged_preferred", "left_vs_right_flank"},
        )
        for first, second in pairs.values():
            first_ids, first_values = encode_command(first)
            second_ids, second_values = encode_command(second)
            self.assertNotEqual(first_ids, second_ids)
            self.assertEqual(len(first_values), 5)
            self.assertEqual(len(second_values), 5)

    def test_target_slot_matches_teacher_known_hostile_filter(self):
        states = np.zeros((1, 42), dtype=np.float32)
        dataset = SimpleNamespace(
            entity_type_indices=np.asarray([[1, 2]], dtype=np.int64),
            entity_type_vocabulary=["<unknown>", "minecraft:villager", "minecraft:zombie"],
            maid_feature_count=10,
            entity_feature_count=16,
            states=states,
        )
        self.assertEqual(_find_target_slot(dataset, 0), 1)

    def test_flank_goals_remain_distinct_when_target_is_outside_observation_grid(self):
        left = flank_goal(13.4, 14.75, "left")
        right = flank_goal(13.4, 14.75, "right")
        self.assertNotEqual(left, right)
        for goal in (left, right):
            self.assertTrue(all(-8 <= coordinate <= 8 for coordinate in goal))
        left_cross = 13.4 * left[1] - 14.75 * left[0]
        right_cross = 13.4 * right[1] - 14.75 * right[0]
        self.assertGreater(left_cross, 0.0)
        self.assertLess(right_cross, 0.0)

    def test_swap_generation_horizon_covers_complete_teacher_routes(self):
        class StubPolicy:
            def __init__(self):
                self.last_generation_diagnostics = [[{}]]
                self.generate_arguments = None

            def generate(self, *args, **kwargs):
                self.generate_arguments = kwargs
                return [[{"actionType": "END_SEQUENCE"}]]

        policy = StubPolicy()
        inputs = {
            "states": torch.zeros((1, 1), dtype=torch.float32),
            "entity_type_indices": torch.zeros((1, 1), dtype=torch.long),
            "terrain_block_indices": torch.zeros((1, 1, 1), dtype=torch.long),
            "equipment_item_indices": torch.zeros((1, 1), dtype=torch.long),
            "equipment_counts": torch.zeros((1, 1), dtype=torch.long),
            "recent_history": torch.zeros((1, 1, 1), dtype=torch.float32),
        }
        command = build_command_pairs(0)["left_vs_right_flank"][0]
        _generate(policy, inputs, command, 42)
        self.assertEqual(policy.generate_arguments["max_steps"], 31)
        self.assertFalse(policy.generate_arguments["stochastic"])

    def test_flank_directional_metric_rewards_progress_toward_each_own_goal(self):
        sequence_a = [{"actionType": "MOVE_TO_CELL", "gridX": 4, "gridZ": 3}]
        sequence_b = [{"actionType": "MOVE_TO_CELL", "gridX": 4, "gridZ": -3}]
        command_a = {"goal_dx": 4.0, "goal_dz": 3.0}
        command_b = {"goal_dx": 4.0, "goal_dz": -3.0}
        metrics = _flank_directional_metrics(
            sequence_a, sequence_b, command_a, command_b
        )
        self.assertGreater(metrics["directional_margin"], 0.25)
        self.assertTrue(metrics["directional_following_passed"])

    def test_flank_swap_requires_both_real_teacher_variants(self):
        dataset = SimpleNamespace(
            command_ids=[
                [0, 2, 3, 0, 2, 0, 0],
                [0, 2, 3, 0, 3, 0, 0],
                [0, 2, 3, 0, 2, 0, 0],
            ],
        )
        self.assertTrue(_has_flank_teacher_pair(dataset, [0, 1]))
        self.assertFalse(_has_flank_teacher_pair(dataset, [0, 2]))

    def test_ranged_swap_requires_observed_weapon_and_ammunition(self):
        dataset = SimpleNamespace(
            feature_names=[
                "maid.holding_ranged_weapon",
                "maid.ranged_ammo_count",
            ],
            states=[[1.0, 4.0], [1.0, 0.0], [0.0, 8.0]],
        )
        self.assertTrue(_has_ranged_weapon_and_ammo(dataset, 0))
        self.assertFalse(_has_ranged_weapon_and_ammo(dataset, 1))
        self.assertFalse(_has_ranged_weapon_and_ammo(dataset, 2))

    def test_ranged_swap_rejects_missing_equipment_evidence(self):
        dataset = SimpleNamespace(
            feature_names=["maid.holding_ranged_weapon"],
            states=[[1.0]],
        )
        with self.assertRaisesRegex(ValueError, "lacks ranged-equipment evidence"):
            _has_ranged_weapon_and_ammo(dataset, 0)

    def test_target_slot_range_is_checked(self):
        with self.assertRaises(ValueError):
            build_command_pairs(32)


if __name__ == "__main__":
    unittest.main()
