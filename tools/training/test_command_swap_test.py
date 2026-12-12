import unittest

from command_swap_test import build_command_pairs
from command_schema import encode_command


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

    def test_target_slot_range_is_checked(self):
        with self.assertRaises(ValueError):
            build_command_pairs(32)


if __name__ == "__main__":
    unittest.main()
