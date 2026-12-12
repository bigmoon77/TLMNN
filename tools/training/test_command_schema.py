import unittest

from command_schema import (
    CommandSchemaError,
    encode_command,
    neutral_command,
    is_neutral_command,
    validate_command,
)


class CommandSchemaTests(unittest.TestCase):
    def test_neutral_command_has_stable_zero_encoding(self):
        categorical, numeric = encode_command(neutral_command())
        self.assertEqual(categorical, [0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(numeric, [0.0, 0.0, 0.0, 0.0, 1.0 / 72000.0])

    def test_attack_command_encodes_target_and_role(self):
        command = neutral_command()
        command.update({
            "role": "flanker",
            "objective": "attack_target",
            "target_kind": "hostile",
            "target_slot": 4,
            "approach": "right_flank",
            "engagement": "ranged_preferred",
            "priority": 0.9,
        })
        categorical, numeric = encode_command(command)
        self.assertEqual(categorical, [2, 1, 1, 5, 3, 2, 0])
        self.assertAlmostEqual(numeric[3], 0.9)

    def test_unknown_fields_are_rejected_and_neutral_is_canonical(self):
        command = neutral_command()
        self.assertTrue(is_neutral_command(command))
        command["legacy_extra"] = 1
        with self.assertRaisesRegex(CommandSchemaError, "unknown command fields"):
            validate_command(command)
        command = neutral_command()
        command["duration_ticks"] = 2
        self.assertFalse(is_neutral_command(command))

    def test_rejects_unknown_enum_and_invalid_target_pair(self):
        command = neutral_command()
        command["role"] = "commander"
        with self.assertRaises(CommandSchemaError):
            validate_command(command)
        command = neutral_command()
        command["target_kind"] = "hostile"
        with self.assertRaises(CommandSchemaError):
            validate_command(command)

    def test_rejects_non_finite_and_out_of_range_values(self):
        command = neutral_command()
        command["goal_dx"] = float("nan")
        with self.assertRaises(CommandSchemaError):
            validate_command(command)
        command = neutral_command()
        command["priority"] = 1.1
        with self.assertRaises(CommandSchemaError):
            validate_command(command)

    def test_rejects_attack_without_hostile_target(self):
        command = neutral_command()
        command["objective"] = "attack_target"
        with self.assertRaises(CommandSchemaError):
            validate_command(command)


if __name__ == "__main__":
    unittest.main()
