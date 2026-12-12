import argparse
import unittest
from pathlib import Path
from unittest import mock

import evaluate_combat_policy
import reinforcement_trainer
from checkpoint_metadata import build_checkpoint_metadata


class CommandCheckpointGuardTests(unittest.TestCase):
    def make_checkpoint(self):
        return {
            "model_config": {"command_conditioning_enabled": True},
            "model_state_dict": {},
            "schema_version": 8,
            "categorical_schema_version": 2,
            "schema_fingerprint": "guard-test-schema",
            "command_schema_version": 1,
            "metadata": build_checkpoint_metadata(8, 2, "guard-test-schema", 1),
        }

    def test_reinforcement_trainer_rejects_command_checkpoint_at_entry(self):
        with mock.patch.object(reinforcement_trainer.torch, "load", return_value=self.make_checkpoint()):
            args = argparse.Namespace(checkpoint=Path("unused.pt"))
            with self.assertRaisesRegex(ValueError, "does not support Command-conditioned"):
                reinforcement_trainer.train(args)

    def test_generic_evaluator_rejects_command_checkpoint_at_load_entry(self):
        with mock.patch.object(evaluate_combat_policy.torch, "load", return_value=self.make_checkpoint()):
            with self.assertRaisesRegex(ValueError, "does not support Command-conditioned"):
                evaluate_combat_policy._safe_load_checkpoint(Path("unused.pt"))


if __name__ == "__main__":
    unittest.main()
