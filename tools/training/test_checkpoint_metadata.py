"""Compatibility tests for unified-policy checkpoint version resolution."""

import unittest

from checkpoint_metadata import (
    CHECKPOINT_METADATA_VERSION,
    CURRENT_MODEL_FORMAT_VERSION,
    MODEL_ARCHITECTURE,
    CheckpointMetadataError,
    build_checkpoint_metadata,
    resolve_checkpoint_version,
)


class CheckpointMetadataTests(unittest.TestCase):
    def make_legacy_checkpoint(self, schema_version=6):
        return {
            "schema_version": schema_version,
            "categorical_schema_version": 2,
            "schema_fingerprint": f"schema-{schema_version}",
        }

    def test_legacy_v6_checkpoint_resolves_from_existing_fields(self):
        resolved = resolve_checkpoint_version(self.make_legacy_checkpoint())

        self.assertEqual(resolved.metadata_version, 0)
        self.assertEqual(resolved.model_format_version, 0)
        self.assertEqual(resolved.feature_schema_version, 6)
        self.assertEqual(resolved.metadata_source, "legacy_top_level_fields")

    def test_v7_metadata_is_created_and_resolved(self):
        metadata = build_checkpoint_metadata(7, 2, "schema-7")
        checkpoint = self.make_legacy_checkpoint(7)
        checkpoint["metadata"] = metadata

        resolved = resolve_checkpoint_version(checkpoint)

        self.assertEqual(metadata["metadata_version"], CHECKPOINT_METADATA_VERSION)
        self.assertEqual(metadata["model_format_version"], CURRENT_MODEL_FORMAT_VERSION)
        self.assertEqual(metadata["model_architecture"], MODEL_ARCHITECTURE)
        self.assertEqual(resolved.feature_schema_version, 7)
        self.assertEqual(resolved.model_format_version, CURRENT_MODEL_FORMAT_VERSION)
        self.assertEqual(resolved.metadata_source, "explicit_metadata")

    def test_command_conditioned_metadata_requires_and_resolves_schema_v1(self):
        checkpoint = self.make_legacy_checkpoint(7)
        checkpoint["model_config"] = {"command_conditioning_enabled": True}
        checkpoint["command_schema_version"] = 1
        checkpoint["metadata"] = build_checkpoint_metadata(7, 2, "schema-7", 1)

        resolved = resolve_checkpoint_version(checkpoint)

        self.assertEqual(checkpoint["metadata"]["command_schema_version"], 1)
        self.assertEqual(resolved.feature_schema_version, 7)

    def test_command_conditioned_checkpoint_rejects_missing_or_mismatched_version(self):
        checkpoint = self.make_legacy_checkpoint(7)
        checkpoint["model_config"] = {"command_conditioning_enabled": True}
        checkpoint["command_schema_version"] = 2
        with self.assertRaisesRegex(CheckpointMetadataError, "requires command_schema_version"):
            resolve_checkpoint_version(checkpoint)

    def test_v6_checkpoint_does_not_gain_new_metadata(self):
        self.assertIsNone(build_checkpoint_metadata(6, 2, "schema-6"))

    def test_v7_checkpoint_without_metadata_is_rejected(self):
        with self.assertRaisesRegex(CheckpointMetadataError, "requires explicit metadata"):
            resolve_checkpoint_version(self.make_legacy_checkpoint(7))

    def test_metadata_schema_mismatch_is_rejected(self):
        checkpoint = self.make_legacy_checkpoint(7)
        checkpoint["metadata"] = build_checkpoint_metadata(7, 2, "schema-7")
        checkpoint["metadata"]["feature_schema_version"] = 6

        with self.assertRaisesRegex(CheckpointMetadataError, "does not match"):
            resolve_checkpoint_version(checkpoint)

    def test_unknown_model_format_is_rejected(self):
        checkpoint = self.make_legacy_checkpoint(7)
        checkpoint["metadata"] = build_checkpoint_metadata(7, 2, "schema-7")
        checkpoint["metadata"]["model_format_version"] = 99

        with self.assertRaisesRegex(CheckpointMetadataError, "unsupported model format"):
            resolve_checkpoint_version(checkpoint)

    def test_unknown_metadata_version_is_rejected(self):
        checkpoint = self.make_legacy_checkpoint(7)
        checkpoint["metadata"] = build_checkpoint_metadata(7, 2, "schema-7")
        checkpoint["metadata"]["metadata_version"] = 99

        with self.assertRaisesRegex(CheckpointMetadataError, "unsupported checkpoint metadata"):
            resolve_checkpoint_version(checkpoint)

    def test_schema_fingerprint_mismatch_is_rejected(self):
        checkpoint = self.make_legacy_checkpoint(7)
        checkpoint["metadata"] = build_checkpoint_metadata(7, 2, "other-schema")

        with self.assertRaisesRegex(CheckpointMetadataError, "fingerprint"):
            resolve_checkpoint_version(checkpoint)


if __name__ == "__main__":
    unittest.main()
