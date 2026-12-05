"""Schema migration helpers for preserving a v6 combat policy in v7."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch

from checkpoint_metadata import build_checkpoint_metadata, resolve_checkpoint_version
from checkpoint_upgrade import upgrade_checkpoint_for_recent_history
from unified_combat_policy import (
    GRID_WIDTH,
    MAX_ENTITY_TARGETS,
    RECENT_SEQUENCE_HISTORY_FEATURE_SIZE,
    UnifiedCombatPolicy,
)

LEGACY_ENTITY_FEATURE_COUNT = 12
CURRENT_ENTITY_FEATURE_COUNT = 16
CURRENT_FEATURE_SCHEMA_VERSION = 7


class CheckpointSchemaUpgradeError(ValueError):
    """Raised when a checkpoint cannot be migrated without losing compatibility."""


def upgrade_checkpoint_to_schema_v7(
    checkpoint: dict[str, Any],
    schema_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Expand v6 entity projection inputs while preserving all learned v6 weights.

    The v7 entity block appends four coordination features after the original
    twelve values. Their projection weights are zero-initialized, so the
    migrated policy initially produces the same output as v6 for equivalent
    observations. REINFORCE can subsequently learn to use the new features.
    """
    if not isinstance(checkpoint, dict):
        raise CheckpointSchemaUpgradeError("checkpoint must be a dictionary")
    if not isinstance(schema_metadata, dict):
        raise CheckpointSchemaUpgradeError("schema metadata must be a dictionary")

    source_version = resolve_checkpoint_version(checkpoint)
    if source_version.feature_schema_version != 6:
        raise CheckpointSchemaUpgradeError(
            f"expected source schema v6, got v{source_version.feature_schema_version}"
        )

    try:
        target_version = int(schema_metadata["schemaVersion"])
        categorical_version = int(schema_metadata["categoricalSchemaVersion"])
        input_size = int(schema_metadata["inputSize"])
        fingerprint = schema_metadata["fingerprint"]
        feature_names = schema_metadata["featureNames"]
    except (KeyError, TypeError, ValueError) as exception:
        raise CheckpointSchemaUpgradeError(
            "schema metadata is missing required v7 fields"
        ) from exception

    if target_version != CURRENT_FEATURE_SCHEMA_VERSION:
        raise CheckpointSchemaUpgradeError(
            f"expected target schema v7, got v{target_version}"
        )
    if categorical_version != source_version.categorical_schema_version:
        raise CheckpointSchemaUpgradeError(
            "categorical schema changed; this migration only supports numeric schema changes"
        )
    if not isinstance(fingerprint, str) or not fingerprint:
        raise CheckpointSchemaUpgradeError("schema fingerprint must be a non-empty string")
    if not isinstance(feature_names, list) or len(feature_names) != input_size:
        raise CheckpointSchemaUpgradeError(
            "schema featureNames length does not match inputSize"
        )

    migrated = deepcopy(checkpoint)
    migrated, _ = upgrade_checkpoint_for_recent_history(migrated)
    model_config = dict(migrated["model_config"])

    maid_feature_count = int(model_config["maid_feature_count"])
    old_input_size = int(model_config["input_size"])
    terrain_feature_count = GRID_WIDTH * GRID_WIDTH * 9
    old_entity_value_count = old_input_size - maid_feature_count - terrain_feature_count
    if old_entity_value_count != MAX_ENTITY_TARGETS * LEGACY_ENTITY_FEATURE_COUNT:
        raise CheckpointSchemaUpgradeError(
            "source checkpoint does not use the supported 12-value v6 entity layout"
        )

    expected_input_size = (
        maid_feature_count
        + MAX_ENTITY_TARGETS * CURRENT_ENTITY_FEATURE_COUNT
        + terrain_feature_count
    )
    if input_size != expected_input_size:
        raise CheckpointSchemaUpgradeError(
            f"v7 inputSize {input_size} does not match expected {expected_input_size}"
        )

    state_dict = dict(migrated["model_state_dict"])
    old_projection = state_dict.get("entity_projection.weight")
    if not isinstance(old_projection, torch.Tensor):
        raise CheckpointSchemaUpgradeError("checkpoint is missing entity_projection.weight")
    if old_projection.ndim != 2 or old_projection.shape[1] != LEGACY_ENTITY_FEATURE_COUNT:
        raise CheckpointSchemaUpgradeError(
            "entity projection does not have the expected 12 input features"
        )

    expanded_projection = old_projection.new_zeros(
        (old_projection.shape[0], CURRENT_ENTITY_FEATURE_COUNT)
    )
    expanded_projection[:, :LEGACY_ENTITY_FEATURE_COUNT].copy_(old_projection)
    state_dict["entity_projection.weight"] = expanded_projection

    model_config["input_size"] = input_size
    model_config["entity_feature_count"] = CURRENT_ENTITY_FEATURE_COUNT
    migrated["model_config"] = model_config
    migrated["model_state_dict"] = state_dict

    model = UnifiedCombatPolicy(**model_config)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exception:
        raise CheckpointSchemaUpgradeError(
            f"migrated model failed strict state-dict validation: {exception}"
        ) from exception

    metadata = build_checkpoint_metadata(
        target_version,
        categorical_version,
        fingerprint,
    )
    if metadata is None:
        raise CheckpointSchemaUpgradeError("v7 checkpoint metadata was not generated")

    migrated["schema_version"] = target_version
    migrated["categorical_schema_version"] = categorical_version
    migrated["schema_fingerprint"] = fingerprint
    migrated["metadata"] = metadata
    migrated["schema_migration"] = {
        "source_feature_schema_version": source_version.feature_schema_version,
        "target_feature_schema_version": target_version,
        "source_entity_feature_count": LEGACY_ENTITY_FEATURE_COUNT,
        "target_entity_feature_count": CURRENT_ENTITY_FEATURE_COUNT,
        "preserved_legacy_projection_columns": LEGACY_ENTITY_FEATURE_COUNT,
        "zero_initialized_coordination_columns": (
            CURRENT_ENTITY_FEATURE_COUNT - LEGACY_ENTITY_FEATURE_COUNT
        ),
        "requires_reinforce_finetuning": True,
    }
    return migrated
