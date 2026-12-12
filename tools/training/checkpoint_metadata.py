"""Version metadata and compatibility resolution for unified-policy checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


MODEL_ARCHITECTURE = "unified_combat_policy"
CHECKPOINT_METADATA_VERSION = 1
CURRENT_MODEL_FORMAT_VERSION = 1
FIRST_METADATA_SCHEMA_VERSION = 7
LAST_LEGACY_SCHEMA_VERSION = FIRST_METADATA_SCHEMA_VERSION - 1


class CheckpointMetadataError(ValueError):
    """Raised when a checkpoint version cannot be resolved safely."""


@dataclass(frozen=True)
class CheckpointVersion:
    """Resolved checkpoint format and observation-schema identity."""

    metadata_version: int
    model_format_version: int
    feature_schema_version: int
    categorical_schema_version: int
    schema_fingerprint: str
    model_architecture: str
    metadata_source: str


def build_checkpoint_metadata(
    schema_version: int,
    categorical_schema_version: int,
    schema_fingerprint: str,
    command_schema_version: int | None = None,
) -> dict[str, Any] | None:
    """Build explicit metadata for schema v7+; preserve the legacy v1-v6 layout."""
    if schema_version < FIRST_METADATA_SCHEMA_VERSION:
        return None
    if categorical_schema_version < 1:
        raise CheckpointMetadataError("categorical schema version must be positive")
    if not schema_fingerprint:
        raise CheckpointMetadataError("schema fingerprint must not be empty")

    metadata = {
        "metadata_version": CHECKPOINT_METADATA_VERSION,
        "model_format_version": CURRENT_MODEL_FORMAT_VERSION,
        "model_architecture": MODEL_ARCHITECTURE,
        "feature_schema_version": schema_version,
        "categorical_schema_version": categorical_schema_version,
        "schema_fingerprint": schema_fingerprint,
    }
    if command_schema_version is not None:
        if command_schema_version != 1:
            raise CheckpointMetadataError("unsupported command schema version")
        metadata["command_schema_version"] = command_schema_version
    return metadata


def resolve_checkpoint_version(checkpoint: dict[str, Any]) -> CheckpointVersion:
    """Resolve current metadata or safely identify a legacy v1-v6 checkpoint.

    Top-level schema fields remain authoritative for the existing Java/Python
    observation protocol. When explicit metadata exists, duplicated identity
    fields must agree exactly to prevent ambiguous or partially upgraded files.
    """
    if not isinstance(checkpoint, dict):
        raise CheckpointMetadataError("checkpoint must contain a dictionary")

    required_fields = (
        "schema_version",
        "categorical_schema_version",
        "schema_fingerprint",
    )
    missing_fields = [field for field in required_fields if field not in checkpoint]
    if missing_fields:
        raise CheckpointMetadataError(
            "checkpoint is missing version fields: " + ", ".join(missing_fields)
        )

    try:
        schema_version = int(checkpoint["schema_version"])
        categorical_schema_version = int(checkpoint["categorical_schema_version"])
    except (TypeError, ValueError) as exception:
        raise CheckpointMetadataError("checkpoint schema versions must be integers") from exception

    schema_fingerprint = checkpoint["schema_fingerprint"]
    if not isinstance(schema_fingerprint, str) or not schema_fingerprint:
        raise CheckpointMetadataError("checkpoint schema fingerprint must be a non-empty string")
    if schema_version < 1 or categorical_schema_version < 1:
        raise CheckpointMetadataError("checkpoint schema versions must be positive")

    command_schema_version = checkpoint.get("command_schema_version")
    model_config = checkpoint.get("model_config", {})
    if not isinstance(model_config, dict):
        raise CheckpointMetadataError("checkpoint model_config must be a dictionary")
    command_enabled = bool(model_config.get("command_conditioning_enabled", False))
    if command_schema_version is not None and (
        isinstance(command_schema_version, bool)
        or not isinstance(command_schema_version, int)
    ):
        raise CheckpointMetadataError("command_schema_version must be an integer")
    if command_enabled and command_schema_version != 1:
        raise CheckpointMetadataError("command-conditioned checkpoint requires command_schema_version 1")
    if not command_enabled and command_schema_version is not None:
        raise CheckpointMetadataError("command_schema_version is present on a checkpoint without command conditioning")

    metadata = checkpoint.get("metadata")
    if metadata is None:
        if schema_version >= FIRST_METADATA_SCHEMA_VERSION:
            raise CheckpointMetadataError(
                f"schema v{schema_version} checkpoint requires explicit metadata"
            )
        if schema_version > LAST_LEGACY_SCHEMA_VERSION:
            raise CheckpointMetadataError(
                f"unsupported legacy feature schema version: {schema_version}"
            )
        return CheckpointVersion(
            metadata_version=0,
            model_format_version=0,
            feature_schema_version=schema_version,
            categorical_schema_version=categorical_schema_version,
            schema_fingerprint=schema_fingerprint,
            model_architecture=MODEL_ARCHITECTURE,
            metadata_source="legacy_top_level_fields",
        )

    if not isinstance(metadata, dict):
        raise CheckpointMetadataError("checkpoint metadata must be a dictionary")

    if command_enabled and metadata.get("command_schema_version") != command_schema_version:
        raise CheckpointMetadataError("metadata command schema version does not match checkpoint field")
    metadata_fields = (
        "metadata_version",
        "model_format_version",
        "model_architecture",
        "feature_schema_version",
        "categorical_schema_version",
        "schema_fingerprint",
    )
    missing_metadata_fields = [
        field for field in metadata_fields if field not in metadata
    ]
    if missing_metadata_fields:
        raise CheckpointMetadataError(
            "checkpoint metadata is missing fields: "
            + ", ".join(missing_metadata_fields)
        )

    try:
        metadata_version = int(metadata["metadata_version"])
        model_format_version = int(metadata["model_format_version"])
        metadata_schema_version = int(metadata["feature_schema_version"])
        metadata_categorical_version = int(metadata["categorical_schema_version"])
    except (TypeError, ValueError) as exception:
        raise CheckpointMetadataError("checkpoint metadata version fields must be integers") from exception

    if metadata_version != CHECKPOINT_METADATA_VERSION:
        raise CheckpointMetadataError(
            f"unsupported checkpoint metadata version: {metadata_version}"
        )
    if model_format_version != CURRENT_MODEL_FORMAT_VERSION:
        raise CheckpointMetadataError(
            f"unsupported model format version: {model_format_version}"
        )
    if metadata["model_architecture"] != MODEL_ARCHITECTURE:
        raise CheckpointMetadataError(
            f"unsupported model architecture: {metadata['model_architecture']!r}"
        )
    if metadata_schema_version != schema_version:
        raise CheckpointMetadataError(
            "metadata feature schema version does not match top-level schema_version"
        )
    if metadata_categorical_version != categorical_schema_version:
        raise CheckpointMetadataError(
            "metadata categorical schema version does not match top-level field"
        )
    if metadata["schema_fingerprint"] != schema_fingerprint:
        raise CheckpointMetadataError(
            "metadata schema fingerprint does not match top-level field"
        )
    if schema_version < FIRST_METADATA_SCHEMA_VERSION:
        raise CheckpointMetadataError(
            "explicit checkpoint metadata is reserved for feature schema v7 and later"
        )

    return CheckpointVersion(
        metadata_version=metadata_version,
        model_format_version=model_format_version,
        feature_schema_version=metadata_schema_version,
        categorical_schema_version=metadata_categorical_version,
        schema_fingerprint=schema_fingerprint,
        model_architecture=MODEL_ARCHITECTURE,
        metadata_source="explicit_metadata",
    )
