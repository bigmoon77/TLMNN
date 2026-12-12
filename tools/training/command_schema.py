"""Versioned command schema and tensor encoding for command-conditioned combat policies."""

from __future__ import annotations

import math
from typing import Any

COMMAND_SCHEMA_VERSION = 1

ROLE_VALUES = ("none", "assault", "flanker", "guard")
OBJECTIVE_VALUES = ("none", "attack_target", "move_to_point", "protect_ally")
TARGET_KIND_VALUES = ("none", "hostile", "ally", "position")
APPROACH_VALUES = ("none", "direct", "left_flank", "right_flank", "retreat", "hold")
ENGAGEMENT_VALUES = ("none", "free", "ranged_preferred", "melee_only", "avoid_combat")
ALLOW_MELEE_VALUES = (False, True)
MAX_TARGET_SLOT = 31
MAX_GOAL_OFFSET = 16.0
MAX_COMMAND_DURATION_TICKS = 72000

CATEGORICAL_FIELDS = (
    ("role", ROLE_VALUES),
    ("objective", OBJECTIVE_VALUES),
    ("target_kind", TARGET_KIND_VALUES),
    ("approach", APPROACH_VALUES),
    ("engagement", ENGAGEMENT_VALUES),
)


class CommandSchemaError(ValueError):
    """Raised when a command does not conform to Command Schema v1."""


def neutral_command() -> dict[str, Any]:
    """Return the explicit no-command value used by legacy callers."""
    return {
        "command_schema_version": COMMAND_SCHEMA_VERSION,
        "role": "none",
        "objective": "none",
        "target_kind": "none",
        "target_slot": -1,
        "goal_dx": 0.0,
        "goal_dz": 0.0,
        "approach": "none",
        "engagement": "none",
        "allow_melee": False,
        "retreat_health_ratio": 0.0,
        "priority": 0.0,
        "duration_ticks": 1,
    }


def validate_command(command: Any) -> dict[str, Any]:
    """Validate and return a normalized copy of a Command Schema v1 object."""
    if not isinstance(command, dict):
        raise CommandSchemaError("command must be a JSON object")

    allowed_fields = {
        "command_schema_version", "role", "objective", "target_kind",
        "target_slot", "goal_dx", "goal_dz", "approach", "engagement",
        "allow_melee", "retreat_health_ratio", "priority", "duration_ticks",
    }
    unknown_fields = set(command) - allowed_fields
    if unknown_fields:
        names = ", ".join(sorted(str(field) for field in unknown_fields))
        raise CommandSchemaError(f"unknown command fields: {names}")

    version = command.get("command_schema_version")
    if isinstance(version, bool) or version != COMMAND_SCHEMA_VERSION:
        raise CommandSchemaError(
            f"command_schema_version must be {COMMAND_SCHEMA_VERSION}"
        )

    normalized: dict[str, Any] = {"command_schema_version": COMMAND_SCHEMA_VERSION}
    for field, vocabulary in CATEGORICAL_FIELDS:
        value = command.get(field)
        if not isinstance(value, str) or value not in vocabulary:
            raise CommandSchemaError(
                f"{field} must be one of: {', '.join(vocabulary)}"
            )
        normalized[field] = value

    target_slot = command.get("target_slot")
    if (
        isinstance(target_slot, bool)
        or not isinstance(target_slot, int)
        or target_slot < -1
        or target_slot > MAX_TARGET_SLOT
    ):
        raise CommandSchemaError(
            f"target_slot must be -1 or an integer from 0 to {MAX_TARGET_SLOT}"
        )
    normalized["target_slot"] = target_slot

    for field in ("goal_dx", "goal_dz"):
        value = command.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CommandSchemaError(f"{field} must be numeric")
        number = float(value)
        if not math.isfinite(number) or abs(number) > MAX_GOAL_OFFSET:
            raise CommandSchemaError(
                f"{field} must be finite and between {-MAX_GOAL_OFFSET} and {MAX_GOAL_OFFSET}"
            )
        normalized[field] = number

    for field in ("retreat_health_ratio", "priority"):
        value = command.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CommandSchemaError(f"{field} must be numeric")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise CommandSchemaError(f"{field} must be finite and between 0 and 1")
        normalized[field] = number

    allow_melee = command.get("allow_melee")
    if not isinstance(allow_melee, bool):
        raise CommandSchemaError("allow_melee must be boolean")
    normalized["allow_melee"] = allow_melee

    duration = command.get("duration_ticks")
    if (
        isinstance(duration, bool)
        or not isinstance(duration, int)
        or duration < 1
        or duration > MAX_COMMAND_DURATION_TICKS
    ):
        raise CommandSchemaError(
            f"duration_ticks must be an integer from 1 to {MAX_COMMAND_DURATION_TICKS}"
        )
    normalized["duration_ticks"] = duration

    if normalized["target_kind"] in ("none", "position") and target_slot != -1:
        raise CommandSchemaError("target_slot must be -1 for none or position targets")
    if normalized["target_kind"] in ("hostile", "ally") and target_slot == -1:
        raise CommandSchemaError("entity targets require a valid target_slot")
    if normalized["objective"] == "attack_target" and normalized["target_kind"] != "hostile":
        raise CommandSchemaError("attack_target requires target_kind hostile")
    if normalized["objective"] == "move_to_point" and normalized["target_kind"] != "position":
        raise CommandSchemaError("move_to_point requires target_kind position")
    if normalized["objective"] == "protect_ally" and normalized["target_kind"] != "ally":
        raise CommandSchemaError("protect_ally requires target_kind ally")
    return normalized


def is_neutral_command(command: Any) -> bool:
    """Return whether a valid command is exactly the canonical neutral command."""
    normalized = validate_command(command)
    return normalized == neutral_command()


# Keep flank targets inside the 17x17 observation grid without collapsing
# left/right goals when the hostile itself is beyond the grid boundary.
FLANK_LATERAL_DISTANCE = 3.0
FLANK_MAX_RADIAL_DISTANCE = 5.0
FLANK_GRID_RADIUS = 8


def flank_goal(target_x: float, target_z: float, side: str) -> tuple[int, int]:
    if side not in ("left", "right"):
        raise ValueError("flank side must be left or right")
    if not math.isfinite(target_x) or not math.isfinite(target_z):
        raise ValueError("flank target position must be finite")
    target_length = math.hypot(target_x, target_z)
    if target_length < 0.5:
        raise ValueError("target_too_close_for_flank_goal")
    radial_distance = min(target_length, FLANK_MAX_RADIAL_DISTANCE)
    direction_x = target_x / target_length
    direction_z = target_z / target_length
    side_sign = 1.0 if side == "left" else -1.0
    perpendicular_x = -direction_z * side_sign
    perpendicular_z = direction_x * side_sign
    goal_x = round(direction_x * radial_distance + perpendicular_x * FLANK_LATERAL_DISTANCE)
    goal_z = round(direction_z * radial_distance + perpendicular_z * FLANK_LATERAL_DISTANCE)
    if not (
        -FLANK_GRID_RADIUS <= goal_x <= FLANK_GRID_RADIUS
        and -FLANK_GRID_RADIUS <= goal_z <= FLANK_GRID_RADIUS
    ):
        raise ValueError("flank_goal_outside_observation_grid")
    return int(goal_x), int(goal_z)


def encode_command(command: Any) -> tuple[list[int], list[float]]:
    """Encode a command as seven categorical IDs and five normalized scalars.

    Categorical order: role, objective, target kind, target slot, approach,
    engagement, allow melee. Numeric order: goal dx, goal dz, retreat ratio,
    priority, duration ratio.
    """
    normalized = validate_command(command)
    categorical = [
        ROLE_VALUES.index(normalized["role"]),
        OBJECTIVE_VALUES.index(normalized["objective"]),
        TARGET_KIND_VALUES.index(normalized["target_kind"]),
        normalized["target_slot"] + 1,
        APPROACH_VALUES.index(normalized["approach"]),
        ENGAGEMENT_VALUES.index(normalized["engagement"]),
        int(normalized["allow_melee"]),
    ]
    numeric = [
        normalized["goal_dx"] / MAX_GOAL_OFFSET,
        normalized["goal_dz"] / MAX_GOAL_OFFSET,
        normalized["retreat_health_ratio"],
        normalized["priority"],
        normalized["duration_ticks"] / MAX_COMMAND_DURATION_TICKS,
    ]
    return categorical, numeric
