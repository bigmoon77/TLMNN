#!/usr/bin/env python3
"""Generate deterministic Command-labelled teacher sequences from recorded observations.

The generator deliberately uses only features present in the serialized observation.
Unknown entity types are rejected for hostile-target tasks rather than guessed hostile.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import deque, Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from command_schema import CommandSchemaError, flank_goal as compute_flank_goal, validate_command  # noqa: E402
from prepare_sequence_dataset import load_schema, parse_record, validate_observation  # noqa: E402

RULE_VERSION = "command_teacher_v2"
MAX_TEACHER_ACTIONS = 31
HOSTILE_ENTITY_IDS = {
    "zombie", "skeleton", "creeper", "spider", "cave_spider", "enderman",
    "witch", "slime", "phantom", "drowned", "husk", "stray", "silverfish",
    "endermite", "guardian", "elder_guardian", "blaze", "ghast", "magma_cube",
    "piglin_brute", "hoglin", "zoglin", "ravager", "vindicator", "evoker",
    "vex", "warden", "wither", "ender_dragon", "pillager", "illusioner",
    "breeze", "bogged", "shulker", "giant", "wither_skeleton",
}


class TeacherError(ValueError):
    """A source observation cannot safely produce a teacher label."""


def _feature_map(observation: dict[str, Any], schema: dict[str, Any]) -> dict[str, float]:
    return dict(zip(schema["featureNames"], observation["values"]))


def _hostile_slots(
    observation: dict[str, Any],
    features: dict[str, float],
) -> list[int]:
    slots: list[int] = []
    for index, entity_type in enumerate(observation["entity_types"]):
        allied = features.get(f"entities[{index}].allied")
        if allied is None:
            raise TeacherError("entity_allied_feature_missing")
        if allied >= 0.5:
            continue
        namespace, separator, path = entity_type.partition(":")
        if not separator:
            raise TeacherError(f"invalid_entity_type:{entity_type}")
        if path in HOSTILE_ENTITY_IDS:
            slots.append(index)
    return slots


def _target_relative_position(features: dict[str, float], slot: int) -> tuple[float, float]:
    relative_x = features.get(f"entities[{slot}].relative_x")
    relative_z = features.get(f"entities[{slot}].relative_z")
    if relative_x is None or relative_z is None:
        raise TeacherError("entity_relative_position_features_missing")
    return relative_x * 64.0, relative_z * 64.0


def _flank_goal(
    target_x: float,
    target_z: float,
    side: str,
) -> tuple[int, int]:
    try:
        return compute_flank_goal(target_x, target_z, side)
    except ValueError as exc:
        raise TeacherError(str(exc)) from exc


def _retreat_goal(
    features: dict[str, float],
    target_x: float,
    target_z: float,
) -> tuple[int, int, list[tuple[int, int]]]:
    directions = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
    ]
    directions.sort(key=lambda direction: (
        direction[0] * target_x + direction[1] * target_z,
        direction[0] ** 2 + direction[1] ** 2,
    ))
    for goal_x, goal_z in directions:
        try:
            route = _find_route(features, goal_x, goal_z)
            return goal_x, goal_z, route
        except TeacherError:
            continue
    raise TeacherError("no_safe_retreat_cell")


def _standable(features: dict[str, float], x: int, z: int) -> bool:
    return features.get(f"terrain[{x},{z}].standable", 0.0) >= 0.5


def _find_route(
    features: dict[str, float],
    goal_x: int,
    goal_z: int,
) -> list[tuple[int, int]]:
    if not (-8 <= goal_x <= 8 and -8 <= goal_z <= 8):
        raise TeacherError("goal_outside_observation_grid")
    if not _standable(features, goal_x, goal_z):
        raise TeacherError("goal_cell_not_standable")

    start = (0, 0)
    queue: deque[tuple[int, int]] = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1))
    while queue:
        current = queue.popleft()
        if current == (goal_x, goal_z):
            break
        for dx, dz in directions:
            candidate = (current[0] + dx, current[1] + dz)
            if candidate in parent or not (-8 <= candidate[0] <= 8 and -8 <= candidate[1] <= 8):
                continue
            if candidate != start and not _standable(features, candidate[0], candidate[1]):
                continue
            parent[candidate] = current
            queue.append(candidate)
    goal = (goal_x, goal_z)
    if goal not in parent:
        raise TeacherError("goal_unreachable")
    route: list[tuple[int, int]] = []
    cursor = goal
    while cursor != start:
        route.append(cursor)
        previous = parent[cursor]
        if previous is None:
            raise TeacherError("route_parent_chain_invalid")
        cursor = previous
    route.reverse()
    if len(route) > MAX_TEACHER_ACTIONS:
        raise TeacherError("route_exceeds_action_limit")
    return route


def _move_action(x: int, z: int) -> dict[str, Any]:
    return {
        "actionType": "MOVE_TO_CELL",
        "gridX": x,
        "gridZ": z,
        "targetIndex": -1,
        "durationTicks": 0,
    }


def _attack_action(slot: int) -> dict[str, Any]:
    return {
        "actionType": "ATTACK_TARGET",
        "gridX": 0,
        "gridZ": 0,
        "targetIndex": slot,
        "durationTicks": 0,
    }


def _end_action() -> dict[str, Any]:
    return {
        "actionType": "END_SEQUENCE",
        "gridX": 0,
        "gridZ": 0,
        "targetIndex": -1,
        "durationTicks": 0,
    }


def _make_record(
    source: dict[str, Any],
    command: dict[str, Any],
    actions: list[dict[str, Any]],
    schema: dict[str, Any],
) -> dict[str, Any]:
    normalized_command = validate_command(command)
    result = copy.deepcopy(source)
    result["command"] = normalized_command
    result["experience"]["actions"] = actions
    # Validate the complete generated record through the same converter contract.
    parse_record(result, schema)
    result["teacher"] = {
        "rule_version": RULE_VERSION,
        "valid": True,
    }
    return result


def generate(
    input_path: Path,
    schema_path: Path,
    output_path: Path,
    invalid_output_path: Path,
    report_path: Path,
    move_goal_dx: int,
    move_goal_dz: int,
) -> dict[str, Any]:
    schema = load_schema(schema_path)
    # Missing equipment fields must be distinguishable from an observed empty hand.
    required_ranged_features = (
        "maid.holding_ranged_weapon",
        "maid.ranged_ammo_count",
    )
    missing_ranged_features = [
        name for name in required_ranged_features if name not in schema["featureNames"]
    ]
    if missing_ranged_features:
        raise ValueError(
            "schema is missing ranged-equipment evidence: "
            + ", ".join(missing_ranged_features)
        )
    if input_path.resolve() in {output_path.resolve(), invalid_output_path.resolve()}:
        raise ValueError("teacher outputs must not overwrite the input JSONL")
    counts: Counter[str] = Counter()
    invalid_reasons: Counter[str] = Counter()
    invalid_records = 0
    ranged_observations = 0
    ranged_weapon_observations = 0
    ranged_ammo_observations = 0
    ranged_eligible_observations = 0
    ranged_ineligible_observations = 0
    ranged_ineligible_reasons: Counter[str] = Counter()
    with input_path.open("r", encoding="utf-8") as reader, \
            output_path.open("w", encoding="utf-8", newline="\n") as writer, \
            invalid_output_path.open("w", encoding="utf-8", newline="\n") as invalid_writer:
        for line_number, line in enumerate(reader, 1):
            if not line.strip():
                continue
            try:
                source = json.loads(line)
                # Each command family is isolated so one invalid teacher does not erase valid labels.
                observation = validate_observation(source.get("observation"), schema, "observation")
                features = _feature_map(observation, schema)
                ranged_observations += 1
                has_ranged_weapon = features["maid.holding_ranged_weapon"] >= 0.5
                has_ranged_ammo = features["maid.ranged_ammo_count"] > 0.0
                ranged_weapon_observations += int(has_ranged_weapon)
                ranged_ammo_observations += int(has_ranged_ammo)
                ranged_eligible_observations += int(has_ranged_weapon and has_ranged_ammo)
                families: list[tuple[str, dict[str, Any]]] = []
                try:
                    route = _find_route(features, move_goal_dx, move_goal_dz)
                    command = {
                        "command_schema_version": 1, "role": "guard",
                        "objective": "move_to_point", "target_kind": "position",
                        "target_slot": -1, "goal_dx": float(move_goal_dx),
                        "goal_dz": float(move_goal_dz), "approach": "direct",
                        "engagement": "avoid_combat", "allow_melee": False,
                        "retreat_health_ratio": 0.0, "priority": 0.8, "duration_ticks": 200,
                    }
                    families.append(("move_to_point", _make_record(
                        source, command, [_move_action(x, z) for x, z in route] + [_end_action()], schema
                    )))
                except (TeacherError, CommandSchemaError, ValueError) as exc:
                    _write_invalid(invalid_writer, line_number, source, "move_to_point", str(exc))
                    invalid_reasons[f"move_to_point:{exc}"] += 1
                    invalid_records += 1

                try:
                    hostile_slots = _hostile_slots(observation, features)
                    if not hostile_slots:
                        raise TeacherError("no_known_hostile_target")
                    slot = hostile_slots[0]
                    attack = {
                        "command_schema_version": 1, "role": "assault",
                        "objective": "attack_target", "target_kind": "hostile",
                        "target_slot": slot, "goal_dx": 0.0, "goal_dz": 0.0,
                        "approach": "direct", "engagement": "free", "allow_melee": True,
                        "retreat_health_ratio": 0.0, "priority": 1.0, "duration_ticks": 200,
                    }
                    families.append(("attack_target", _make_record(
                        source, attack, [_attack_action(slot), _end_action()], schema
                    )))
                except (TeacherError, CommandSchemaError, ValueError) as exc:
                    _write_invalid(invalid_writer, line_number, source, "attack_target", str(exc))
                    invalid_reasons[f"attack_target:{exc}"] += 1
                    invalid_records += 1

                try:
                    if not hostile_slots:
                        raise TeacherError("no_known_hostile_target")
                    slot = hostile_slots[0]
                    target_x, target_z = _target_relative_position(features, slot)
                    retreat_x, retreat_z, retreat_route = _retreat_goal(
                        features, target_x, target_z
                    )
                    retreat = {
                        "command_schema_version": 1, "role": "assault",
                        "objective": "attack_target", "target_kind": "hostile",
                        "target_slot": slot, "goal_dx": float(retreat_x),
                        "goal_dz": float(retreat_z), "approach": "retreat",
                        "engagement": "avoid_combat", "allow_melee": False,
                        "retreat_health_ratio": 0.0, "priority": 1.0,
                        "duration_ticks": 200,
                    }
                    families.append(("retreat", _make_record(
                        source, retreat,
                        [_move_action(x, z) for x, z in retreat_route] + [_end_action()],
                        schema,
                    )))
                except (TeacherError, CommandSchemaError, ValueError) as exc:
                    _write_invalid(invalid_writer, line_number, source, "retreat", str(exc))
                    invalid_reasons[f"retreat:{exc}"] += 1
                    invalid_records += 1

                for flank_side, approach_name in (
                    ("left", "left_flank"), ("right", "right_flank")
                ):
                    try:
                        if not hostile_slots:
                            raise TeacherError("no_known_hostile_target")
                        slot = hostile_slots[0]
                        target_x, target_z = _target_relative_position(features, slot)
                        flank_x, flank_z = _flank_goal(target_x, target_z, flank_side)
                        flank_route = _find_route(features, flank_x, flank_z)
                        flank_command = {
                            "command_schema_version": 1, "role": "flanker",
                            "objective": "move_to_point", "target_kind": "position",
                            "target_slot": -1, "goal_dx": float(flank_x),
                            "goal_dz": float(flank_z), "approach": approach_name,
                            "engagement": "avoid_combat", "allow_melee": False,
                            "retreat_health_ratio": 0.0, "priority": 0.8,
                            "duration_ticks": 200,
                        }
                        families.append((f"{flank_side}_flank", _make_record(
                            source, flank_command,
                            [_move_action(x, z) for x, z in flank_route] + [_end_action()],
                            schema,
                        )))
                    except (TeacherError, CommandSchemaError, ValueError) as exc:
                        _write_invalid(invalid_writer, line_number, source, f"{flank_side}_flank", str(exc))
                        invalid_reasons[f"{flank_side}_flank:{exc}"] += 1
                        invalid_records += 1

                # Missing gear makes this command family ineligible for this
                # observation; it is not a malformed record and must not be
                # converted into a fabricated ranged-action demonstration.
                if not has_ranged_weapon or not has_ranged_ammo:
                    ranged_ineligible_observations += 1
                    if not has_ranged_weapon:
                        ranged_ineligible_reasons["ranged_weapon_missing"] += 1
                    if not has_ranged_ammo:
                        ranged_ineligible_reasons["ranged_ammo_missing"] += 1
                else:
                    try:
                        hostile_slots = _hostile_slots(observation, features)
                        if not hostile_slots:
                            raise TeacherError("no_known_hostile_target")
                        slot = hostile_slots[0]
                        hold = {
                            "command_schema_version": 1, "role": "guard",
                            "objective": "attack_target", "target_kind": "hostile",
                            "target_slot": slot, "goal_dx": 0.0, "goal_dz": 0.0,
                            "approach": "hold", "engagement": "ranged_preferred",
                            "allow_melee": False, "retreat_health_ratio": 0.0,
                            "priority": 1.0, "duration_ticks": 200,
                        }
                        families.append(("hold_ranged_preferred", _make_record(
                            source, hold, [_attack_action(slot), _end_action()], schema
                        )))
                    except (TeacherError, CommandSchemaError, ValueError) as exc:
                        _write_invalid(invalid_writer, line_number, source, "hold_ranged_preferred", str(exc))
                        invalid_reasons[f"hold_ranged_preferred:{exc}"] += 1
                        invalid_records += 1

                for family, generated_record in families:
                    writer.write(json.dumps(generated_record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts[family] += 1
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                invalid_records += 1
                invalid_reasons[f"record:{exc}"] += 1
                _write_invalid(invalid_writer, line_number, {}, "record", str(exc))

    report = {
        "rule_version": RULE_VERSION,
        "input": str(input_path),
        "output": str(output_path),
        "accepted_by_command": dict(counts),
        "invalid_records": invalid_records,
        "invalid_reasons": dict(invalid_reasons),
        "total_accepted": int(sum(counts.values())),
        "ranged_preferred_eligibility": {
            "observations_seen": ranged_observations,
            "ranged_weapon_observations": ranged_weapon_observations,
            "ranged_ammo_observations": ranged_ammo_observations,
            "weapon_and_ammo_observations": ranged_eligible_observations,
            "ineligible_observations": ranged_ineligible_observations,
            "ineligible_reasons": dict(ranged_ineligible_reasons),
            "teacher_samples": int(counts["hold_ranged_preferred"]),
            "status": (
                "not_evaluable_no_observed_ranged_equipment"
                if ranged_eligible_observations == 0
                else (
                    "eligible"
                    if counts["hold_ranged_preferred"] > 0
                    else "eligible_equipment_without_valid_target"
                )
            ),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _write_invalid(writer: Any, line_number: int, source: dict[str, Any], family: str, reason: str) -> None:
    experience = source.get("experience", {}) if isinstance(source, dict) else {}
    item = {
        "source_line": line_number,
        "maid_uuid": experience.get("maidUuid"),
        "game_time": experience.get("gameTime"),
        "command_family": family,
        "rule_version": RULE_VERSION,
        "valid": False,
        "reason": reason,
    }
    writer.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="recorded combat sequence JSONL")
    parser.add_argument("--schema", type=Path, required=True, help="matching combat feature schema JSON")
    parser.add_argument("--output", type=Path, required=True, help="new command-labelled teacher JSONL")
    parser.add_argument("--invalid-output", type=Path, help="invalid teacher report JSONL")
    parser.add_argument("--report", type=Path, help="summary JSON path")
    parser.add_argument("--move-goal-dx", type=int, default=4)
    parser.add_argument("--move-goal-dz", type=int, default=0)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    invalid_output = args.invalid_output or args.output.with_suffix(".invalid.jsonl")
    report_path = args.report or args.output.with_suffix(".report.json")
    report = generate(
        args.input, args.schema, args.output, invalid_output, report_path,
        args.move_goal_dx, args.move_goal_dz,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
