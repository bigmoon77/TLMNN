#!/usr/bin/env python3
"""Convert MaidMind JSONL experience records into a validated NumPy dataset."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

RECORD_VERSION = 2
ACTION_NAMES = {
    0: "HOLD",
    1: "APPROACH_TARGET",
    2: "RETREAT_FROM_TARGET",
    3: "ATTACK_TARGET",
}


class DatasetError(Exception):
    pass


def load_schema(path: Path) -> dict[str, Any]:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Cannot read feature schema '{path}': {exc}") from exc

    required = ("schemaVersion", "fingerprint", "inputSize", "featureNames")
    missing = [key for key in required if key not in schema]
    if missing:
        raise DatasetError(f"Feature schema is missing fields: {', '.join(missing)}")
    if (
        isinstance(schema["schemaVersion"], bool)
        or not isinstance(schema["schemaVersion"], int)
        or schema["schemaVersion"] < 1
    ):
        raise DatasetError("Feature schema version must be a positive integer")
    if not isinstance(schema["fingerprint"], str) or not schema["fingerprint"]:
        raise DatasetError("Feature schema fingerprint must be a non-empty string")
    if (
        isinstance(schema["inputSize"], bool)
        or not isinstance(schema["inputSize"], int)
        or schema["inputSize"] < 1
    ):
        raise DatasetError("Feature schema inputSize must be a positive integer")
    if not isinstance(schema["featureNames"], list):
        raise DatasetError("Feature schema featureNames must be an array")
    if len(schema["featureNames"]) != schema["inputSize"]:
        raise DatasetError("Feature schema inputSize does not match featureNames length")
    if not all(isinstance(name, str) for name in schema["featureNames"]):
        raise DatasetError("Every feature name must be a string")
    return schema


def validate_vector(
    encoded: Any, schema: dict[str, Any], field_name: str, required: bool
) -> list[float] | None:
    if encoded is None:
        if required:
            raise ValueError(f"{field_name} is missing")
        return None
    if not isinstance(encoded, dict):
        raise ValueError(f"{field_name} must be an object")
    if encoded.get("schemaVersion") != schema["schemaVersion"]:
        raise ValueError(f"{field_name} schemaVersion mismatch")
    if encoded.get("schemaFingerprint") != schema["fingerprint"]:
        raise ValueError(f"{field_name} schemaFingerprint mismatch")
    if encoded.get("featureNames") != schema["featureNames"]:
        raise ValueError(f"{field_name} feature order does not match schema")

    values = encoded.get("values")
    if not isinstance(values, list) or len(values) != schema["inputSize"]:
        raise ValueError(f"{field_name} values must contain exactly {schema['inputSize']} numbers")

    result: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field_name}[{index}] is not numeric")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{field_name}[{index}] is not finite")
        result.append(numeric)
    return result


def parse_record(record: Any, schema: dict[str, Any]) -> tuple | str:
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    version = record.get("schemaVersion")
    if isinstance(version, bool):
        raise ValueError("record schemaVersion must be an integer")
    if version == 1:
        return "legacy"
    if version != RECORD_VERSION:
        raise ValueError(f"unsupported record schemaVersion: {version}")

    experience = record.get("experience")
    if not isinstance(experience, dict):
        raise ValueError("experience object is missing")
    action_id = experience.get("actionId")
    if (
        isinstance(action_id, bool)
        or not isinstance(action_id, int)
        or action_id not in ACTION_NAMES
    ):
        raise ValueError(f"unknown actionId: {action_id}")
    reward = experience.get("reward")
    if isinstance(reward, bool) or not isinstance(reward, (int, float)):
        raise ValueError("reward must be numeric")
    reward = float(reward)
    if not math.isfinite(reward):
        raise ValueError("reward must be finite")
    terminal = experience.get("terminal")
    if not isinstance(terminal, bool):
        raise ValueError("terminal must be boolean")
    maid_uuid = experience.get("maidUuid")
    if not isinstance(maid_uuid, str) or not maid_uuid:
        raise ValueError("maidUuid must be a non-empty string")
    game_time = experience.get("gameTime")
    if isinstance(game_time, bool) or not isinstance(game_time, int):
        raise ValueError("gameTime must be an integer")

    state = validate_vector(record.get("observation"), schema, "observation", True)
    next_state = validate_vector(
        record.get("nextObservation"), schema, "nextObservation", not terminal
    )
    if terminal and next_state is not None:
        raise ValueError("terminal record must not contain nextObservation")
    if next_state is None:
        next_state = [0.0] * schema["inputSize"]
    return state, action_id, reward, next_state, terminal, maid_uuid, game_time


def convert_dataset(input_path: Path, schema_path: Path, output_path: Path, strict: bool) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError as exc:
        raise DatasetError(
            "NumPy is required. Install dependencies with: python -m pip install -r tools/requirements.txt"
        ) from exc

    schema = load_schema(schema_path)
    states: list[list[float]] = []
    actions: list[int] = []
    rewards: list[float] = []
    next_states: list[list[float]] = []
    terminals: list[bool] = []
    maid_uuids: list[str] = []
    game_times: list[int] = []
    counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    errors: list[str] = []

    try:
        reader = input_path.open("r", encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"Cannot open experience file '{input_path}': {exc}") from exc

    with reader:
        for line_number, line in enumerate(reader, start=1):
            if not line.strip():
                continue
            counts["lines"] += 1
            try:
                parsed = parse_record(json.loads(line), schema)
                if parsed == "legacy":
                    counts["legacy_raw_only"] += 1
                    continue
                state, action_id, reward, next_state, terminal, maid_uuid, game_time = parsed
                states.append(state)
                actions.append(action_id)
                rewards.append(reward)
                next_states.append(next_state)
                terminals.append(terminal)
                maid_uuids.append(maid_uuid)
                game_times.append(game_time)
                counts["accepted"] += 1
                counts["terminal"] += int(terminal)
                action_counts[ACTION_NAMES[action_id]] += 1
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                counts["invalid"] += 1
                if len(errors) < 20:
                    errors.append(f"line {line_number}: {exc}")

    if strict and counts["invalid"]:
        raise DatasetError(
            f"Strict mode rejected dataset: {counts['invalid']} invalid records. " + "; ".join(errors[:5])
        )
    if not states:
        raise DatasetError("No valid schema-v2 training records were found")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        states=np.asarray(states, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        rewards=np.asarray(rewards, dtype=np.float32),
        next_states=np.asarray(next_states, dtype=np.float32),
        terminals=np.asarray(terminals, dtype=np.bool_),
        maid_uuids=np.asarray(maid_uuids, dtype=np.str_),
        game_times=np.asarray(game_times, dtype=np.int64),
        schema_version=np.asarray(schema["schemaVersion"], dtype=np.int32),
        schema_fingerprint=np.asarray(schema["fingerprint"]),
        feature_names=np.asarray(schema["featureNames"], dtype=np.str_),
    )

    return {
        "input": str(input_path),
        "output": str(output_path),
        "schema_version": schema["schemaVersion"],
        "schema_fingerprint": schema["fingerprint"],
        "input_size": schema["inputSize"],
        "counts": dict(counts),
        "actions": dict(action_counts),
        "unique_maids": len(set(maid_uuids)),
        "errors": errors,
        "arrays": {
            "states": [len(states), schema["inputSize"]],
            "actions": [len(actions)],
            "rewards": [len(rewards)],
            "next_states": [len(next_states), schema["inputSize"]],
            "terminals": [len(terminals)],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="combat_experience.jsonl")
    parser.add_argument("--schema", type=Path, help="feature schema (defaults beside input)")
    parser.add_argument("--output", type=Path, help="output .npz (defaults beside input)")
    parser.add_argument("--strict", action="store_true", help="fail if any invalid record is found")
    args = parser.parse_args()

    schema_path = args.schema or args.input.with_name("combat_feature_schema.json")
    output_path = args.output or args.input.with_name("combat_dataset.npz")
    try:
        summary = convert_dataset(args.input, schema_path, output_path, args.strict)
    except DatasetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["counts"].get("invalid", 0):
        print("WARNING: Invalid records were skipped.", file=sys.stderr)
    if summary["counts"].get("legacy_raw_only", 0):
        print("INFO: Legacy v1 records were skipped; only v2 records contain encoded vectors.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
