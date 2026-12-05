#!/usr/bin/env python3
"""Convert unified combat action-sequence JSONL records into a NumPy dataset."""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import struct
import time
from pathlib import Path
from typing import Any

SUPPORTED_RECORD_VERSIONS = {1, 2}
ACTION_TYPES = {"MOVE_TO_CELL": 0, "ATTACK_TARGET": 1, "WAIT": 2, "END_SEQUENCE": 3, "RAISE_SHIELD": 4, "LOWER_SHIELD": 5}
MAX_STEPS = 32
GRID_RADIUS = 8
MAX_ENTITY_TARGETS = 32
TERRAIN_CELL_COUNT = 17 * 17
CATEGORICAL_SCHEMA_VERSION = 2
MAX_WAIT_TICKS = 200
RECENT_SEQUENCE_HISTORY_SIZE = 30
RECENT_SEQUENCE_HISTORY_FEATURE_SIZE = 16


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
    if not isinstance(schema["schemaVersion"], int) or isinstance(schema["schemaVersion"], bool):
        raise DatasetError("Feature schema version must be an integer")
    if schema.get("categoricalSchemaVersion") != CATEGORICAL_SCHEMA_VERSION:
        raise DatasetError("Unsupported categorical schema version")
    if not isinstance(schema["fingerprint"], str) or not schema["fingerprint"]:
        raise DatasetError("Feature schema fingerprint must be a non-empty string")
    if not isinstance(schema["inputSize"], int) or isinstance(schema["inputSize"], bool) or schema["inputSize"] < 1:
        raise DatasetError("Feature schema inputSize must be a positive integer")
    if not isinstance(schema["featureNames"], list) or len(schema["featureNames"]) != schema["inputSize"]:
        raise DatasetError("Feature schema featureNames must match inputSize")
    if not all(isinstance(name, str) for name in schema["featureNames"]):
        raise DatasetError("Every feature name must be a string")
    return schema


def validate_observation(encoded: Any, schema: dict[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(encoded, dict):
        raise ValueError(f"{name} must be an object")
    if encoded.get("schemaVersion") != schema["schemaVersion"]:
        raise ValueError(f"{name} schemaVersion mismatch")
    if encoded.get("schemaFingerprint") != schema["fingerprint"]:
        raise ValueError(f"{name} schemaFingerprint mismatch")
    if encoded.get("categoricalSchemaVersion") != CATEGORICAL_SCHEMA_VERSION:
        raise ValueError(f"{name} categoricalSchemaVersion mismatch")
    feature_names = encoded.get("featureNames")
    if feature_names is not None and feature_names != schema["featureNames"]:
        raise ValueError(f"{name} feature order does not match schema")

    values = encoded.get("values")
    if isinstance(values, str):
        try:
            packed = base64.b64decode(values, validate=True)
        except (ValueError, base64.binascii.Error) as exc:
            raise ValueError(f"{name} values are not valid base64") from exc
        expected_bytes = schema["inputSize"] * 4
        if len(packed) != expected_bytes:
            raise ValueError(f"{name} float32 payload must contain exactly {expected_bytes} bytes")
        numeric_values = list(struct.unpack(f"<{schema['inputSize']}f", packed))
    elif isinstance(values, list):
        if len(values) != schema["inputSize"]:
            raise ValueError(f"{name} values must contain exactly {schema['inputSize']} numbers")
        numeric_values = []
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name}[{index}] is not numeric")
            numeric_values.append(float(value))
    else:
        raise ValueError(f"{name} values must be a numeric array or base64 float32 payload")
    for index, number in enumerate(numeric_values):
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] is not finite")

    categorical_fields = (
        "entityTypeIds",
        "inventorySlots",
        "inventoryItemIds",
        "inventoryCounts",
        "terrainGroundBlockIds",
        "terrainFeetBlockIds",
        "terrainHeadBlockIds",
    )
    missing_categorical_fields = [
        field for field in categorical_fields if field not in encoded
    ]
    if missing_categorical_fields:
        raise ValueError(
            f"{name} is missing categorical fields: {', '.join(missing_categorical_fields)}"
        )

    entity_types = encoded["entityTypeIds"]
    if not isinstance(entity_types, list) or len(entity_types) > MAX_ENTITY_TARGETS:
        raise ValueError(f"{name} entityTypeIds must be an array of at most {MAX_ENTITY_TARGETS} entries")
    if not all(isinstance(entity_type, str) and entity_type for entity_type in entity_types):
        raise ValueError(f"{name} entityTypeIds must contain non-empty strings")

    terrain_blocks = (
        encoded["terrainGroundBlockIds"],
        encoded["terrainFeetBlockIds"],
        encoded["terrainHeadBlockIds"],
    )
    if any(
        not isinstance(block_ids, list)
        or len(block_ids) != TERRAIN_CELL_COUNT
        or not all(isinstance(block_id, str) and block_id for block_id in block_ids)
        for block_ids in terrain_blocks
    ):
        raise ValueError(
            f"{name} terrain block arrays must each contain {TERRAIN_CELL_COUNT} identifiers"
        )

    slots = encoded["inventorySlots"]
    item_ids = encoded["inventoryItemIds"]
    counts = encoded["inventoryCounts"]
    if not isinstance(slots, list) or not isinstance(item_ids, list) or not isinstance(counts, list):
        raise ValueError(f"{name} inventory categorical fields must be arrays")
    if not (len(slots) == len(item_ids) == len(counts)):
        raise ValueError(f"{name} inventory categorical arrays must have equal lengths")

    inventory: list[tuple[int, str, int]] = []
    seen_slots: set[int] = set()
    for index, (slot, item_id, count) in enumerate(zip(slots, item_ids, counts)):
        if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < 256:
            raise ValueError(f"{name}.inventorySlots[{index}] must be an integer in [0, 256)")
        if slot in seen_slots:
            raise ValueError(f"{name} contains duplicate inventory slot {slot}")
        seen_slots.add(slot)
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"{name}.inventoryItemIds[{index}] must be a non-empty string")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name}.inventoryCounts[{index}] must be a non-negative integer")
        inventory.append((slot, item_id, count))

    return {
        "values": numeric_values,
        "entity_types": entity_types,
        "terrain_blocks": list(zip(*terrain_blocks)),
        "inventory": inventory,
    }



def validate_observation_categories(encoded: Any, name: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Validate categorical fields without decoding or materializing numeric values."""
    if not isinstance(encoded, dict):
        raise ValueError(f"{name} must be an object")
    if encoded.get("schemaVersion") != schema["schemaVersion"]:
        raise ValueError(f"{name} schemaVersion mismatch")
    if encoded.get("schemaFingerprint") != schema["fingerprint"]:
        raise ValueError(f"{name} schemaFingerprint mismatch")
    if encoded.get("categoricalSchemaVersion") != CATEGORICAL_SCHEMA_VERSION:
        raise ValueError(f"{name} categoricalSchemaVersion mismatch")
    feature_names = encoded.get("featureNames")
    if feature_names is not None and feature_names != schema["featureNames"]:
        raise ValueError(f"{name} feature order does not match schema")

    categorical_fields = (
        "entityTypeIds", "inventorySlots", "inventoryItemIds", "inventoryCounts",
        "terrainGroundBlockIds", "terrainFeetBlockIds", "terrainHeadBlockIds",
    )
    missing = [field for field in categorical_fields if field not in encoded]
    if missing:
        raise ValueError(f"{name} is missing categorical fields: {', '.join(missing)}")
    entity_types = encoded["entityTypeIds"]
    if not isinstance(entity_types, list) or len(entity_types) > MAX_ENTITY_TARGETS:
        raise ValueError(f"{name} entityTypeIds must be an array of at most {MAX_ENTITY_TARGETS} entries")
    if not all(isinstance(value, str) and value for value in entity_types):
        raise ValueError(f"{name} entityTypeIds must contain non-empty strings")
    terrain_blocks = (
        encoded["terrainGroundBlockIds"], encoded["terrainFeetBlockIds"],
        encoded["terrainHeadBlockIds"],
    )
    if any(
        not isinstance(values, list) or len(values) != TERRAIN_CELL_COUNT
        or not all(isinstance(value, str) and value for value in values)
        for values in terrain_blocks
    ):
        raise ValueError(
            f"{name} terrain block arrays must each contain {TERRAIN_CELL_COUNT} identifiers"
        )
    slots = encoded["inventorySlots"]
    item_ids = encoded["inventoryItemIds"]
    counts = encoded["inventoryCounts"]
    if not isinstance(slots, list) or not isinstance(item_ids, list) or not isinstance(counts, list):
        raise ValueError(f"{name} inventory categorical fields must be arrays")
    if not (len(slots) == len(item_ids) == len(counts)):
        raise ValueError(f"{name} inventory categorical arrays must have equal lengths")
    inventory = []
    seen_slots = set()
    for index, (slot, item_id, count) in enumerate(zip(slots, item_ids, counts)):
        if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < 256:
            raise ValueError(f"{name}.inventorySlots[{index}] must be an integer in [0, 256)")
        if slot in seen_slots:
            raise ValueError(f"{name} contains duplicate inventory slot {slot}")
        seen_slots.add(slot)
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"{name}.inventoryItemIds[{index}] must be a non-empty string")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name}.inventoryCounts[{index}] must be a non-negative integer")
        inventory.append((slot, item_id, count))
    return {
        "entity_types": entity_types,
        "terrain_blocks": terrain_blocks,
        "inventory": inventory,
    }


def _peak_rss_bytes() -> int | None:
    """Return process peak RSS using the platform's high-water mark API."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except (ImportError, AttributeError, OSError):
        if sys.platform != "win32":
            return None
    try:
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
    except (AttributeError, OSError, TypeError):
        return None
    return None


def _rss_stage_snapshot(previous_peak: int | None) -> tuple[dict[str, int | None], int | None]:
    current_peak = _peak_rss_bytes()
    growth = (
        max(0, current_peak - previous_peak)
        if current_peak is not None and previous_peak is not None else None
    )
    return {"peak_rss_bytes": current_peak, "peak_rss_growth_bytes": growth}, current_peak

def parse_record(
    record: Any, schema: dict[str, Any], profile: str = "all",
    collect_next_categories: bool = True,
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    record_version = record.get("schemaVersion")
    if record_version not in SUPPORTED_RECORD_VERSIONS:
        raise ValueError(f"unsupported sequence record schemaVersion: {record_version}")

    experience = record.get("experience")
    if not isinstance(experience, dict):
        raise ValueError("experience object is missing")
    maid_uuid = experience.get("maidUuid")
    if not isinstance(maid_uuid, str) or not maid_uuid:
        raise ValueError("maidUuid must be a non-empty string")
    game_time = experience.get("gameTime")
    if isinstance(game_time, bool) or not isinstance(game_time, int):
        raise ValueError("gameTime must be an integer")
    reward = experience.get("reward")
    if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(float(reward)):
        raise ValueError("reward must be finite numeric")
    terminal = experience.get("terminal")
    if not isinstance(terminal, bool):
        raise ValueError("terminal must be boolean")

    raw_actions = experience.get("actions")
    if not isinstance(raw_actions, list) or not 1 <= len(raw_actions) <= MAX_STEPS:
        raise ValueError(f"actions must contain between 1 and {MAX_STEPS} steps")

    actions: list[tuple[int, int, int, int, int]] = []
    previous_x = 0
    previous_z = 0
    for index, action in enumerate(raw_actions):
        if not isinstance(action, dict):
            raise ValueError(f"actions[{index}] must be an object")
        action_type = action.get("actionType")
        if action_type not in ACTION_TYPES:
            raise ValueError(f"actions[{index}] has unknown actionType: {action_type}")
        action_id = ACTION_TYPES[action_type]
        grid_x = action.get("gridX")
        grid_z = action.get("gridZ")
        target_index = action.get("targetIndex")
        duration = action.get("durationTicks")

        values = (grid_x, grid_z, target_index, duration)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise ValueError(f"actions[{index}] arguments must be integers")
        if action_id == ACTION_TYPES["MOVE_TO_CELL"]:
            if not (-GRID_RADIUS <= grid_x <= GRID_RADIUS and -GRID_RADIUS <= grid_z <= GRID_RADIUS):
                raise ValueError(f"actions[{index}] movement cell is outside the 17x17 grid")
            if target_index != -1 or duration != 0:
                raise ValueError(f"actions[{index}] has invalid MOVE_TO_CELL arguments")
            delta_x = abs(grid_x - previous_x)
            delta_z = abs(grid_z - previous_z)
            if delta_x > 1 or delta_z > 1 or (delta_x == 0 and delta_z == 0):
                raise ValueError(f"actions[{index}] waypoint is not adjacent to the previous route cell")
            previous_x = grid_x
            previous_z = grid_z
        elif action_id == ACTION_TYPES["ATTACK_TARGET"]:
            if grid_x != 0 or grid_z != 0 or not (0 <= target_index < MAX_ENTITY_TARGETS) or duration != 0:
                raise ValueError(f"actions[{index}] has invalid ATTACK_TARGET arguments")
        elif action_id in (ACTION_TYPES["RAISE_SHIELD"], ACTION_TYPES["LOWER_SHIELD"]):
            if grid_x != 0 or grid_z != 0 or target_index != -1 or duration != 0:
                raise ValueError(f"actions[{index}] has invalid shield-action arguments")
        elif action_id == ACTION_TYPES["WAIT"]:
            if grid_x != 0 or grid_z != 0 or target_index != -1 or not (1 <= duration <= MAX_WAIT_TICKS):
                raise ValueError(f"actions[{index}] has invalid WAIT arguments")
        else:
            if grid_x != 0 or grid_z != 0 or target_index != -1 or duration != 0:
                raise ValueError(f"actions[{index}] has invalid END_SEQUENCE arguments")
            if index != len(raw_actions) - 1:
                raise ValueError("END_SEQUENCE must be the final token")
        actions.append((action_id, grid_x, grid_z, target_index, duration))

    if actions[-1][0] != ACTION_TYPES["END_SEQUENCE"]:
        raise ValueError("action sequence must end with END_SEQUENCE")

    state = validate_observation(record.get("observation"), schema, "observation")
    for index, (action_id, _, _, target_index, _) in enumerate(actions):
        if action_id == ACTION_TYPES["ATTACK_TARGET"] and target_index >= len(state["entity_types"]):
            raise ValueError(f"actions[{index}] targetIndex is outside the observed entity slots")
    if profile not in ("all", "normal"):
        raise ValueError(f"unknown dataset profile: {profile}")
    next_encoded = record.get("nextObservation")
    next_vocabulary = None
    if terminal:
        if next_encoded is not None:
            raise ValueError("terminal record must not contain nextObservation")
        next_state = None
    elif profile == "all":
        next_state = validate_observation(next_encoded, schema, "nextObservation")
        next_vocabulary = next_state
    else:
        if not isinstance(next_encoded, dict):
            raise ValueError("nextObservation must be an object")
        next_state = None
        if collect_next_categories:
            next_vocabulary = validate_observation_categories(next_encoded, "nextObservation", schema)

    return {
        "maid_uuid": maid_uuid,
        "game_time": game_time,
        "reward": float(reward),
        "terminal": terminal,
        "actions": actions,
        "state": state,
        "next_state": next_state,
        "next_vocabulary": next_vocabulary,
    }


def iter_input_lines(input_path: Path, byte_limit: int):
    """Read exactly one stable JSONL prefix without copying it to another file."""
    if byte_limit <= 0:
        raise DatasetError("Input byte limit must be positive")
    try:
        with input_path.open("rb") as reader:
            remaining = byte_limit
            while remaining > 0:
                line = reader.readline(remaining)
                if not line:
                    raise DatasetError(
                        f"Input ended before captured byte boundary: missing={remaining} bytes"
                    )
                remaining -= len(line)
                if remaining == 0 and not line.endswith(b"\n"):
                    if reader.read(1):
                        raise DatasetError("Input byte limit splits a JSONL record")
                yield line.decode("utf-8")
    except OSError as exc:
        raise DatasetError(f"Cannot read sequence file '{input_path}': {exc}") from exc


def convert_dataset(
    input_path: Path, schema_path: Path, output_path: Path, strict: bool,
    input_bytes: int | None = None, profile: str = "all",
) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError as exc:
        raise DatasetError(
            "NumPy is required. Install dependencies with: py -m pip install -r tools/requirements.txt"
        ) from exc

    if profile not in ("all", "normal"):
        raise DatasetError(f"Unknown dataset profile: {profile}")
    schema = load_schema(schema_path)
    stage_timings: dict[str, float] = {}
    stage_rss: dict[str, dict[str, int | None]] = {}
    previous_peak_rss = _peak_rss_bytes()
    errors: list[str] = []
    counts = {"lines": 0, "accepted": 0, "invalid": 0, "terminal": 0}
    vocabulary: set[str] = set()
    entity_vocabulary: set[str] = set()
    terrain_block_vocabulary: set[str] = set()
    max_inventory_slot = -1

    if input_bytes is None:
        try:
            input_bytes = input_path.stat().st_size
        except OSError as exc:
            raise DatasetError(f"Cannot stat sequence file '{input_path}': {exc}") from exc
    if input_bytes <= 0:
        raise DatasetError("Input byte limit must be positive")

    # Pass 1 validates one immutable byte prefix and collects compact vocabularies.
    # Normal mode validates next categorical data only to preserve the exact legacy vocabularies.
    pass_started = time.perf_counter()
    for line_number, line in enumerate(iter_input_lines(input_path, input_bytes), start=1):
        if not line.strip():
            continue
        counts["lines"] += 1
        try:
            parsed = parse_record(
                json.loads(line), schema, profile=profile, collect_next_categories=True
            )
            counts["accepted"] += 1
            counts["terminal"] += int(parsed["terminal"])
            observations = [parsed["state"]]
            if parsed["next_state"] is not None:
                observations.append(parsed["next_state"])
            elif parsed["next_vocabulary"] is not None:
                observations.append(parsed["next_vocabulary"])
            for observation in observations:
                entity_vocabulary.update(observation["entity_types"])
                for block_triplet in observation["terrain_blocks"]:
                    terrain_block_vocabulary.update(block_triplet)
                for slot, item_id, _ in observation["inventory"]:
                    vocabulary.add(item_id)
                    max_inventory_slot = max(max_inventory_slot, slot)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            counts["invalid"] += 1
            if len(errors) < 20:
                errors.append(f"line {line_number}: {exc}")

    stage_timings["pass1_seconds"] = time.perf_counter() - pass_started
    rss_snapshot, previous_peak_rss = _rss_stage_snapshot(previous_peak_rss)
    stage_rss["pass1"] = rss_snapshot

    if strict and counts["invalid"]:
        raise DatasetError(
            f"Strict mode rejected dataset: {counts['invalid']} invalid records. " + "; ".join(errors[:5])
        )
    if counts["accepted"] == 0:
        raise DatasetError("No valid unified action-sequence records were found")

    vocabulary = sorted(vocabulary)
    entity_vocabulary = sorted(entity_vocabulary)
    terrain_block_vocabulary = sorted(terrain_block_vocabulary)
    vocabulary_index = {item_id: index + 1 for index, item_id in enumerate(vocabulary)}
    entity_vocabulary_index = {
        entity_type: index + 1 for index, entity_type in enumerate(entity_vocabulary)
    }
    terrain_block_vocabulary_index = {
        block_id: index + 1 for index, block_id in enumerate(terrain_block_vocabulary)
    }
    max_inventory_slots = max(1, max_inventory_slot + 1)

    sample_count = counts["accepted"]
    input_size = schema["inputSize"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    def allocate_array(shape: tuple[int, ...], dtype: Any, fill_value: int | float | bool = 0):
        array = np.zeros(shape, dtype=dtype)
        if fill_value != 0:
            array.fill(fill_value)
        return array

    # Keep conversion buffers in RAM. Temporary memory-mapped staging caused
    # continuous disk traffic and unnecessary SSD writes during training setup.
    recent_history = allocate_array(
        (sample_count, RECENT_SEQUENCE_HISTORY_SIZE, RECENT_SEQUENCE_HISTORY_FEATURE_SIZE),
        np.float32,
    )
    states = allocate_array((sample_count, input_size), np.float32)
    next_states = allocate_array((sample_count, input_size), np.float32) if profile == "all" else None
    action_types = allocate_array((sample_count, MAX_STEPS), np.int8)
    move_grid_x = allocate_array((sample_count, MAX_STEPS), np.int8)
    move_grid_z = allocate_array((sample_count, MAX_STEPS), np.int8)
    target_indices = allocate_array((sample_count, MAX_STEPS), np.int16, -1)
    wait_ticks = allocate_array((sample_count, MAX_STEPS), np.int16)
    action_mask = allocate_array((sample_count, MAX_STEPS), np.bool_)
    entity_type_indices = allocate_array((sample_count, MAX_ENTITY_TARGETS), np.int32)
    next_entity_type_indices = allocate_array((sample_count, MAX_ENTITY_TARGETS), np.int32) if profile == "all" else None
    terrain_block_indices = allocate_array((sample_count, TERRAIN_CELL_COUNT, 3), np.int32)
    next_terrain_block_indices = allocate_array((sample_count, TERRAIN_CELL_COUNT, 3), np.int32) if profile == "all" else None
    equipment_item_indices = allocate_array((sample_count, max_inventory_slots), np.int32)
    equipment_counts = allocate_array((sample_count, max_inventory_slots), np.int16)
    next_equipment_item_indices = allocate_array((sample_count, max_inventory_slots), np.int32) if profile == "all" else None
    next_equipment_counts = allocate_array((sample_count, max_inventory_slots), np.int16) if profile == "all" else None
    rewards = allocate_array((sample_count,), np.float32)
    terminals = allocate_array((sample_count,), np.bool_)
    maid_uuids: list[str] = []
    game_times = np.zeros(sample_count, dtype=np.int64)
    history_rows: list[tuple[str, int, int, np.ndarray]] = []
    action_token_counts = np.zeros(len(ACTION_TYPES), dtype=np.int64)
    action_sequence_counts = np.zeros(len(ACTION_TYPES), dtype=np.int64)

    # Pass 2 decodes one record at a time and writes directly into RAM arrays.
    pass_started = time.perf_counter()
    row = 0
    for line_number, line in enumerate(iter_input_lines(input_path, input_bytes), start=1):
        if not line.strip():
            continue
        try:
            record = parse_record(
                json.loads(line), schema, profile=profile, collect_next_categories=False
            )
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
        state = record["state"]
        next_state = record["next_state"]
        states[row] = state["values"]
        if next_state is not None and next_states is not None:
            next_states[row] = next_state["values"]

        seen_action_types: set[int] = set()
        summary = np.zeros(RECENT_SEQUENCE_HISTORY_FEATURE_SIZE, dtype=np.float32)
        action_counts = np.zeros(len(ACTION_TYPES), dtype=np.float32)
        for step_index, (action_id, grid_x, grid_z, target_index, duration) in enumerate(record["actions"]):
            action_types[row, step_index] = action_id
            move_grid_x[row, step_index] = grid_x
            move_grid_z[row, step_index] = grid_z
            target_indices[row, step_index] = target_index
            wait_ticks[row, step_index] = duration
            action_mask[row, step_index] = True
            action_counts[action_id] += 1.0
            action_token_counts[action_id] += 1
            seen_action_types.add(action_id)
        action_sequence_counts[list(seen_action_types)] += 1
        summary[:len(ACTION_TYPES)] = action_counts / max(1.0, float(action_counts.sum()))
        summary[6] = np.tanh(record["reward"] / 5.0)
        summary[7] = float(record["terminal"])
        summary[8] = len(record["actions"]) / float(MAX_STEPS)
        maid_feature_count = min(7, len(state["values"]))
        summary[9:9 + maid_feature_count] = state["values"][:maid_feature_count]
        history_rows.append((record["maid_uuid"], record["game_time"], row, summary))

        for entity_index, entity_type in enumerate(state["entity_types"]):
            entity_type_indices[row, entity_index] = entity_vocabulary_index[entity_type]
        for cell_index, block_triplet in enumerate(state["terrain_blocks"]):
            for block_index, block_id in enumerate(block_triplet):
                terrain_block_indices[row, cell_index, block_index] = terrain_block_vocabulary_index[block_id]
        for slot, item_id, count in state["inventory"]:
            equipment_item_indices[row, slot] = vocabulary_index[item_id]
            equipment_counts[row, slot] = min(count, 32767)
        if next_state is not None and next_entity_type_indices is not None:
            for entity_index, entity_type in enumerate(next_state["entity_types"]):
                next_entity_type_indices[row, entity_index] = entity_vocabulary_index[entity_type]
            for cell_index, block_triplet in enumerate(next_state["terrain_blocks"]):
                for block_index, block_id in enumerate(block_triplet):
                    next_terrain_block_indices[row, cell_index, block_index] = terrain_block_vocabulary_index[block_id]
            for slot, item_id, count in next_state["inventory"]:
                next_equipment_item_indices[row, slot] = vocabulary_index[item_id]
                next_equipment_counts[row, slot] = min(count, 32767)

        rewards[row] = record["reward"]
        terminals[row] = record["terminal"]
        maid_uuids.append(record["maid_uuid"])
        game_times[row] = record["game_time"]
        row += 1

    stage_timings["pass2_seconds"] = time.perf_counter() - pass_started
    rss_snapshot, previous_peak_rss = _rss_stage_snapshot(previous_peak_rss)
    stage_rss["pass2"] = rss_snapshot

    if row != sample_count:
        raise DatasetError(
            f"Input changed between validation and conversion passes: expected {sample_count} records, wrote {row}"
        )

    # Preserve the original strictly-prior history semantics, including records
    # sharing a maid UUID and game time, while retaining only compact summaries.
    history_rows.sort(key=lambda item: (item[0], item[1]))
    history_by_maid: dict[str, list[np.ndarray]] = {}
    group_start = 0
    while group_start < len(history_rows):
        maid_uuid, game_time, _, _ = history_rows[group_start]
        group_end = group_start + 1
        while group_end < len(history_rows):
            candidate = history_rows[group_end]
            if candidate[0] != maid_uuid or candidate[1] != game_time:
                break
            group_end += 1
        history = history_by_maid.setdefault(maid_uuid, [])
        if history:
            history_array = np.asarray(history[-RECENT_SEQUENCE_HISTORY_SIZE:], dtype=np.float32)
            for _, _, record_index, _ in history_rows[group_start:group_end]:
                recent_history[record_index, -len(history_array):] = history_array
        for _, _, _, summary in history_rows[group_start:group_end]:
            history.append(summary)
        if len(history) > RECENT_SEQUENCE_HISTORY_SIZE:
            del history[:-RECENT_SEQUENCE_HISTORY_SIZE]
        group_start = group_end

    action_names = ("MOVE_TO_CELL", "ATTACK_TARGET", "WAIT", "END_SEQUENCE", "RAISE_SHIELD", "LOWER_SHIELD")
    total_action_tokens = int(action_token_counts.sum())
    action_distribution = {
        name: {
            "count": int(action_token_counts[index]),
            "ratio": (
                float(action_token_counts[index] / total_action_tokens)
                if total_action_tokens else 0.0
            ),
            "sequence_count": int(action_sequence_counts[index]),
        }
        for index, name in enumerate(action_names)
    }

    output_arrays = {
        "states": states,
        "action_types": action_types,
        "move_grid_x": move_grid_x,
        "move_grid_z": move_grid_z,
        "target_indices": target_indices,
        "wait_ticks": wait_ticks,
        "action_mask": action_mask,
        "entity_type_indices": entity_type_indices,
        "terrain_block_indices": terrain_block_indices,
        "terrain_block_vocabulary": np.asarray(["<padding>"] + terrain_block_vocabulary, dtype=np.str_),
        "entity_type_vocabulary": np.asarray(["<padding>"] + entity_vocabulary, dtype=np.str_),
        "equipment_item_indices": equipment_item_indices,
        "equipment_counts": equipment_counts,
        "equipment_vocabulary": np.asarray(["<padding>"] + vocabulary, dtype=np.str_),
        "rewards": rewards,
        "terminals": terminals,
        "maid_uuids": np.asarray(maid_uuids, dtype=np.str_),
        "game_times": game_times,
        "recent_history": recent_history,
        "schema_version": np.asarray(schema["schemaVersion"], dtype=np.int32),
        "categorical_schema_version": np.asarray(CATEGORICAL_SCHEMA_VERSION, dtype=np.int32),
        "schema_fingerprint": np.asarray(schema["fingerprint"]),
        "feature_names": np.asarray(schema["featureNames"], dtype=np.str_),
    }
    if profile == "all":
        output_arrays.update({
            "next_states": next_states,
            "next_entity_type_indices": next_entity_type_indices,
            "next_terrain_block_indices": next_terrain_block_indices,
            "next_equipment_item_indices": next_equipment_item_indices,
            "next_equipment_counts": next_equipment_counts,
        })
    compression_started = time.perf_counter()
    np.savez_compressed(output_path, **output_arrays)
    stage_timings["npz_compression_write_seconds"] = time.perf_counter() - compression_started
    rss_snapshot, previous_peak_rss = _rss_stage_snapshot(previous_peak_rss)
    stage_rss["npz_compression_write"] = rss_snapshot

    return {
        "input": str(input_path),
        "input_bytes": input_bytes,
        "output": str(output_path),
        "schema_version": schema["schemaVersion"],
        "schema_fingerprint": schema["fingerprint"],
        "input_size": input_size,
        "max_sequence_steps": MAX_STEPS,
        "entity_type_vocabulary_size": len(entity_vocabulary) + 1,
        "terrain_block_vocabulary_size": len(terrain_block_vocabulary) + 1,
        "equipment_vocabulary_size": len(vocabulary) + 1,
        "counts": counts,
        "action_distribution": action_distribution,
        "total_action_tokens": total_action_tokens,
        "errors": errors,
        "profile": profile,
        "stage_timings": stage_timings,
        "stage_peak_rss": stage_rss,
        "peak_rss_bytes": _peak_rss_bytes(),
        "npz_bytes": output_path.stat().st_size,
        "arrays": {
            "states": list(states.shape),
            "action_types": list(action_types.shape),
            "action_mask": list(action_mask.shape),
            "entity_type_indices": list(entity_type_indices.shape),
            "terrain_block_indices": list(terrain_block_indices.shape),
            "equipment_item_indices": list(equipment_item_indices.shape),
            **({
                "next_entity_type_indices": list(next_entity_type_indices.shape),
                "next_terrain_block_indices": list(next_terrain_block_indices.shape),
                "next_equipment_item_indices": list(next_equipment_item_indices.shape),
                "next_states": list(next_states.shape),
            } if profile == "all" else {}),
            "recent_history": list(recent_history.shape),
        },
    }

def _extract_input_schema_version(input_path: Path) -> int | None:
    """Read the version suffix from combat_action_sequences_vN[.training].jsonl."""
    stem = input_path.stem
    if "_v" not in stem:
        return None
    version_text = stem.rsplit("_v", 1)[1].split(".", 1)[0]
    return int(version_text) if version_text.isdigit() else None


def default_schema_path(input_path: Path) -> Path:
    version = _extract_input_schema_version(input_path)
    if version is None:
        return input_path.with_name("combat_feature_schema.json")
    return input_path.with_name(f"combat_feature_schema_v{version}.json")


def default_output_path(input_path: Path) -> Path:
    version = _extract_input_schema_version(input_path)
    if version is None:
        return input_path.with_name("combat_sequence_dataset.npz")
    return input_path.with_name(f"combat_sequence_dataset_v{version}.npz")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="combat_action_sequences.jsonl")
    parser.add_argument("--schema", type=Path, help="feature schema (defaults beside input)")
    parser.add_argument("--output", type=Path, help="output NPZ file (defaults beside input)")
    parser.add_argument("--input-bytes", type=int, help="read only this fixed byte prefix of an append-only input")
    parser.add_argument("--strict", action="store_true", help="fail if any invalid record is found")
    parser.add_argument(
        "--profile", choices=("all", "normal"), default="all",
        help="all preserves next-observation arrays for legacy descriptor consumers; normal skips next numeric decoding and arrays",
    )
    args = parser.parse_args()

    schema_path = args.schema or default_schema_path(args.input)
    output_path = args.output or default_output_path(args.input)
    try:
        summary = convert_dataset(
            args.input, schema_path, output_path, args.strict, args.input_bytes, args.profile
        )
    except DatasetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["counts"]["invalid"]:
        print("WARNING: Invalid sequence records were skipped.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
