"""Export the Transformer commander v1 dataset from commander_trajectory.jsonl.

Arena trajectory records written by the updated RuleCommander carry top-level
`spatialRegions` (16 4x4 region summaries) and `transformerCandidates` (up to
48 reachable non-edge candidate cells), plus per-maid `nn2Features` and
`enemyFeatures` with world positions. Each such decision exports one team
sample with 76 tokens and per-maid-slot BC labels:

  role label            (8 canonical roles, -1 masked)
  enemy pointer label   (0..7 enemy slot, 8 = none, -1 masked)
  candidate cell label  (nearest candidate to teacher destination, -1 masked
                         when no destination or destination is farther than
                         --far-distance blocks from every candidate)

Older trajectory records without the spatial/candidate fields are skipped.

Usage:
  py tools/commander/export_transformer_dataset.py \
      --trajectory run/commander_trajectory.jsonl \
      --output run/commander_transformer_dataset.npz
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

try:
    from transformer_commander_model import (
        TOKEN_TYPES, TOKEN_COUNT, CONTENT_DIM, POS_DIM, MAX_MAIDS, MAX_ENEMIES,
        NUM_SPATIAL, MAX_CANDIDATES, ROLES, POINTER_NONE_INDEX,
        COMMANDER_INDEX, MAID_START, ENEMY_START, SPATIAL_START,
        CANDIDATE_START, clamp01,
    )
except ImportError:  # pragma: no cover - when imported as package
    from tools.commander.transformer_commander_model import (
        TOKEN_TYPES, TOKEN_COUNT, CONTENT_DIM, POS_DIM, MAX_MAIDS, MAX_ENEMIES,
        NUM_SPATIAL, MAX_CANDIDATES, ROLES, POINTER_NONE_INDEX,
        COMMANDER_INDEX, MAID_START, ENEMY_START, SPATIAL_START,
        CANDIDATE_START, clamp01,
    )

try:
    from export_dataset import build_features as build_nn2_features, is_lethal_melee_record
except ImportError:  # pragma: no cover
    from tools.commander.export_dataset import build_features as build_nn2_features, is_lethal_melee_record

DATASET_SCHEMA = "commander_transformer_dataset_v1"


def _num(value, default=0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _vec3(value, fallback=None):
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            x, y, z = float(value[0]), float(value[1]), float(value[2])
        except (TypeError, ValueError):
            return fallback
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            return (x, y, z)
    return fallback


def _set_position(pos: np.ndarray, index: int, position, centroid) -> None:
    if position is None or centroid is None:
        return
    dx = position[0] - centroid[0]
    dy = position[1] - centroid[1]
    dz = position[2] - centroid[2]
    horizontal = math.sqrt(dx * dx + dz * dz)
    pos[index, 0] = max(-1.0, min(1.0, dx / 32.0))
    pos[index, 1] = max(-1.0, min(1.0, dz / 32.0))
    pos[index, 2] = max(-1.0, min(1.0, dy / 16.0))
    pos[index, 3] = clamp01(horizontal / 32.0)
    if horizontal > 1e-6:
        pos[index, 4] = dx / horizontal
        pos[index, 5] = dz / horizontal
    else:
        pos[index, 4] = 0.0
        pos[index, 5] = 0.0


def _normalize_damage(value) -> float:
    value = _num(value, -1.0)
    if value < 0.0:
        return 0.0
    return clamp01(value / 24.0)


def _maid_base_features(record: dict, maid: dict) -> list[float]:
    precomputed = maid.get("nn2Features")
    if isinstance(precomputed, list) and len(precomputed) >= 85:
        return [clamp01(v) for v in precomputed[:85]]
    return [clamp01(v) for v in build_nn2_features(record, maid)[:85]]


def build_tokens(record: dict):
    """Build the fixed 76-token content/position/mask arrays for one record."""
    content = np.zeros((TOKEN_COUNT, CONTENT_DIM), dtype=np.float32)
    pos = np.zeros((TOKEN_COUNT, POS_DIM), dtype=np.float32)
    mask = np.zeros(TOKEN_COUNT, dtype=bool)

    maids = sorted(record.get("maids") or [],
                   key=lambda m: str(m.get("uuid", "")))[:MAX_MAIDS]
    centroid = _vec3(record.get("centroid"))
    if centroid is None:
        positions = [_vec3(m.get("pos"), (0.0, 0.0, 0.0)) for m in maids]
        if positions:
            centroid = (
                sum(p[0] for p in positions) / len(positions),
                sum(p[1] for p in positions) / len(positions),
                sum(p[2] for p in positions) / len(positions),
            )
        else:
            centroid = (0.0, 0.0, 0.0)
    enemies = (record.get("enemyFeatures") or [])[:MAX_ENEMIES]
    spatial = (record.get("spatialRegions") or [])[:NUM_SPATIAL]
    candidates = (record.get("transformerCandidates") or [])[:MAX_CANDIDATES]
    target_uuid = record.get("target")

    # Commander token global summary.
    mask[COMMANDER_INDEX] = True
    commander = content[COMMANDER_INDEX]
    commander[0] = clamp01(len(maids) / 8.0)
    if maids:
        health_sum = 0.0
        melee = 0
        ranged = 0
        for maid in maids:
            max_health = max(1.0, _num(maid.get("maxHealth"), 20.0))
            health_sum += clamp01(_num(maid.get("health"), 0.0) / max_health)
            m = maid.get("mask") or {}
            if m.get("melee"):
                melee += 1
            if m.get("ranged"):
                ranged += 1
        commander[1] = clamp01(health_sum / len(maids))
        commander[2] = clamp01(melee / len(maids))
        commander[3] = clamp01(ranged / len(maids))
    enemy_count = record.get("enemies")
    if enemy_count is None:
        enemy_count = len(record.get("enemyFeatures") or [])
    commander[4] = clamp01(_num(enemy_count, 0.0) / 8.0)
    commander[5] = 1.0 if any(bool(e.get("ranged")) for e in enemies) else 0.0
    commander[6] = 1.0 if spatial else 0.0
    commander[7] = clamp01(len(candidates) / 48.0)

    # Maid tokens (first 85 values mirror CommanderNn2Features v3).
    for i, maid in enumerate(maids):
        index = MAID_START + i
        mask[index] = True
        base = _maid_base_features(record, maid)
        content[index, :len(base)] = base
        _set_position(pos, index, _vec3(maid.get("pos")), centroid)

    # Enemy tokens.
    for j, enemy in enumerate(enemies):
        index = ENEMY_START + j
        mask[index] = True
        row = content[index]
        max_health = max(1.0, _num(enemy.get("maxHealth"), 1.0))
        health = _num(enemy.get("health"), 0.0)
        row[0] = 1.0
        row[1] = 1.0 if enemy.get("ranged") else 0.0
        row[2] = clamp01(health / max_health)
        row[3] = clamp01(max_health / 100.0)
        row[4] = clamp01(_num(enemy.get("speed"), 0.0))
        row[5] = clamp01(_num(enemy.get("distSquadCentroid"), 0.0) / 32.0)
        damage = enemy.get("weaponClassDamage") or {}
        row[6] = _normalize_damage(damage.get("normal", -1))
        row[7] = _normalize_damage(damage.get("beam", -1))
        row[8] = _normalize_damage(damage.get("explosive", -1))
        row[9] = 1.0 if target_uuid and enemy.get("uuid") == target_uuid else 0.0
        row[10] = clamp01(max(0.0, _num(enemy.get("meleeDamage"), 0.0)) / 200.0)
        row[11] = clamp01(max(0.0, _num(enemy.get("attackDamage"), 0.0)) / 200.0)
        row[12] = clamp01(max(0.0, _num(enemy.get("observedMeanDamage"), 0.0)) / 200.0)
        row[13] = clamp01(max(0.0, _num(enemy.get("observedMaxDamage"), 0.0)) / 200.0)
        enemy_pos = _vec3(enemy.get("pos"))
        if enemy_pos is None:
            # Legacy records have no per-enemy position: place on centroid.
            enemy_pos = centroid
        _set_position(pos, index, enemy_pos, centroid)

    # Spatial summary tokens.
    for r, region in enumerate(spatial):
        index = SPATIAL_START + r
        mask[index] = True
        row = content[index]
        features = region.get("features") or []
        for k in range(6):
            row[k] = clamp01(features[k]) if k < len(features) else 0.0
        row[6] = (r // 4) / 3.0
        row[7] = (r % 4) / 3.0
        row[8] = clamp01(max(0.0, _num(features[6], 0.0)) / 200.0) if len(features) > 6 else 0.0
        _set_position(pos, index, _vec3(region.get("pos")), centroid)

    # Candidate cell tokens.
    target_pos = None
    if target_uuid:
        for enemy in enemies:
            if enemy.get("uuid") == target_uuid:
                target_pos = _vec3(enemy.get("pos"))
                break
    maid_positions = [_vec3(maid.get("pos")) for maid in maids]

    def _write_relative(row, offset, cx, cz, ref):
        if ref is None:
            return
        dx = cx - ref[0]
        dz = cz - ref[2]
        horizontal = math.sqrt(dx * dx + dz * dz)
        row[offset] = max(-1.0, min(1.0, dx / 32.0))
        row[offset + 1] = max(-1.0, min(1.0, dz / 32.0))
        row[offset + 2] = clamp01(horizontal / 32.0)
        if horizontal > 1e-6:
            row[offset + 3] = dx / horizontal
            row[offset + 4] = dz / horizontal
        else:
            row[offset + 3] = 0.0
            row[offset + 4] = 0.0

    for k, candidate in enumerate(candidates):
        index = CANDIDATE_START + k
        mask[index] = True
        row = content[index]
        melee_threat = _num(candidate.get("meleeThreat"), -1.0)
        escape_exists = bool(candidate.get("escapeExists"))
        escape_time = max(0.0, _num(candidate.get("escapeTime"), 0.0))
        escape_exposure = max(0.0, _num(candidate.get("escapeExposure"), 0.0))
        ally_line = _num(candidate.get("allyLineDistance"), -1.0)
        dist_enemy = _num(candidate.get("distEnemy"), -1.0)
        row[0] = clamp01(candidate.get("exposure", 0.0))
        row[1] = clamp01(candidate.get("rangedExposure", 0.0))
        row[2] = 0.0 if melee_threat < 0.0 else clamp01(1.0 - melee_threat / 32.0)
        row[3] = clamp01(max(0.0, melee_threat) / 32.0) if melee_threat >= 0.0 else 0.0
        row[4] = 1.0 if escape_exists else 0.0
        row[5] = clamp01(1.0 / (1.0 + escape_time / 40.0 + escape_exposure / 10.0)) \
            if escape_exists else 0.0
        row[6] = clamp01(escape_time / 200.0)
        row[7] = clamp01(escape_exposure / 40.0)
        row[8] = clamp01(_num(candidate.get("exits"), 0.0) / 4.0)
        row[9] = 1.0 if ally_line < 0.0 else clamp01(ally_line / 32.0)
        row[10] = clamp01(_num(candidate.get("alliesAtRisk"), 0.0) / 3.0)
        row[11] = 1.0 if candidate.get("losToTarget") else 0.0
        row[12] = 1.0 if dist_enemy < 0.0 else clamp01(dist_enemy / 32.0)
        row[13] = 1.0 if candidate.get("reachable", True) else 0.0
        cell_pos = _vec3(candidate.get("cell"))
        if cell_pos is not None:
            _write_relative(row, 14, cell_pos[0], cell_pos[2], target_pos)
            row[19] = 1.0 if target_pos is not None else 0.0
            for maid_i in range(MAX_MAIDS):
                ref = maid_positions[maid_i] if maid_i < len(maid_positions) else None
                _write_relative(row, 20 + maid_i * 5, cell_pos[0], cell_pos[2], ref)
        row[83] = clamp01(max(0.0, _num(candidate.get("approachRisk"), 0.0)) / 200.0)
        row[84] = 1.0 if candidate.get("lethalRisk") else 0.0
        # Candidate slot positional feature (one-hot over the 48 ordered slots).
        if k < MAX_CANDIDATES:
            row[35 + k] = 1.0
        _set_position(pos, index, cell_pos, centroid)

    return content, pos, mask


def build_labels(record: dict, far_distance: float = 6.0):
    """Build per-maid-slot BC labels for one team decision."""
    role_labels = np.full(MAX_MAIDS, -1, dtype=np.int16)
    enemy_labels = np.full(MAX_MAIDS, -1, dtype=np.int16)
    candidate_labels = np.full(MAX_MAIDS, -1, dtype=np.int16)
    maids = sorted(record.get("maids") or [],
                   key=lambda m: str(m.get("uuid", "")))[:MAX_MAIDS]
    enemies = (record.get("enemyFeatures") or [])[:MAX_ENEMIES]
    candidates = (record.get("transformerCandidates") or [])[:MAX_CANDIDATES]
    target_uuid = record.get("target")
    enemy_index = None
    for j, enemy in enumerate(enemies):
        if target_uuid and enemy.get("uuid") == target_uuid:
            enemy_index = j
            break
    if enemy_index is None and not enemies:
        enemy_index = POINTER_NONE_INDEX

    for i, maid in enumerate(maids):
        role = maid.get("role")
        if role in ROLES:
            role_labels[i] = ROLES.index(role)
        if enemy_index is not None:
            enemy_labels[i] = enemy_index
        dest = _vec3(maid.get("dest"))
        if dest is None and role == "rally":
            dest = _vec3(maid.get("pos"))
        if dest is not None and candidates:
            best_index = -1
            best_distance = float("inf")
            for k, candidate in enumerate(candidates):
                cell = _vec3(candidate.get("cell"))
                if cell is None:
                    continue
                dx = cell[0] - dest[0]
                dz = cell[2] - dest[2]
                dist = math.sqrt(dx * dx + dz * dz)
                if dist < best_distance:
                    best_distance = dist
                    best_index = k
            if best_index >= 0 and best_distance <= far_distance:
                candidate_labels[i] = best_index
    return role_labels, enemy_labels, candidate_labels


def export_transformer_dataset(trajectory_path: Path, far_distance: float = 6.0,
                               exclude_min_melee_damage: float = 0.0):
    contents = []
    positions = []
    masks = []
    role_labels = []
    enemy_labels = []
    candidate_labels = []
    candidate_cells = []
    total_rows = 0
    excluded_lethal_rows = 0
    skipped_without_transformer_fields = 0
    with Path(trajectory_path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            total_rows += 1
            if is_lethal_melee_record(record, exclude_min_melee_damage):
                excluded_lethal_rows += 1
                continue
            if "spatialRegions" not in record or "transformerCandidates" not in record:
                skipped_without_transformer_fields += 1
                continue
            maids = record.get("maids") or []
            if not maids:
                skipped_without_transformer_fields += 1
                continue
            if not (record.get("spatialRegions") or []):
                skipped_without_transformer_fields += 1
                continue
            content, pos, mask = build_tokens(record)
            r_labels, e_labels, c_labels = build_labels(record, far_distance)
            contents.append(content)
            positions.append(pos)
            masks.append(mask)
            role_labels.append(r_labels)
            enemy_labels.append(e_labels)
            candidate_labels.append(c_labels)
            cells = np.zeros((MAX_CANDIDATES, 2), dtype=np.float32)
            for k, candidate in enumerate((record.get("transformerCandidates") or [])[:MAX_CANDIDATES]):
                cell = _vec3(candidate.get("cell"))
                if cell is not None:
                    cells[k, 0] = cell[0]
                    cells[k, 1] = cell[2]
            candidate_cells.append(cells)
    n = len(contents)
    meta = {
        "schema": DATASET_SCHEMA,
        "source": str(trajectory_path),
        "source_decisions": total_rows,
        "excluded_lethal_rows": excluded_lethal_rows,
        "exclude_min_melee_damage": exclude_min_melee_damage,
        "skipped_without_transformer_fields": skipped_without_transformer_fields,
        "samples": n,
        "far_distance": far_distance,
        "roles": list(ROLES),
        "token_count": TOKEN_COUNT,
        "content_dim": CONTENT_DIM,
        "pos_dim": POS_DIM,
        "token_types": TOKEN_TYPES.tolist(),
        "architecture_name": "commander_transformer_v1",
    }
    if n == 0:
        content_arr = np.zeros((0, TOKEN_COUNT, CONTENT_DIM), dtype=np.float32)
        pos_arr = np.zeros((0, TOKEN_COUNT, POS_DIM), dtype=np.float32)
        mask_arr = np.zeros((0, TOKEN_COUNT), dtype=bool)
        role_arr = np.zeros((0, MAX_MAIDS), dtype=np.int16)
        enemy_arr = np.zeros((0, MAX_MAIDS), dtype=np.int16)
        cand_arr = np.zeros((0, MAX_MAIDS), dtype=np.int16)
        cell_arr = np.zeros((0, MAX_CANDIDATES, 2), dtype=np.float32)
    else:
        content_arr = np.stack(contents).astype(np.float32)
        pos_arr = np.stack(positions).astype(np.float32)
        mask_arr = np.stack(masks).astype(bool)
        role_arr = np.stack(role_labels).astype(np.int16)
        enemy_arr = np.stack(enemy_labels).astype(np.int16)
        cand_arr = np.stack(candidate_labels).astype(np.int16)
        cell_arr = np.stack(candidate_cells).astype(np.float32)
    meta["role_counts"] = {
        ROLES[int(idx)]: int((role_arr == idx).sum())
        for idx in range(len(ROLES))
    }
    meta["enemy_label_valid"] = int((enemy_arr >= 0).sum())
    meta["candidate_label_valid"] = int((cand_arr >= 0).sum())
    return {
        "content": content_arr,
        "pos": pos_arr,
        "token_mask": mask_arr,
        "role_labels": role_arr,
        "enemy_labels": enemy_arr,
        "candidate_labels": cand_arr,
        "candidate_cells": cell_arr,
        "meta": meta,
    }


def save_dataset(dataset: dict, output: Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        content=dataset["content"],
        pos=dataset["pos"],
        token_mask=dataset["token_mask"],
        role_labels=dataset["role_labels"],
        enemy_labels=dataset["enemy_labels"],
        candidate_labels=dataset["candidate_labels"],
        candidate_cells=dataset["candidate_cells"],
        meta_json=np.array(json.dumps(dataset["meta"])),
    )


def main():
    parser = argparse.ArgumentParser(description="Export Transformer commander v1 dataset")
    parser.add_argument("--trajectory", default="run/commander_trajectory.jsonl")
    parser.add_argument("--output", default="run/commander_transformer_dataset.npz")
    parser.add_argument("--far-distance", type=float, default=6.0,
                        help="mask destination loss when teacher destination is farther than this from every candidate")
    parser.add_argument("--exclude-min-melee-damage", type=float, default=0.0,
                        help="skip trajectory decisions against enemies with effective melee damage >= this value "
                             "(also always skips resurrecttf tank-family types; 0 disables filtering)")
    args = parser.parse_args()
    dataset = export_transformer_dataset(Path(args.trajectory), args.far_distance,
                                         args.exclude_min_melee_damage)
    save_dataset(dataset, Path(args.output))
    meta = dataset["meta"]
    print(f"decisions={meta['source_decisions']} samples={meta['samples']} "
          f"excluded_lethal_rows={meta['excluded_lethal_rows']} "
          f"skipped_without_transformer_fields={meta['skipped_without_transformer_fields']}")
    print(f"role_counts={json.dumps(meta['role_counts'])} "
          f"enemy_labels={meta['enemy_label_valid']} candidate_labels={meta['candidate_label_valid']}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
