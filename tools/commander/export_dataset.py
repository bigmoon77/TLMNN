"""Export the NN commander v2 training dataset from commander_trajectory.jsonl.

Each sample is one arena maid decision entry carrying judgment materials
(mask + candidate cells) and produces:
  - the fixed 85-value feature vector documented in
    CommanderNn2Features.java (schema commander_nn2_v3),
  - the teacher role label,
  - the destination offset from the maid's position, normalized by 16 blocks.

New trajectory records written by RuleCommander carry the Java-computed
`nn2Features` array directly, so training export and inference share the exact
same builder. Legacy rows without a current-length array fall back to the
same v1 judgment block plus neutral defaults for unavailable v2 status
fields (implemented here in Python).

Usage:
  py tools/commander/export_dataset.py \
      --trajectory run/commander_trajectory.jsonl \
      --output run/commander_nn2_dataset.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

FEATURE_SCHEMA = "commander_nn2_v3"
FEATURE_NAMES = [
    "health_ratio",
    "mask_melee",
    "mask_ranged",
    "mask_defend",
    "mask_heal",
    "mask_guard",
    "current_ranged_exposure",
    "current_melee_threat",
    "best_min_exposure",
    "best_max_escape",
    "best_ally_line_distance",
    "enemy_count",
    "nearest_enemy_dist",
    "enemy_ranged_present",
    "enemy_weapon_normal",
    "enemy_weapon_beam",
    "team_size",
    "team_mean_health",
    "team_melee_fraction",
    "team_ranged_fraction",
    "own_rel_x",
    "own_rel_z",
    "health_abs",
    "armor_value",
    "armor_toughness",
    "weapon_melee",
    "weapon_normal",
    "weapon_beam",
    "weapon_spread",
    "weapon_area",
    "weapon_bow",
    "damage_class_normal",
    "damage_class_beam",
    "damage_class_explosive",
    "damage_class_other",
    "shield_held",
    "bandage_count",
    "food_count",
    "beam_ammo_count",
    "normal_ammo_count",
    "burning_present",
    "burning_duration",
    "poison_present",
    "poison_duration",
    "wither_present",
    "wither_duration",
    "slowness_present",
    "slowness_duration",
    "speed_present",
    "speed_duration",
    "regen_present",
    "regen_duration",
    "absorption_present",
    "absorption_duration",
    "weakness_present",
    "weakness_duration",
    "strength_present",
    "strength_duration",
    "on_ground",
    "in_water",
    "falling",
    "sprinting",
    "blocking",
    "order_role_engage",
    "order_role_engage_ranged",
    "order_role_retreat",
    "order_role_rally",
    "order_role_defend",
    "order_role_guard",
    "order_role_heal",
    "order_remaining_ticks",
    "time_since_damage",
    "nearest_ally_dist",
    "ally_count_alive",
    "enemy_count_alive",
    "targeted_by_enemy",
    "targeted_by_enemy_count",
    "nearest_enemy_height_diff",
    "target_height_diff",
    "target_rel_x",
    "target_rel_z",
    "target_dist",
    "squad_slot",
    "squad_slot_sin",
    "squad_slot_cos",
]
FEATURE_COUNT = len(FEATURE_NAMES)
CANONICAL_ROLES = [
    "engage",
    "engage-ranged",
    "retreat",
    "rally",
    "defend",
    "guard",
    "heal",
    "move",
]


def clamp01(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _health_ratio(maid: dict) -> float:
    max_health = maid.get("maxHealth")
    try:
        max_health = float(max_health)
    except (TypeError, ValueError):
        max_health = 20.0  # legacy trajectory rows have no maxHealth
    if not math.isfinite(max_health) or max_health <= 0.0:
        max_health = 20.0
    return clamp01(float(maid.get("health", 0.0)) / max(1.0, max_health))


def _nearest_candidate(maid: dict, candidates: list[dict]):
    if not candidates:
        return None
    pos = maid.get("pos") or [0.0, 0.0, 0.0]
    best = None
    best_dist = float("inf")
    for candidate in candidates:
        cell = candidate.get("cell") or [0.0, 0.0]
        try:
            dx = float(cell[0]) - float(pos[0])
            dz = float(cell[1]) - float(pos[2])
        except (TypeError, ValueError, IndexError):
            continue
        dist = dx * dx + dz * dz
        if dist < best_dist:
            best_dist = dist
            best = candidate
    return best


def _target_enemy(enemy_features: list[dict], target_uuid):
    if not enemy_features:
        return None
    if target_uuid:
        for enemy in enemy_features:
            if enemy.get("uuid") == target_uuid:
                return enemy
    best = None
    best_dist = float("inf")
    for enemy in enemy_features:
        try:
            dist = float(enemy.get("distSquadCentroid", float("inf")))
        except (TypeError, ValueError):
            dist = float("inf")
        if not math.isfinite(dist):
            dist = float("inf")
        if dist < best_dist:
            best_dist = dist
            best = enemy
    return best


def _normalize_damage(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value) or value < 0.0:
        return 0.0
    return clamp01(value / 24.0)


def build_features(record: dict, maid: dict) -> list[float]:
    """Replicate CommanderNn2Features.build from one trajectory record."""
    out = [0.0] * FEATURE_COUNT
    values = out
    values[0] = _health_ratio(maid)

    mask = maid.get("mask") or {}
    values[1] = 1.0 if mask.get("melee") else 0.0
    values[2] = 1.0 if mask.get("ranged") else 0.0
    values[3] = 1.0 if mask.get("defend") else 0.0
    values[4] = 1.0 if mask.get("heal") else 0.0
    values[5] = 1.0 if mask.get("guard") else 0.0

    candidates = maid.get("candidates") or []
    current = _nearest_candidate(maid, candidates)
    if current is not None:
        values[6] = clamp01(current.get("rangedExposure", 0.0))
        melee_threat = current.get("meleeThreat", -1.0)
        try:
            melee_threat = float(melee_threat)
        except (TypeError, ValueError):
            melee_threat = -1.0
        values[7] = 0.0 if melee_threat < 0.0 else clamp01(1.0 - melee_threat / 32.0)

    reachable = [c for c in candidates if c.get("reachable", True)]
    pool = reachable if reachable else candidates
    if pool:
        min_exposure = 1.0
        max_escape = 0.0
        has_ally_line = False
        max_ally_line = 0.0
        for candidate in pool:
            min_exposure = min(min_exposure, clamp01(candidate.get("rangedExposure", 0.0)))
            if candidate.get("escapeExists"):
                try:
                    escape_time = max(0.0, float(candidate.get("escapeTime", 0.0)))
                except (TypeError, ValueError):
                    escape_time = 0.0
                try:
                    escape_exposure = max(0.0, float(candidate.get("escapeExposure", 0.0)))
                except (TypeError, ValueError):
                    escape_exposure = 0.0
                score = 1.0 / (1.0 + escape_time / 40.0 + escape_exposure / 10.0)
                max_escape = max(max_escape, clamp01(score))
            try:
                ally_line = float(candidate.get("allyLineDistance", -1.0))
            except (TypeError, ValueError):
                ally_line = -1.0
            if ally_line >= 0.0:
                has_ally_line = True
                max_ally_line = max(max_ally_line, clamp01(ally_line / 32.0))
        values[8] = clamp01(min_exposure)
        values[9] = clamp01(max_escape)
        values[10] = clamp01(max_ally_line) if has_ally_line else 1.0
    else:
        values[8] = 0.0
        values[9] = 0.0
        values[10] = 1.0

    enemy_features = record.get("enemyFeatures") or []
    enemy_count = record.get("enemies")
    if enemy_count is None:
        enemy_count = len(enemy_features)
    values[11] = clamp01(float(enemy_count) / 8.0)

    if current is not None and float(current.get("distEnemy", -1.0)) >= 0.0:
        values[12] = clamp01(float(current.get("distEnemy", 0.0)) / 32.0)
    elif enemy_features:
        # Legacy approximation when no candidate cell is recorded: nearest
        # enemy distance to the squad centroid instead of to the maid.
        nearest = min(
            (float(e.get("distSquadCentroid", 0.0)) for e in enemy_features),
            default=0.0,
        )
        values[12] = clamp01(nearest / 32.0)

    values[13] = 1.0 if any(bool(e.get("ranged")) for e in enemy_features) else 0.0

    target = _target_enemy(enemy_features, record.get("target"))
    if target is not None:
        weapon_damage = target.get("weaponClassDamage") or {}
        values[14] = _normalize_damage(weapon_damage.get("normal"))
        values[15] = _normalize_damage(weapon_damage.get("beam"))

    maids = record.get("maids") or [maid]
    squad_size = max(1, len(maids))
    centroid = record.get("centroid")
    if not (isinstance(centroid, list) and len(centroid) >= 3):
        positions = [m.get("pos") or [0.0, 0.0, 0.0] for m in maids]
        centroid = [
            sum(float(p[0]) for p in positions) / squad_size,
            sum(float(p[1]) for p in positions) / squad_size,
            sum(float(p[2]) for p in positions) / squad_size,
        ]
    health_sum = 0.0
    melee_count = 0
    ranged_count = 0
    for member in maids:
        health_sum += _health_ratio(member)
        member_mask = member.get("mask") or {}
        if member_mask.get("melee"):
            melee_count += 1
        if member_mask.get("ranged"):
            ranged_count += 1
    values[16] = clamp01(squad_size / 8.0)
    values[17] = clamp01(health_sum / squad_size)
    values[18] = clamp01(melee_count / squad_size)
    values[19] = clamp01(ranged_count / squad_size)
    pos = maid.get("pos") or [0.0, 0.0, 0.0]
    values[20] = clamp01(0.5 + (float(pos[0]) - float(centroid[0])) / 64.0)
    values[21] = clamp01(0.5 + (float(pos[2]) - float(centroid[2])) / 64.0)

    # ---- v2 maid status block. Legacy rows without recorded raw status keep
    # neutral defaults; new trajectory records store the Java-computed
    # nn2Features array directly and bypass this fallback. ----
    try:
        health = float(maid.get("health", 0.0))
    except (TypeError, ValueError):
        health = 0.0
    values[22] = clamp01(health / 40.0)
    values[23] = clamp01(float(maid.get("armorValue", 0.0) or 0.0) / 30.0)
    values[24] = clamp01(float(maid.get("armorToughness", 0.0) or 0.0) / 20.0)
    for category_index, category in enumerate(
            ("melee", "normal", "beam", "spread", "area", "bow")):
        if maid.get("weaponCategory") == category:
            values[25 + category_index] = 1.0
    for class_index, damage_class in enumerate(("normal", "beam", "explosive", "other")):
        if maid.get("damageClass") == damage_class:
            values[31 + class_index] = 1.0
    values[35] = 1.0 if maid.get("shieldHeld") else 0.0
    values[36] = clamp01(float(maid.get("bandageCount", 0) or 0) / 16.0)
    values[37] = clamp01(float(maid.get("foodCount", 0) or 0) / 16.0)
    values[38] = clamp01(float(maid.get("beamAmmoCount", 0) or 0) / 128.0)
    values[39] = clamp01(float(maid.get("normalAmmoCount", 0) or 0) / 128.0)
    effects = maid.get("statusEffects") or {}
    effect_order = (
        ("burning", 40, 200.0),
        ("poison", 42, 600.0),
        ("wither", 44, 600.0),
        ("slowness", 46, 600.0),
        ("speed", 48, 600.0),
        ("regen", 50, 600.0),
        ("absorption", 52, 600.0),
        ("weakness", 54, 600.0),
        ("strength", 56, 600.0),
    )
    for name, index, duration_scale in effect_order:
        entry = effects.get(name)
        if isinstance(entry, dict):
            present = bool(entry.get("present"))
            duration = float(entry.get("durationTicks", entry.get("duration", 0)) or 0)
        else:
            present = bool(entry)
            duration = float(entry or 0)
        values[index] = 1.0 if present else 0.0
        values[index + 1] = clamp01(max(0.0, duration) / duration_scale) if present else 0.0
    values[58] = 1.0 if maid.get("onGround") else 0.0
    values[59] = 1.0 if maid.get("inWater") else 0.0
    values[60] = 1.0 if maid.get("falling") else 0.0
    values[61] = 1.0 if maid.get("sprinting") else 0.0
    values[62] = 1.0 if maid.get("blocking") else 0.0
    order_role = maid.get("orderRole")
    order_roles = ("engage", "engage-ranged", "retreat", "rally", "defend", "guard", "heal")
    if order_role in order_roles:
        values[63 + order_roles.index(order_role)] = 1.0
    values[70] = clamp01(float(maid.get("orderRemainingTicks", 0) or 0) / 200.0)
    values[71] = clamp01(float(maid.get("timeSinceDamage", 200) or 200) / 200.0)
    nearest_ally = None
    ally_count = 0
    for member in maids:
        if member is maid or member.get("uuid") == maid.get("uuid"):
            continue
        member_pos = member.get("pos") or [0.0, 0.0, 0.0]
        try:
            dx = float(member_pos[0]) - float(pos[0])
            dy = float(member_pos[1]) - float(pos[1])
            dz = float(member_pos[2]) - float(pos[2])
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        except (TypeError, ValueError, IndexError):
            continue
        ally_count += 1
        nearest_ally = dist if nearest_ally is None else min(nearest_ally, dist)
    values[72] = clamp01(nearest_ally / 32.0) if nearest_ally is not None else 1.0
    values[73] = clamp01(ally_count / 8.0)
    values[74] = clamp01(float(enemy_count) / 8.0)
    targeted = int(maid.get("targetedByEnemyCount", 0) or 0)
    values[75] = 1.0 if targeted > 0 else 0.0
    values[76] = clamp01(targeted / 8.0)
    values[77] = clamp01(float(maid.get("nearestEnemyHeightDiff", 0.0) or 0.0) + 0.5)
    values[78] = clamp01(float(maid.get("targetHeightDiff", 0.0) or 0.0) + 0.5)
    values[79] = clamp01(float(maid.get("targetRelX", 0.0) or 0.0) + 0.5)
    values[80] = clamp01(float(maid.get("targetRelZ", 0.0) or 0.0) + 0.5)
    if target is not None and "targetDist" in maid:
        values[81] = clamp01(float(maid.get("targetDist", 0.0) or 0.0) / 32.0)
    else:
        values[81] = 1.0 if target is not None else 0.0
    # ---- v3 squad slot / ring angle block (same order as Java) ----
    ordered = sorted(maids, key=lambda member: str(member.get("uuid", "")))
    slot = 0
    maid_uuid = maid.get("uuid")
    for index, member in enumerate(ordered):
        if member is maid or (maid_uuid is not None and member.get("uuid") == maid_uuid):
            slot = index
            break
    slot_squad_size = max(1, len(ordered))
    angle = 2.0 * math.pi * slot / slot_squad_size
    values[82] = clamp01(slot / float(slot_squad_size))
    values[83] = clamp01(0.5 + 0.5 * math.sin(angle))
    values[84] = clamp01(0.5 + 0.5 * math.cos(angle))
    return out


def build_slot_features(record: dict, maid: dict) -> list[float]:
    """Return the v3 squad slot block for a maid from a legacy record."""
    maids = record.get("maids") or [maid]
    ordered = sorted(maids, key=lambda member: str(member.get("uuid", "")))
    slot = 0
    maid_uuid = maid.get("uuid")
    for index, member in enumerate(ordered):
        if member is maid or (maid_uuid is not None and member.get("uuid") == maid_uuid):
            slot = index
            break
    size = max(1, len(ordered))
    angle = 2.0 * math.pi * slot / size
    return [clamp01(slot / float(size)),
            clamp01(0.5 + 0.5 * math.sin(angle)),
            clamp01(0.5 + 0.5 * math.cos(angle))]


def destination_label(record: dict, maid: dict, role: str):
    """Return (offset_x, offset_z, use_for_regression) relative to the maid."""
    dest = maid.get("dest")
    pos = maid.get("pos") or [0.0, 0.0, 0.0]
    if dest is None:
        # ATTACK orders carry no destination; rally HOLD means stay (zero offset).
        return 0.0, 0.0, role == "rally"
    try:
        dx = (float(dest[0]) - float(pos[0])) / 16.0
        dz = (float(dest[2]) - float(pos[2])) / 16.0
    except (TypeError, ValueError, IndexError):
        return 0.0, 0.0, False
    if not (math.isfinite(dx) and math.isfinite(dz)):
        return 0.0, 0.0, False
    return dx, dz, True


def export_dataset(trajectory_path: Path):
    role_counts = Counter()
    skipped_no_materials = 0
    samples = []
    total_rows = 0
    with trajectory_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            total_rows += 1
            for maid in record.get("maids", []):
                if "mask" not in maid or "candidates" not in maid:
                    skipped_no_materials += 1
                    continue
                role = maid.get("role")
                if role not in CANONICAL_ROLES:
                    continue
                precomputed = maid.get("nn2Features")
                if isinstance(precomputed, list) and len(precomputed) == FEATURE_COUNT:
                    features = [clamp01(v) for v in precomputed]
                elif isinstance(precomputed, list) and len(precomputed) == 82:
                    # v2 rows predate the squad slot block; append it.
                    features = [clamp01(v) for v in precomputed] + build_slot_features(record, maid)
                else:
                    features = build_features(record, maid)
                dx, dz, use_dest = destination_label(record, maid, role)
                samples.append({
                    "features": features,
                    "role": role,
                    "dest_offset": [dx, dz],
                    "use_destination": use_dest,
                })
                role_counts[role] += 1
    present_roles = [role for role in CANONICAL_ROLES if role_counts.get(role, 0) > 0]
    return {
        "schema": FEATURE_SCHEMA,
        "feature_count": FEATURE_COUNT,
        "feature_names": FEATURE_NAMES,
        "roles": present_roles,
        "role_distribution": {role: role_counts[role] for role in present_roles},
        "source": str(trajectory_path),
        "source_decisions": total_rows,
        "skipped_without_materials": skipped_no_materials,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description="Export NN commander v2 dataset")
    parser.add_argument("--trajectory", default="run/commander_trajectory.jsonl")
    parser.add_argument("--output", default="run/commander_nn2_dataset.json")
    args = parser.parse_args()
    dataset = export_dataset(Path(args.trajectory))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
    print(f"decisions={dataset['source_decisions']} samples={len(dataset['samples'])} "
          f"skipped_without_materials={dataset['skipped_without_materials']}")
    print(f"feature_count={dataset['feature_count']} schema={dataset['schema']}")
    print("roles_present=" + json.dumps(dataset["role_distribution"], ensure_ascii=False))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
