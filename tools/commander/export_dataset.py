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

FEATURE_SCHEMA_V3 = "commander_nn2_v3"
FEATURE_SCHEMA_V4 = "commander_nn2_v4"
FEATURE_SCHEMA_V5 = "commander_nn2_v5"
FEATURE_SCHEMA_V6 = "commander_nn2_v6"
FEATURE_SCHEMA_V5_UNITVEC = "commander_nn2_v5_unitvec"
FEATURE_SCHEMA = FEATURE_SCHEMA_V6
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
    "target_unit_x",
    "target_unit_z",
    "target_dist",
    "squad_slot",
    "squad_slot_sin",
    "squad_slot_cos",
]
FEATURE_COUNT = len(FEATURE_NAMES)
HISTORY_FEATURE_NAMES = [
    "prev_role_engage",
    "prev_role_engage_ranged",
    "prev_role_retreat",
    "prev_role_rally",
    "prev_role_defend",
    "prev_role_guard",
    "prev_role_heal",
    "prev_role_move",
    "ticks_since_role_change",
    "prev_dest_offset_x",
    "prev_dest_offset_z",
    "hp_delta_since_last_decision",
    "damage_dealt_since_last_decision",
    "damage_taken_since_last_decision",
    "enemy_count_delta",
    "previous_target_distance",
]
HISTORY_FEATURE_COUNT = len(HISTORY_FEATURE_NAMES)
V4_FEATURE_NAMES = FEATURE_NAMES + HISTORY_FEATURE_NAMES
V4_FEATURE_COUNT = len(V4_FEATURE_NAMES)
RISK_FEATURE_NAMES = [
    "enemy_melee_damage",
    "enemy_attack_damage",
    "enemy_observed_mean_damage",
    "enemy_observed_max_damage",
    "current_approach_risk",
    "current_lethal_risk",
    "best_min_approach_risk",
    "any_reachable_safe_cell",
]
RISK_FEATURE_COUNT = len(RISK_FEATURE_NAMES)
V5_FEATURE_NAMES = V4_FEATURE_NAMES + RISK_FEATURE_NAMES
V5_FEATURE_COUNT = len(V5_FEATURE_NAMES)
OUTCOME_FEATURE_NAMES = [
    "last_episode_result_vs_enemy_type",
    "last_episode_maid_deaths",
    "recent_max_damage_taken_per_hit",
    "episodes_vs_enemy_type",
]
OUTCOME_FEATURE_COUNT = len(OUTCOME_FEATURE_NAMES)
V6_FEATURE_NAMES = V5_FEATURE_NAMES + OUTCOME_FEATURE_NAMES
V6_FEATURE_COUNT = len(V6_FEATURE_NAMES)
UNITVEC_EXTRA_NAMES = ["target_dist_inv", "target_dist_log"]
V5_UNITVEC_FEATURE_NAMES = V5_FEATURE_NAMES + UNITVEC_EXTRA_NAMES
V5_UNITVEC_FEATURE_COUNT = len(V5_UNITVEC_FEATURE_NAMES)
DAMAGE_SCALE = 24.0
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


def clamp_signed(value, limit=1.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value) or value <= -limit:
        return -limit
    if value >= limit:
        return limit
    return value


def _number(value, default=0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


class _MaidHistory:
    """Previous-decision state reconstructed per maid in decision order."""

    __slots__ = (
        "has_previous", "last_role", "role_changed_tick",
        "previous_position", "previous_destination",
        "previous_health", "previous_max_health",
        "previous_enemy_count", "previous_target_distance",
    )

    def __init__(self):
        self.has_previous = False
        self.last_role = None
        self.role_changed_tick = 0.0
        self.previous_position = None
        self.previous_destination = None
        self.previous_health = 0.0
        self.previous_max_health = 20.0
        self.previous_enemy_count = 0
        self.previous_target_distance = 1.0


def _enemy_count(record: dict) -> int:
    enemy_count = record.get("enemies")
    if enemy_count is None:
        enemy_count = len(record.get("enemyFeatures") or [])
    try:
        return int(enemy_count)
    except (TypeError, ValueError):
        return 0


def _history_damage(maid: dict, key: str) -> float:
    history = maid.get("history")
    if isinstance(history, dict) and key in history:
        return max(0.0, _number(history.get(key), 0.0))
    return max(0.0, _number(maid.get(key), 0.0))


def compute_history_features(state, record: dict, maid: dict,
                             base_features=None) -> list[float]:
    """Compute the 16-value v4 previous-decision block.

    Everything except the raw between-decision damage event counters is
    reconstructed from the trajectory entries themselves (previous role,
    role-change tick, destination, health, enemy count, previous target
    distance); damage counters are read from the recorded history snapshot.
    """
    values = [0.0] * HISTORY_FEATURE_COUNT
    if state is None or not state.has_previous:
        values[8] = 1.0
        values[9] = 0.5
        values[10] = 0.5
        values[11] = 0.5
        values[12] = 0.0
        values[13] = 0.0
        values[14] = 0.5
        values[15] = 1.0
        return values

    if state.last_role in CANONICAL_ROLES:
        values[CANONICAL_ROLES.index(state.last_role)] = 1.0

    tick = _number(record.get("tick"), state.role_changed_tick)
    ticks_since = max(0.0, min(200.0, tick - state.role_changed_tick))
    values[8] = clamp01(ticks_since / 200.0)

    dx = 0.0
    dz = 0.0
    if state.previous_position is not None and state.previous_destination is not None:
        dx = state.previous_destination[0] - state.previous_position[0]
        dz = state.previous_destination[2] - state.previous_position[2]
    values[9] = clamp01(0.5 + 0.5 * clamp_signed(dx / 16.0))
    values[10] = clamp01(0.5 + 0.5 * clamp_signed(dz / 16.0))

    health = _number(maid.get("health"), 0.0)
    max_health = max(1.0, _number(maid.get("maxHealth"), 20.0))
    hp_delta = (health - state.previous_health) / max(1.0, state.previous_max_health)
    values[11] = clamp01(0.5 + 0.5 * clamp_signed(hp_delta))

    dealt = _history_damage(maid, "damageDealtSinceLastDecision")
    taken = _history_damage(maid, "damageTakenSinceLastDecision")
    values[12] = clamp01(dealt / DAMAGE_SCALE)
    values[13] = clamp01(taken / DAMAGE_SCALE)

    enemy_delta = _enemy_count(record) - state.previous_enemy_count
    values[14] = clamp01(0.5 + 0.5 * clamp_signed(enemy_delta / 8.0))

    previous_target = state.previous_target_distance
    if previous_target is None and base_features is not None and len(base_features) > 81:
        previous_target = base_features[81]
    values[15] = clamp01(previous_target)
    return values


def _update_history_state(state, record: dict, maid: dict,
                          base_features=None) -> _MaidHistory:
    if state is None:
        state = _MaidHistory()
    role = maid.get("role")
    tick = _number(record.get("tick"), state.role_changed_tick)
    if state.has_previous:
        if role != state.last_role:
            state.role_changed_tick = tick
    else:
        state.role_changed_tick = tick
    state.has_previous = True
    state.last_role = role

    pos = maid.get("pos")
    if isinstance(pos, (list, tuple)) and len(pos) >= 3:
        try:
            state.previous_position = (float(pos[0]), float(pos[1]), float(pos[2]))
        except (TypeError, ValueError):
            state.previous_position = None
    else:
        state.previous_position = None

    dest = maid.get("dest")
    if isinstance(dest, (list, tuple)) and len(dest) >= 3:
        try:
            state.previous_destination = (float(dest[0]), float(dest[1]), float(dest[2]))
        except (TypeError, ValueError):
            state.previous_destination = None
    else:
        state.previous_destination = None

    state.previous_health = _number(maid.get("health"), 0.0)
    state.previous_max_health = max(1.0, _number(maid.get("maxHealth"), 20.0))
    state.previous_enemy_count = _enemy_count(record)
    if base_features is not None and len(base_features) > 81:
        state.previous_target_distance = clamp01(base_features[81])
    else:
        state.previous_target_distance = 1.0
    return state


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


def build_risk_features(record: dict, maid: dict) -> list[float]:
    """Replicate CommanderNn2Features.buildRiskFeatures from one trajectory record."""
    precomputed = maid.get("nn2RiskFeatures")
    if isinstance(precomputed, list) and len(precomputed) >= RISK_FEATURE_COUNT:
        return [clamp01(v) for v in precomputed[:RISK_FEATURE_COUNT]]
    out = [0.0] * RISK_FEATURE_COUNT
    target = _target_enemy(record.get("enemyFeatures") or [], record.get("target"))
    if target is not None:
        out[0] = clamp01(max(0.0, _number(target.get("meleeDamage"), 0.0)) / 200.0)
        out[1] = clamp01(max(0.0, _number(target.get("attackDamage"), 0.0)) / 200.0)
        out[2] = clamp01(max(0.0, _number(target.get("observedMeanDamage"), 0.0)) / 200.0)
        out[3] = clamp01(max(0.0, _number(target.get("observedMaxDamage"), 0.0)) / 200.0)
    candidates = maid.get("candidates") or []
    current = _nearest_candidate(maid, candidates)
    if current is not None:
        out[4] = clamp01(max(0.0, _number(current.get("approachRisk"), 0.0)) / 200.0)
        out[5] = 1.0 if current.get("lethalRisk") else 0.0
    reachable = [c for c in candidates if c.get("reachable", True)]
    pool = reachable if reachable else candidates
    if pool:
        min_risk = 1.0
        any_safe = False
        for candidate in pool:
            min_risk = min(min_risk, clamp01(
                max(0.0, _number(candidate.get("approachRisk"), 0.0)) / 200.0))
            if not candidate.get("lethalRisk"):
                any_safe = True
        out[6] = clamp01(min_risk)
        out[7] = 1.0 if any_safe else 0.0
    return out


def build_outcome_features(record: dict, maid: dict) -> list[float]:
    """Replicate CommanderNn2Outcome.snapshot from one trajectory record.

    New trajectory rows carry the Java-computed four-value array directly in
    ``nn2OutcomeFeatures``. Rows with only the raw ``outcomeContext`` object are
    converted with the same normalization; legacy rows use neutral defaults.
    """
    precomputed = maid.get("nn2OutcomeFeatures")
    if isinstance(precomputed, list) and len(precomputed) >= OUTCOME_FEATURE_COUNT:
        return [clamp01(v) for v in precomputed[:OUTCOME_FEATURE_COUNT]]
    context = maid.get("outcomeContext")
    if not isinstance(context, dict):
        return [0.5, 0.0, 0.0, 0.0]
    result = context.get("lastEpisodeResult")
    if result == "win":
        result_scalar = 1.0
    elif result == "loss":
        result_scalar = 0.0
    else:
        result_scalar = 0.5
    deaths = max(0.0, _number(context.get("lastEpisodeMaidDeaths"), 0.0))
    recent_max = max(0.0, _number(context.get("recentMaxDamageTakenPerHit"), 0.0))
    episodes = max(0.0, _number(context.get("episodesVsEnemyType"), 0.0))
    return [
        clamp01(result_scalar),
        clamp01(deaths / 3.0),
        clamp01(recent_max / 200.0),
        clamp01(episodes / 32.0),
    ]


def _base_features(record: dict, maid: dict) -> list[float]:
    precomputed = maid.get("nn2Features")
    if isinstance(precomputed, list) and len(precomputed) == FEATURE_COUNT:
        return [clamp01(v) for v in precomputed]
    if isinstance(precomputed, list) and len(precomputed) == 82:
        # v2 rows predate the squad slot block; append it.
        return [clamp01(v) for v in precomputed] + build_slot_features(record, maid)
    return build_features(record, maid)


LETHAL_MELEE_ENEMY_TYPES = frozenset({
    "resurrecttf:t_s_ftank",
    "resurrecttf:t_s_fkinzhal",
    "resurrecttf:tank1",
    "resurrecttf:tank2",
})


def is_lethal_melee_record(record: dict, min_melee_damage: float = 100.0) -> bool:
    """True when any observed enemy is a lethal-melee matchup.

    Matches the explicitly named tank-family entity types and any enemy whose
    effective ``meleeDamage`` (or, for legacy rows, ``attackDamage``) reaches
    ``min_melee_damage``. A non-positive threshold disables the filter.
    """
    if min_melee_damage is None or min_melee_damage <= 0.0:
        return False
    for enemy in record.get("enemyFeatures") or []:
        if str(enemy.get("type", "")) in LETHAL_MELEE_ENEMY_TYPES:
            return True
        damage = max(_number(enemy.get("meleeDamage"), 0.0),
                     _number(enemy.get("attackDamage"), 0.0))
        if damage >= min_melee_damage:
            return True
    return False


def unitvec_transform(record: dict, maid: dict, base_features: list[float]):
    """案2: replace base[79]/[80] with the horizontal direction unit vector
    recomputed from raw positions, and return the appended distance
    transforms [1/(1+d), log(1+d)/log(33)] with exact 3D d. Mirrors
    CommanderNn2Features.build/buildUnitVecExtra. The no-target sentinel
    (0.5, 0.5, target_dist=1) keeps d=32 sentinel values."""
    sentinel = (len(base_features) > 81 and base_features[79] == 0.5
                and base_features[80] == 0.5 and base_features[81] == 1.0)
    pos = maid.get("pos") or [0.0, 0.0, 0.0]
    target = None
    enemies = record.get("enemyFeatures") or []
    target_uuid = record.get("target")
    for enemy in enemies:
        if target_uuid is not None and enemy.get("uuid") == target_uuid:
            target = enemy
            break
    if target is None and enemies and not sentinel:
        def _dist2(enemy):
            ep = enemy.get("pos") or [0.0, 0.0, 0.0]
            return sum((float(ep[i]) - float(pos[i])) ** 2 for i in range(3))
        target = min(enemies, key=_dist2)
    if sentinel or target is None or not target.get("pos"):
        return [1.0 / 33.0, 1.0]
    ep = target["pos"]
    dx = float(ep[0]) - float(pos[0])
    dy = float(ep[1]) - float(pos[1])
    dz = float(ep[2]) - float(pos[2])
    horizontal = math.sqrt(dx * dx + dz * dz)
    if horizontal > 1.0e-9:
        base_features[79] = clamp01(0.5 + 0.5 * dx / horizontal)
        base_features[80] = clamp01(0.5 + 0.5 * dz / horizontal)
    else:
        base_features[79] = 0.5
        base_features[80] = 0.5
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    return [1.0 / (1.0 + d), clamp01(math.log1p(d) / math.log(33.0))]


def export_dataset(trajectory_path: Path, schema: str = FEATURE_SCHEMA_V6,
                   exclude_min_melee_damage: float = 0.0):
    if schema not in (FEATURE_SCHEMA_V3, FEATURE_SCHEMA_V4, FEATURE_SCHEMA_V5,
                      FEATURE_SCHEMA_V6, FEATURE_SCHEMA_V5_UNITVEC):
        raise ValueError(f"unsupported schema: {schema}")
    use_history = schema in (FEATURE_SCHEMA_V4, FEATURE_SCHEMA_V5, FEATURE_SCHEMA_V6,
                             FEATURE_SCHEMA_V5_UNITVEC)
    use_risk = schema in (FEATURE_SCHEMA_V5, FEATURE_SCHEMA_V6,
                          FEATURE_SCHEMA_V5_UNITVEC)
    use_unitvec = schema == FEATURE_SCHEMA_V5_UNITVEC
    use_outcome = schema == FEATURE_SCHEMA_V6
    role_counts = Counter()
    skipped_no_materials = 0
    excluded_lethal_rows = 0
    samples = []
    total_rows = 0
    history_states = {}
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
            if is_lethal_melee_record(record, exclude_min_melee_damage):
                excluded_lethal_rows += 1
                continue
            for maid in record.get("maids", []):
                role = maid.get("role")
                if role not in CANONICAL_ROLES:
                    continue
                maid_id = maid.get("uuid")
                has_materials = "mask" in maid and "candidates" in maid
                base_features = _base_features(record, maid) if has_materials else None
                state = history_states.get(maid_id) if use_history else None
                history_features = (compute_history_features(state, record, maid, base_features)
                                    if use_history else None)
                if not has_materials:
                    skipped_no_materials += 1
                else:
                    features = list(base_features)
                    unitvec_extra = (unitvec_transform(record, maid, features)
                                     if use_unitvec else None)
                    if use_history:
                        features.extend(history_features)
                    if use_risk:
                        features.extend(build_risk_features(record, maid))
                    if use_unitvec:
                        features.extend(unitvec_extra)
                    if use_outcome:
                        features.extend(build_outcome_features(record, maid))
                    dx, dz, use_dest = destination_label(record, maid, role)
                    samples.append({
                        "features": features,
                        "role": role,
                        "dest_offset": [dx, dz],
                        "use_destination": use_dest,
                    })
                    role_counts[role] += 1
                if use_history and maid_id is not None:
                    history_states[maid_id] = _update_history_state(
                        state, record, maid, base_features)
    present_roles = [role for role in CANONICAL_ROLES if role_counts.get(role, 0) > 0]
    if use_unitvec:
        feature_names = V5_UNITVEC_FEATURE_NAMES
    elif use_outcome:
        feature_names = V6_FEATURE_NAMES
    elif use_risk:
        feature_names = V5_FEATURE_NAMES
    elif use_history:
        feature_names = V4_FEATURE_NAMES
    else:
        feature_names = FEATURE_NAMES
    return {
        "schema": schema,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "outcome_feature_names": OUTCOME_FEATURE_NAMES if use_outcome else [],
        "roles": present_roles,
        "role_distribution": {role: role_counts[role] for role in present_roles},
        "source": str(trajectory_path),
        "source_decisions": total_rows,
        "excluded_lethal_rows": excluded_lethal_rows,
        "exclude_min_melee_damage": exclude_min_melee_damage,
        "skipped_without_materials": skipped_no_materials,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description="Export NN commander v2 dataset")
    parser.add_argument("--trajectory", default="run/commander_trajectory.jsonl")
    parser.add_argument("--output", default="run/commander_nn2_v6_dataset.json")
    parser.add_argument("--schema", choices=[FEATURE_SCHEMA_V3, FEATURE_SCHEMA_V4,
                                             FEATURE_SCHEMA_V5, FEATURE_SCHEMA_V6,
                                             FEATURE_SCHEMA_V5_UNITVEC],
                        default=FEATURE_SCHEMA_V6)
    parser.add_argument("--exclude-min-melee-damage", type=float, default=0.0,
                        help="skip trajectory decisions against enemies with effective melee damage >= this value "
                             "(also always skips resurrecttf tank-family types; 0 disables filtering)")
    args = parser.parse_args()
    dataset = export_dataset(Path(args.trajectory), args.schema,
                             args.exclude_min_melee_damage)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")
    print(f"decisions={dataset['source_decisions']} samples={len(dataset['samples'])} "
          f"excluded_lethal_rows={dataset['excluded_lethal_rows']} "
          f"skipped_without_materials={dataset['skipped_without_materials']}")
    print(f"feature_count={dataset['feature_count']} schema={dataset['schema']}")
    print("roles_present=" + json.dumps(dataset["role_distribution"], ensure_ascii=False))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
