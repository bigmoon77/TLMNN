"""Enemy strength tiers and 9-arena PPO curriculum bookkeeping.

The 33 non-boss ResurrectTF hostile entity kinds used by ``arena row`` are
grouped into four strength tiers from live max-health and observed per-hit
damage.  Each curriculum round composes nine parallel arenas:

* 6 from the current main tier,
* 2 from the challenge tier (tier+1),
* 1 from the refresh tier (tier-1).

Promotion requires the rolling window win rate >= 85% and the minimum
per-enemy arena win rate >= 75% on three consecutive greedy evaluations.
Demotion triggers below 55% rolling win rate.  A short cooldown prevents
immediate re-promotion after a tier change.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

STRENGTH_TIERS: list[list[str]] = [
    # Tier 0: basic / low-health mobs and mechs.
    [
        "resurrecttf:tm04",
        "resurrecttf:tm05",
        "resurrecttf:tm07",
        "resurrecttf:tm11",
        "resurrecttf:assalt_wolf",
        "resurrecttf:launcher_spider",
        "resurrecttf:meca_cannon",
        "resurrecttf:meca_fencer",
        "resurrecttf:meca_sword",
        "resurrecttf:takao",
        "resurrecttf:tm26b",
        "resurrecttf:tm26c",
    ],
    # Tier 1: standard (starting main tier for the tier-1 loadout PPO).
    [
        "resurrecttf:tm18",
        "resurrecttf:tm26a",
        "resurrecttf:tm45a",
        "resurrecttf:cheingirl",
        "resurrecttf:roflauncher",
        "resurrecttf:t_s_ffloat",
        "resurrecttf:heli",
        "resurrecttf:heli2",
    ],
    # Tier 2: veteran high-health armored/air units.
    [
        "resurrecttf:t_s_f1",
        "resurrecttf:t_s_f2",
        "resurrecttf:t_s_f3",
        "resurrecttf:t_s_fwada",
        "resurrecttf:t_s_ftake2",
        "resurrecttf:t_s_ftake3",
    ],
    # Tier 3: elite bosses-without-boss-bars (350 HP flyers and 300 HP tanks).
    [
        "resurrecttf:t_s_f_sky1",
        "resurrecttf:t_s_f_sky2",
        "resurrecttf:t_s_f_sky3",
        "resurrecttf:t_s_ftank",
        "resurrecttf:t_s_fkinzhal",
        "resurrecttf:tank1",
        "resurrecttf:tank2",
    ],
]

ALL_ENEMY_KINDS: list[str] = [name for tier in STRENGTH_TIERS for name in tier]
MIN_TIER = 0
MAX_TIER = len(STRENGTH_TIERS) - 1
INITIAL_MAIN_TIER = 1
MAIN_COUNT = 6
CHALLENGE_COUNT = 2
REFRESH_COUNT = 1
PROMOTION_WIN_RATE = 0.85
PROMOTION_MIN_ARENA_WIN_RATE = 0.75
PROMOTION_CONSECUTIVE_EVALS = 3
PROMOTION_COOLDOWN_EVALS = 2
DEMOTION_WIN_RATE = 0.55
DEMOTION_COOLDOWN_EVALS = 1
ROLLING_EVAL_WINDOW = 3


def tier_of(enemy: str) -> int:
    for index, tier in enumerate(STRENGTH_TIERS):
        if enemy in tier:
            return index
    raise KeyError(f"unknown enemy kind: {enemy}")


def _clamp_tier(tier: int) -> int:
    return max(MIN_TIER, min(MAX_TIER, int(tier)))


def _pick_rotated(pool: list[str], count: int, offset: int,
                  already: set[str]) -> list[str]:
    picked: list[str] = []
    n = len(pool)
    for step in range(n):
        if len(picked) >= count:
            break
        name = pool[(offset + step) % n]
        if name in already:
            continue
        picked.append(name)
        already.add(name)
    # If clamping made a neighbouring tier coincide with another slot, fill
    # from adjacent pools so the curriculum still requests nine distinct kinds
    # whenever possible.
    for tier_index in range(len(STRENGTH_TIERS)):
        if len(picked) >= count:
            break
        for name in STRENGTH_TIERS[tier_index]:
            if len(picked) >= count:
                break
            if name not in already:
                picked.append(name)
                already.add(name)
    return picked


def compose_curriculum(main_tier: int, round_index: int = 0) -> list[str]:
    """Return the 9 enemy kinds for one parallel collection round.

    ``round_index`` rotates through each tier's kinds deterministically so
    consecutive rounds cover different matchups while keeping the exact
    6 main / 2 challenge / 1 refresh composition.
    """
    main_tier = _clamp_tier(main_tier)
    challenge_tier = _clamp_tier(main_tier + 1)
    refresh_tier = _clamp_tier(main_tier - 1)
    chosen: list[str] = []
    used: set[str] = set()
    main_offset = (max(0, round_index) * MAIN_COUNT) % len(STRENGTH_TIERS[main_tier])
    chosen.extend(_pick_rotated(STRENGTH_TIERS[main_tier], MAIN_COUNT, main_offset, used))
    challenge_offset = (max(0, round_index) * CHALLENGE_COUNT) % len(
        STRENGTH_TIERS[challenge_tier])
    chosen.extend(_pick_rotated(STRENGTH_TIERS[challenge_tier],
                                CHALLENGE_COUNT, challenge_offset, used))
    refresh_offset = max(0, round_index) % len(STRENGTH_TIERS[refresh_tier])
    chosen.extend(_pick_rotated(STRENGTH_TIERS[refresh_tier],
                                REFRESH_COUNT, refresh_offset, used))
    return chosen[:MAIN_COUNT + CHALLENGE_COUNT + REFRESH_COUNT]


@dataclass
class CurriculumState:
    main_tier: int = INITIAL_MAIN_TIER
    cooldown_evals: int = 0
    consecutive_passed: int = 0
    rolling_history: list[dict[str, dict[str, int]]] = field(default_factory=list)
    evals: int = 0
    promotions: list[dict] = field(default_factory=list)
    demotions: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "main_tier": self.main_tier,
            "cooldown_evals": self.cooldown_evals,
            "consecutive_passed": self.consecutive_passed,
            "rolling_history": self.rolling_history,
            "evals": self.evals,
            "promotions": self.promotions,
            "demotions": self.demotions,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CurriculumState":
        return cls(
            main_tier=int(data.get("main_tier", INITIAL_MAIN_TIER)),
            cooldown_evals=int(data.get("cooldown_evals", 0)),
            consecutive_passed=int(data.get("consecutive_passed", 0)),
            rolling_history=list(data.get("rolling_history", [])),
            evals=int(data.get("evals", 0)),
            promotions=list(data.get("promotions", [])),
            demotions=list(data.get("demotions", [])),
        )


def _rolling_stats(history: list[dict[str, dict[str, int]]],
                   active_enemies: Iterable[str]) -> tuple[float, float, int]:
    active = list(active_enemies)
    totals = {e: [0, 0] for e in active}
    for snapshot in history:
        for enemy in active:
            if enemy not in snapshot:
                continue
            entry = snapshot.get(enemy) or {}
            totals[enemy][0] += int(entry.get("eps", 0))
            totals[enemy][1] += int(entry.get("wins", 0))
    total_eps = sum(v[0] for v in totals.values())
    total_wins = sum(v[1] for v in totals.values())
    overall = (total_wins / total_eps) if total_eps else 0.0
    min_arena = 1.0 if active else 0.0
    for enemy in active:
        eps, wins = totals[enemy]
        rate = (wins / eps) if eps > 0 else 0.0
        min_arena = min(min_arena, rate)
    return overall, min_arena, total_eps


def update_curriculum(state: CurriculumState,
                      eval_per_enemy: dict[str, dict[str, int]],
                      active_enemies: Iterable[str]) -> dict:
    """Feed one greedy evaluation's per-enemy results and update the tier.

    Returns a diagnostic event with the rolling metrics and action taken
    (``none``, ``promoted`` or ``demoted``).
    """
    active = list(active_enemies)
    state.evals += 1
    # Keep every enemy kind reported by the evaluation so rolling windows stay
    # valid when the nine active curriculum kinds rotate between rounds.
    snapshot: dict[str, dict[str, int]] = {}
    for enemy, entry in eval_per_enemy.items():
        entry = entry or {}
        snapshot[enemy] = {
            "eps": int(entry.get("eps", 0)),
            "wins": int(entry.get("wins", 0)),
        }
    state.rolling_history.append(snapshot)
    state.rolling_history = state.rolling_history[-ROLLING_EVAL_WINDOW:]
    overall, min_arena, total_eps = _rolling_stats(state.rolling_history, active)

    event = {
        "eval": state.evals,
        "main_tier": state.main_tier,
        "active_enemies": active,
        "rolling_win_rate": overall,
        "min_arena_win_rate": min_arena,
        "rolling_eps": total_eps,
        "action": "none",
    }

    if overall < DEMOTION_WIN_RATE and state.main_tier > MIN_TIER:
        state.main_tier -= 1
        state.cooldown_evals = DEMOTION_COOLDOWN_EVALS
        state.consecutive_passed = 0
        state.rolling_history = []
        state.demotions.append(dict(event, action="demoted", new_main_tier=state.main_tier))
        event["action"] = "demoted"
        event["new_main_tier"] = state.main_tier
        return event

    if state.cooldown_evals > 0:
        state.cooldown_evals -= 1
        state.consecutive_passed = 0
        event["cooldown_remaining"] = state.cooldown_evals
        return event

    passed = (overall >= PROMOTION_WIN_RATE
              and min_arena >= PROMOTION_MIN_ARENA_WIN_RATE)
    if passed:
        state.consecutive_passed += 1
    else:
        state.consecutive_passed = 0
    event["passed"] = passed
    event["consecutive_passed"] = state.consecutive_passed

    if passed and state.consecutive_passed >= PROMOTION_CONSECUTIVE_EVALS \
            and state.main_tier < MAX_TIER:
        state.main_tier += 1
        state.cooldown_evals = PROMOTION_COOLDOWN_EVALS
        state.consecutive_passed = 0
        state.rolling_history = []
        state.promotions.append(dict(event, action="promoted", new_main_tier=state.main_tier))
        event["action"] = "promoted"
        event["new_main_tier"] = state.main_tier
    return event
