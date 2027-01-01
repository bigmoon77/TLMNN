"""Offline diagnostics for Stage 2 decision log and method C confirmation."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

FEATURE_NAMES = [
    "avail_melee", "avail_normal", "avail_beam", "avail_spread",
    "avail_area", "avail_bow", "avail_ranged_any", "stagnation_decisions_norm",
]
PENALTY_PER_INVALID = 0.25
PENALTY_CAP_PER_EPISODE = 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=r"C:\AIWorkspace\stage2_policy_log.jsonl")
    ap.add_argument("--episodes", default=r"run/commander_episodes.jsonl")
    ap.add_argument("--meta", default=r"C:\AIWorkspace\stage2_collect_meta.json")
    ap.add_argument("--out", default=r"C:\AIWorkspace\stage2_c_result.json")
    args = ap.parse_args()
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    ep_before, ep_after = int(meta["ep_before"]), int(meta["ep_after"])
    episodes = {}
    n = 0
    with Path(args.episodes).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n += 1
            if n < ep_before or n > ep_after:
                continue
            r = json.loads(line)
            episodes[(str(r.get("arena")), int(r.get("episode", -1)))] = r

    n_dec = 0
    flag_sums = [0.0] * 8
    flag_nonzero = [0] * 8
    stag = Counter()
    roles = Counter()
    invalid_episodes = defaultdict(int)
    invalid_roles = Counter()
    role_feature_sums = defaultdict(lambda: [0.0] * 8)
    win_rows = 0
    for line in Path(args.log).open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        key = (str(r.get("scope")), int(r.get("episode", -1)))
        ep = episodes.get(key)
        if ep is None:
            continue
        n_dec += 1
        if ep.get("result") == "win":
            win_rows += 1
        a = [float(v) for v in r.get("availability", [])]
        if len(a) != 8:
            continue
        for i, v in enumerate(a):
            flag_sums[i] += v
            if v > 0.5:
                flag_nonzero[i] += 1
            role_feature_sums[r.get("role")][i] += v
        stag[min(int(r.get("stagnation", 0)), 10)] += 1
        roles[r.get("role")] += 1
        invalid = ((r.get("role") == "engage-ranged" and a[6] < 0.5)
                   or (r.get("role") == "engage" and a[0] < 0.5))
        if invalid:
            invalid_episodes[key] += 1
            invalid_roles[r.get("role")] += 1
    ep_penalty = {k: min(PENALTY_CAP_PER_EPISODE, PENALTY_PER_INVALID * c)
                  for k, c in invalid_episodes.items()}
    reward_by_key = {k: float(v.get("rewardV1", 0.0) or 0.0) for k, v in episodes.items()}
    total_reward = sum(reward_by_key.values())
    total_penalty = sum(ep_penalty.values())
    result = {
        "decisions": n_dec,
        "win_decisions": win_rows,
        "episodes_in_range": len(episodes),
        "result_counts": dict(Counter(str(e.get("result")) for e in episodes.values())),
        "roles": dict(roles),
        "availability_mean": {name: flag_sums[i] / max(1, n_dec)
                              for i, name in enumerate(FEATURE_NAMES)},
        "availability_nonzero_fraction": {name: flag_nonzero[i] / max(1, n_dec)
                                          for i, name in enumerate(FEATURE_NAMES)},
        "stagnation_counts": dict(sorted(stag.items())),
        "method_c": {
            "penalty_per_invalid": PENALTY_PER_INVALID,
            "penalty_cap_per_episode": PENALTY_CAP_PER_EPISODE,
            "invalid_decisions": sum(invalid_episodes.values()),
            "invalid_roles": dict(invalid_roles),
            "episodes_with_invalid": len(invalid_episodes),
            "episode_penalty_total": total_penalty,
            "episode_reward_v1_total": total_reward,
            "penalty_fraction_of_reward": (total_penalty / total_reward
                                           if total_reward else None),
            "affected_episode_results": dict(Counter(
                str(episodes[k].get("result")) for k in invalid_episodes)),
            "max_penalty_hit_episodes": sum(
                1 for v in ep_penalty.values() if v >= PENALTY_CAP_PER_EPISODE),
        },
        "role_mean_availability": {
            role: {name: vals[i] / max(1, roles[role])
                   for i, name in enumerate(FEATURE_NAMES)}
            for role, vals in role_feature_sums.items()
        },
    }
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
