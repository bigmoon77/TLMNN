"""Stage 3 offline diagnostics for the Kitano reward-estimation hypothesis.

Reads the per-policy decision logs produced during the fixed-condition Stage 3
evaluation (policy_data_log in the weights files), joins each decision to its
episode record, and reports:
  * decision-level role/availability/outcome statistics overall and for the
    rare t_s_ftake2 face;
  * engage vs engage-ranged episode reward proxies and distance/availability;
  * teacher-signal weighting separation on candidate-A winning episodes:
    equal weight vs role-frequency normalized vs episode-advantage proxy
    weighting, both for weighted role shares and for a small linear softmax
    classifier trained under each weighting (teacher-forced diagnostic only).

This is an offline diagnostic, not held-out closed-loop evidence and not used
to tune the pre-registered Stage 3 arms.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

WORK = Path(r"C:\AIWorkspace")
RUN = Path(r"C:\code\TLMNN-par-a\run")


def load_phases(prefix):
    return json.loads((WORK / f"{prefix}_phases.json").read_text(encoding="utf-8"))


def load_episodes(ep_before, ep_after):
    out = {}
    with (RUN / "commander_episodes.jsonl").open(encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if n < ep_before + 1:
                continue
            if n > ep_after:
                break
            if line.strip():
                row = json.loads(line)
                out[(str(row.get("arena")), int(row.get("episode", -1)))] = row
    return out


def load_log(path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def mean(vals):
    return float(sum(vals) / len(vals)) if vals else None


def analyze_phase(phase):
    weights = json.loads((RUN / phase["weights"]).read_text(encoding="utf-8"))
    names = list(weights.get("feature_names", []))
    idx = {name: i for i, name in enumerate(names)}
    log_path = Path(weights.get("policy_data_log", ""))
    decisions = load_log(log_path)
    episodes = load_episodes(phase["ep_before"], phase["ep_after"])

    ep_decision_counts = Counter()
    joined = []
    for r in decisions:
        key = (str(r.get("scope")), int(r.get("episode", -1)))
        if key in episodes:
            ep_decision_counts[key] += 1
            joined.append((r, episodes[key]))

    def feature(row, name):
        f = row.get("features") or []
        i = idx.get(name)
        if i is None or i >= len(f):
            return None
        return float(f[i])

    def avail_value(row, name):
        a = row.get("availability") or []
        names8 = ["avail_melee", "avail_normal", "avail_beam", "avail_spread",
                  "avail_area", "avail_bow", "avail_ranged_any",
                  "stagnation_decisions_norm"]
        if name in names8 and len(a) > names8.index(name):
            return float(a[names8.index(name)])
        return None

    role_stats = defaultdict(lambda: {
        "decisions": 0, "wins": 0, "rewards": [], "proxy": [],
        "target_dist": [], "avail_melee": [], "avail_ranged": [],
        "stagnation": [], "mask_melee": [], "mask_ranged": [],
        "ftake2_decisions": 0,
    })
    for row, ep in joined:
        role = str(row.get("role"))
        st = role_stats[role]
        st["decisions"] += 1
        win = str(ep.get("result")) == "win"
        st["wins"] += 1 if win else 0
        reward = float(ep.get("rewardV1", 0.0) or 0.0)
        st["rewards"].append(reward)
        n_dec = ep_decision_counts[(str(row.get("scope")), int(row.get("episode", -1)))]
        st["proxy"].append(reward / max(1, n_dec))
        td = feature(row, "target_dist")
        if td is not None:
            st["target_dist"].append(td)
        mm = feature(row, "mask_melee")
        if mm is not None:
            st["mask_melee"].append(mm)
        mr = feature(row, "mask_ranged")
        if mr is not None:
            st["mask_ranged"].append(mr)
        am = avail_value(row, "avail_melee")
        if am is not None:
            st["avail_melee"].append(am)
        ar = avail_value(row, "avail_ranged_any")
        if ar is not None:
            st["avail_ranged"].append(ar)
        stg = avail_value(row, "stagnation_decisions_norm")
        if stg is None:
            stg = feature(row, "stagnation_decisions_norm")
        if stg is not None:
            st["stagnation"].append(stg)
        if str(ep.get("enemyType")) == "resurrecttf:t_s_ftake2":
            st["ftake2_decisions"] += 1

    roles = {}
    total_dec = len(joined)
    for role, st in role_stats.items():
        roles[role] = {
            "decisions": st["decisions"],
            "share_pct": 100.0 * st["decisions"] / total_dec if total_dec else 0.0,
            "episode_win_rate_pct": 100.0 * st["wins"] / st["decisions"] if st["decisions"] else 0.0,
            "mean_episode_rewardV1": mean(st["rewards"]),
            "mean_reward_proxy_per_decision": mean(st["proxy"]),
            "mean_target_dist": mean(st["target_dist"]),
            "mean_mask_melee": mean(st["mask_melee"]),
            "mean_mask_ranged": mean(st["mask_ranged"]),
            "mean_avail_melee": mean(st["avail_melee"]),
            "mean_avail_ranged_any": mean(st["avail_ranged"]),
            "mean_stagnation_norm": mean(st["stagnation"]),
            "ftake2_decisions": st["ftake2_decisions"],
        }
    return {
        "phase": phase["name"],
        "weights": phase["weights"],
        "log": str(log_path),
        "log_decisions": len(decisions),
        "joined_decisions": len(joined),
        "joined_episodes": len({(str(r.get("scope")), int(r.get("episode", -1)))
                                for r, _ in joined}),
        "roles": roles,
        "episodes": episodes,
        "joined": joined,
        "feature_names": names,
    }


def softmax_fit_predict(x_train, y_train, w_train, x_test, y_test, role_count, steps=300, lr=0.25):
    x_mean = x_train.mean(axis=0)
    x_std = x_train.std(axis=0) + 1e-6
    xt = (x_train - x_mean) / x_std
    xe = (x_test - x_mean) / x_std
    xt = np.hstack([xt, np.ones((len(xt), 1))])
    xe = np.hstack([xe, np.ones((len(xe), 1))])
    dim = xt.shape[1]
    w = np.zeros((dim, role_count), dtype=np.float64)
    y_one = np.zeros((len(y_train), role_count), dtype=np.float64)
    y_one[np.arange(len(y_train)), y_train] = 1.0
    sw = np.asarray(w_train, dtype=np.float64)
    sw = sw / max(1e-12, sw.sum())
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    for step in range(1, steps + 1):
        logits = xt @ w
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        grad = xt.T @ ((p - y_one) * sw[:, None]) + 1e-4 * w
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        w -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    logits = xe @ w
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    dist = p.mean(axis=0)
    acc = float((pred == y_test).mean()) if len(y_test) else 0.0
    return {"predicted_role_distribution": dist.tolist(), "accuracy": acc}


def teacher_weighting_diagnostic(control):
    names = control["feature_names"]
    role_names = ["engage-ranged", "retreat", "rally", "engage"]
    role_index = {r: i for i, r in enumerate(role_names)}
    # Winning-episode teacher rows from candidate-A control.
    rows = [(r, ep) for r, ep in control["joined"] if str(ep.get("result")) == "win"]
    if not rows:
        return {"error": "no winning control decisions joined"}
    keys = sorted({(str(r.get("scope")), int(r.get("episode", -1))) for r, _ in rows})
    counts = Counter(str(r.get("role")) for r, _ in rows)
    rewards = np.asarray([float(ep.get("rewardV1", 0.0) or 0.0) for _, ep in rows])
    mean_reward = float(rewards.mean())
    std_reward = float(rewards.std()) or 1.0
    # Weighting schemes over rows (normalized later inside the fitter/summary).
    n = len(rows)
    w_equal = np.ones(n, dtype=np.float64)
    w_role = np.asarray([1.0 / max(1, counts[str(r.get("role"))]) for r, _ in rows])
    w_adv = np.clip(1.0 + (rewards - mean_reward) / std_reward, 0.1, 5.0)
    # episode-holdout split by episode key (fixed hash-like deterministic)
    rng = np.random.default_rng(20270101)
    perm = rng.permutation(len(keys))
    test_keys = {keys[i] for i in perm[: max(1, len(keys) // 5)]}
    train_idx = [i for i, (r, _) in enumerate(rows)
                 if (str(r.get("scope")), int(r.get("episode", -1))) not in test_keys]
    test_idx = [i for i, (r, _) in enumerate(rows)
                if (str(r.get("scope")), int(r.get("episode", -1))) in test_keys]
    x = np.asarray([r.get("features") for r, _ in rows], dtype=np.float64)
    y = np.asarray([role_index.get(str(r.get("role")), 0) for r, _ in rows], dtype=np.int64)
    schemes = {
        "equal": w_equal,
        "role_frequency_normalized": w_role,
        "episode_advantage_proxy": w_adv,
        "role_freq_x_advantage": w_role * w_adv,
    }
    out = {
        "winning_teacher_rows": n,
        "winning_episodes": len(keys),
        "role_counts": dict(counts),
        "mean_winning_episode_rewardV1": mean_reward,
        "reward_std": std_reward,
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "weighted_role_shares_pct": {},
        "linear_softmax_diagnostics": {},
    }
    for name, w in schemes.items():
        wn = w / w.sum()
        shares = {}
        for role, i in role_index.items():
            mask = y == i
            shares[role] = 100.0 * float(wn[mask].sum())
        out["weighted_role_shares_pct"][name] = shares
        try:
            pred = softmax_fit_predict(x[train_idx], y[train_idx], w[train_idx],
                                       x[test_idx], y[test_idx], len(role_names))
            pred["predicted_role_distribution_pct"] = {
                role_names[i]: 100.0 * pred["predicted_role_distribution"][i]
                for i in range(len(role_names))
            }
            del pred["predicted_role_distribution"]
            out["linear_softmax_diagnostics"][name] = pred
        except Exception as exc:  # pragma: no cover - diagnostic only
            out["linear_softmax_diagnostics"][name] = {"error": str(exc)}
    # engage vs engage-ranged episode-reward proxy comparison
    row_role = np.asarray([str(r.get("role")) for r, _ in rows])
    out["role_compare"] = {}
    for role in ["engage", "engage-ranged"]:
        mask = row_role == role
        out["role_compare"][role] = {
            "rows": int(mask.sum()),
            "mean_episode_rewardV1": float(rewards[mask].mean()) if mask.any() else None,
            "mean_reward_per_decision_proxy": None,
        }
    # proxy requires episode decision counts across control joined rows
    ep_counts = Counter((str(r.get("scope")), int(r.get("episode", -1)))
                        for r in control["joined"][:0])  # placeholder
    all_counts = Counter((str(r.get("scope")), int(r.get("episode", -1)))
                         for r, _ in control["joined"])
    proxies = np.asarray([
        float(ep.get("rewardV1", 0.0) or 0.0)
        / max(1, all_counts[(str(r.get("scope")), int(r.get("episode", -1)))])
        for r, ep in rows
    ])
    for role in ["engage", "engage-ranged"]:
        mask = row_role == role
        out["role_compare"][role]["mean_reward_per_decision_proxy"] = (
            float(proxies[mask].mean()) if mask.any() else None
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="stage3_eval")
    ap.add_argument("--out", default=str(WORK / "stage3_estimation_diag.json"))
    args = ap.parse_args()
    phases = load_phases(args.prefix)
    analyzed = []
    for ph in phases:
        a = analyze_phase(ph)
        analyzed.append(a)
    summary = []
    for a in analyzed:
        summary.append({
            "phase": a["phase"],
            "weights": a["weights"],
            "log": a["log"],
            "log_decisions": a["log_decisions"],
            "joined_decisions": a["joined_decisions"],
            "joined_episodes": a["joined_episodes"],
            "roles": a["roles"],
        })
    control = next((a for a in analyzed if a["phase"] == "control" and a["joined_decisions"] > 0), None)
    teacher_source = "control"
    if control is None:
        # Candidate A is v5, while policy_data_log is emitted only for v7 models.
        # Use the Stage-2-derived halve_s1 v7 model (unmasked) as the fallback
        # successful-episode teacher decision sample and label it explicitly.
        control = next((a for a in analyzed if a["phase"] == "halve_s1" and a["joined_decisions"] > 0), None)
        teacher_source = "halve_s1_v7_fallback"
        if control is None:
            control = next((a for a in analyzed if a["joined_decisions"] > 0), None)
            teacher_source = "first_available_v7_fallback"
    out = {
        "prefix": args.prefix,
        "phase_summaries": summary,
        "kitano_hypothesis": {
            "teacher_source_phase": control["phase"] if control else None,
            "teacher_source_kind": teacher_source,
            "teacher_weighting": teacher_weighting_diagnostic(control)
            if control else None,
            "notes": "Offline decision-level and teacher-weighting diagnostic; "
                     "not closed-loop held-out performance and not used to tune arms. "
                     "Candidate-A control is schema v5 and policy_data_log is emitted only "
                     "for v7, so the teacher-weighting fallback uses the unmasked Stage-2-derived "
                     "halve_s1 v7 winning-episode decisions.",
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    for s in summary:
        print(f"\n{s['phase']}: joined_dec={s['joined_decisions']} log_dec={s['log_decisions']}")
        for role, st in sorted(s["roles"].items(), key=lambda kv: -kv[1]["decisions"]):
            print(f"  {role:14s} n={st['decisions']:5d} ({st['share_pct']:5.2f}%) "
                  f"win={st['episode_win_rate_pct']:5.1f}% "
                  f"rewV1={st['mean_episode_rewardV1']} proxy={st['mean_reward_proxy_per_decision']} "
                  f"dist={st['mean_target_dist']} avail_m={st['mean_avail_melee']} "
                  f"avail_r={st['mean_avail_ranged_any']} stag={st['mean_stagnation_norm']}")
    if control:
        print("\nKITANO diagnostic:")
        print(json.dumps(out["kitano_hypothesis"], indent=2))


if __name__ == "__main__":
    main()
