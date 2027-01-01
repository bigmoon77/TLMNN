"""Stage 2: train candidate-A-success BC policies with v7 availability features.

Teacher rows come from the candidate-A decision log collected in stage2
(stage2_policy_log.jsonl). Only decisions belonging to won episodes in
commander_episodes.jsonl are used. We start from candidate A's v5 weights
expanded to v7 with zero weights on the 8 appended rows (so the initial
network is bit-equivalent to candidate A) and fine-tune with a seed-specific
episode bootstrap.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_nn2 import CommanderMlp2, evaluate  # noqa: E402

FEATURE_NAMES_V7 = [
    "avail_melee", "avail_normal", "avail_beam", "avail_spread",
    "avail_area", "avail_bow", "avail_ranged_any", "stagnation_decisions_norm",
]


def load_episode_results(path: Path, ep_before: int, ep_after: int):
    results = {}
    n = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n += 1
            if n < ep_before or n > ep_after:
                continue
            row = json.loads(line)
            key = (str(row.get("arena")), int(row.get("episode", -1)))
            results[key] = row
    return results


def load_decisions(log_path: Path, episodes: dict):
    rows = []
    unmatched = 0
    wins = 0
    with log_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ep = episodes.get((str(row.get("scope")), int(row.get("episode", -1))))
            if ep is None:
                unmatched += 1
                continue
            if ep.get("result") != "win":
                continue
            feats = row.get("features")
            if not isinstance(feats, list) or len(feats) != 117:
                continue
            if not all(math.isfinite(float(v)) for v in feats):
                continue
            rows.append(row)
            wins += 1
    return rows, unmatched, wins


def build_model(base: dict, seed: int) -> CommanderMlp2:
    roles = base["roles"]
    hidden = base["hidden_layers"]
    model = CommanderMlp2(117, hidden, len(roles), seed=seed)
    W1 = np.asarray(base["W1"], dtype=np.float64)
    extra = np.zeros((117 - W1.shape[0], W1.shape[1]), dtype=np.float64)
    model.weights[0] = np.vstack([W1, extra])
    model.biases[0] = np.asarray(base["b1"], dtype=np.float64)
    model.Wr = np.asarray(base["Wr"], dtype=np.float64)
    model.br = np.asarray(base["br"], dtype=np.float64)
    model.Wd = np.asarray(base["Wd"], dtype=np.float64)
    model.bd = np.asarray(base["bd"], dtype=np.float64)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=r"C:\AIWorkspace\stage2_policy_log.jsonl")
    ap.add_argument("--episodes", default=r"run/commander_episodes.jsonl")
    ap.add_argument("--meta", default=r"C:\AIWorkspace\stage2_collect_meta.json")
    ap.add_argument("--base-weights", default=r"run/commander_weights2.json")
    ap.add_argument("--out-dir", default=r"run")
    ap.add_argument("--prefix", default="stage2_avail")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--dest-weight", type=float, default=5.0)
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    episodes = load_episode_results(Path(args.episodes), int(meta["ep_before"]),
                                    int(meta["ep_after"]))
    rows, unmatched, win_rows = load_decisions(Path(args.log), episodes)
    win_episodes = sorted({(r["scope"], int(r["episode"])) for r in rows})
    by_ep = defaultdict(list)
    for i, r in enumerate(rows):
        by_ep[(r["scope"], int(r["episode"]))].append(i)
    print(json.dumps({
        "episodes_in_range": len(episodes),
        "win_episodes": sum(1 for e in episodes.values() if e.get("result") == "win"),
        "win_episodes_with_decisions": len(win_episodes),
        "total_win_decisions": len(rows),
        "unmatched_decisions": unmatched,
        "result_counts": {k: sum(1 for e in episodes.values() if e.get("result") == k)
                          for k in sorted({str(e.get("result")) for e in episodes.values()})},
    }))
    if not rows:
        raise SystemExit("no successful-episode decisions found")

    base = json.loads(Path(args.base_weights).read_text(encoding="utf-8"))
    roles = base["roles"]
    role_index = {name: i for i, name in enumerate(roles)}
    x = np.asarray([r["features"] for r in rows], dtype=np.float64)
    dest = np.asarray([r.get("dest", [0.0, 0.0])[:2] for r in rows], dtype=np.float64)
    use_dest = np.asarray([bool(r.get("use_destination", True)) for r in rows], dtype=bool)
    labels = np.asarray([role_index.get(str(r.get("role")), -1) for r in rows], dtype=np.int64)
    keep = labels >= 0
    x, dest, use_dest, labels = x[keep], dest[keep], use_dest[keep], labels[keep]
    ep_keys = []
    for key in win_episodes:
        idx = [i for i in by_ep[key] if labels[i] >= 0]
        if idx:
            ep_keys.append((key, np.asarray(idx, dtype=np.int64)))
    print("roles=" + json.dumps({roles[i]: int((labels == i).sum()) for i in range(len(roles))}))
    print("availability_feature_means=" + json.dumps(
        {name: float(x[:, 109 + i].mean()) for i, name in enumerate(FEATURE_NAMES_V7)}))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for seed_text in [s.strip() for s in args.seeds.split(",") if s.strip()]:
        seed = int(seed_text)
        rng = np.random.default_rng(seed)
        picked = rng.integers(0, len(ep_keys), size=len(ep_keys))
        train_idx = np.concatenate([ep_keys[i][1] for i in picked])
        rng.shuffle(train_idx)
        # held-out diagnostic: episodes not selected by the bootstrap
        picked_set = {ep_keys[i][0] for i in picked}
        test_idx = np.concatenate([idx for key, idx in ep_keys if key not in picked_set]) \
            if any(key not in picked_set for key, _ in ep_keys) else train_idx
        model = build_model(base, seed)
        # baseline A metrics on the same rows
        base_metrics = evaluate(model, x[test_idx], dest[test_idx], labels[test_idx],
                                use_dest[test_idx], roles)
        model.train(x[train_idx], dest[train_idx], labels[train_idx], use_dest[train_idx],
                    epochs=args.epochs, lr=args.lr, batch=args.batch,
                    dest_weight=args.dest_weight, seed=seed + 1)
        train_metrics = evaluate(model, x[train_idx], dest[train_idx], labels[train_idx],
                                 use_dest[train_idx], roles)
        test_metrics = evaluate(model, x[test_idx], dest[test_idx], labels[test_idx],
                                use_dest[test_idx], roles)
        out = model.to_dict(roles, list(base["feature_names"]) + FEATURE_NAMES_V7,
                            schema="commander_nn2_v7")
        out["zero_history_inputs"] = bool(base.get("zero_history_inputs", True))
        if "stall_break_engage" in base:
            out["stall_break_engage"] = base["stall_break_engage"]
        out["weapon_availability_mask"] = False
        out["metrics"] = {
            "stage": "stage2_success_bc",
            "seed": seed,
            "base_weights": str(args.base_weights),
            "teacher_log": str(args.log),
            "train_episodes": len(ep_keys),
            "bootstrap_unique_episodes": len(picked_set),
            "train_samples": int(len(train_idx)),
            "heldout_episodes": int(len(ep_keys) - len(picked_set)),
            "heldout_samples": int(len(test_idx)),
            "epochs": args.epochs,
            "lr": args.lr,
            "base_heldout_role_accuracy": base_metrics["role_accuracy"],
            "base_heldout_destination": base_metrics["destination"],
            "train_role_accuracy": train_metrics["role_accuracy"],
            "heldout_role_accuracy": test_metrics["role_accuracy"],
            "heldout_per_role": test_metrics["per_role"],
            "heldout_destination": test_metrics["destination"],
        }
        path_a = out_dir / f"{args.prefix}_s{seed}.json"
        path_a.write_text(json.dumps(out), encoding="utf-8")
        out_b = dict(out)
        out_b["weapon_availability_mask"] = True
        out_b["metrics"] = dict(out["metrics"], method="B_availability_mask")
        path_b = out_dir / f"{args.prefix}_mask_s{seed}.json"
        path_b.write_text(json.dumps(out_b), encoding="utf-8")
        summary.append({
            "seed": seed, "weights_a": str(path_a), "weights_b": str(path_b),
            "train_samples": int(len(train_idx)), "heldout_samples": int(len(test_idx)),
            "base_heldout_role_accuracy": base_metrics["role_accuracy"],
            "heldout_role_accuracy": test_metrics["role_accuracy"],
            "heldout_per_role": test_metrics["per_role"],
            "heldout_destination": test_metrics["destination"],
        })
        print("SEED " + json.dumps(summary[-1]))
    (out_dir / "stage2_train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
