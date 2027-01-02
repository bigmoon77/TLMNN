"""Stage 4 arm B: distill the Stage 3 seed-1 teacher into v7 policies.

The teacher is the passing Stage 3 policy `run/stage3_halve_s1.json`
(Stage 2 method-A v7 weights with `engage_logit_scale=0.5`). Its behavior
decisions from the Stage 3 fixed-condition evaluation log are used as
supervised role/destination labels for all rows (not filtered by outcome,
because the objective is to reproduce the complete teacher policy). Each
student seed uses a seed-specific episode bootstrap and the same training
hyperparameters as Stage 2, starting from candidate A's v5 weights expanded
to v7 with zero weights on the 8 appended inputs. Students are deployed with
the teacher's stall-break configuration (scale 0.5, no additive penalty).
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


def load_teacher_rows(path: Path):
    rows = []
    skipped = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            feats = row.get("features")
            if not isinstance(feats, list) or len(feats) != 117:
                skipped += 1
                continue
            if not all(math.isfinite(float(v)) for v in feats):
                skipped += 1
                continue
            rows.append(row)
    return rows, skipped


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
    ap.add_argument("--teacher-log",
                    default=r"C:\AIWorkspace\stage3_halve_s1_log.jsonl")
    ap.add_argument("--teacher-weights", default=r"run/stage3_halve_s1.json")
    ap.add_argument("--base-weights", default=r"run/commander_weights2.json")
    ap.add_argument("--out-dir", default=r"run")
    ap.add_argument("--prefix", default="stage4_b")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--dest-weight", type=float, default=5.0)
    args = ap.parse_args()

    rows, skipped = load_teacher_rows(Path(args.teacher_log))
    if not rows:
        raise SystemExit("no teacher rows found")
    base = json.loads(Path(args.base_weights).read_text(encoding="utf-8"))
    teacher = json.loads(Path(args.teacher_weights).read_text(encoding="utf-8"))
    roles = base["roles"]
    role_index = {name: i for i, name in enumerate(roles)}
    labels = np.asarray([role_index.get(str(r.get("role")), -1) for r in rows],
                        dtype=np.int64)
    keep = labels >= 0
    rows = [r for r, k in zip(rows, keep) if k]
    labels = labels[keep]
    x = np.asarray([r["features"] for r in rows], dtype=np.float64)
    dest = np.asarray([r.get("dest", [0.0, 0.0])[:2] for r in rows],
                      dtype=np.float64)
    use_dest = np.asarray([bool(r.get("use_destination", True)) for r in rows],
                          dtype=bool)

    by_ep = defaultdict(list)
    for i, r in enumerate(rows):
        by_ep[(str(r.get("scope")), int(r.get("episode", -1)))].append(i)
    ep_keys = [(key, np.asarray(idx, dtype=np.int64))
               for key, idx in sorted(by_ep.items()) if idx]
    stats = {
        "teacher_log": str(args.teacher_log),
        "rows": len(rows),
        "skipped_rows": skipped,
        "episodes": len(ep_keys),
        "teacher_role_counts": {roles[i]: int((labels == i).sum())
                                for i in range(len(roles))},
    }
    print(json.dumps(stats))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for seed_text in [s.strip() for s in args.seeds.split(",") if s.strip()]:
        seed = int(seed_text)
        rng = np.random.default_rng(seed)
        picked = rng.integers(0, len(ep_keys), size=len(ep_keys))
        train_idx = np.concatenate([ep_keys[i][1] for i in picked])
        rng.shuffle(train_idx)
        picked_set = {ep_keys[i][0] for i in picked}
        test_idx = (np.concatenate([idx for key, idx in ep_keys
                                    if key not in picked_set])
                    if any(key not in picked_set for key, _ in ep_keys)
                    else train_idx)
        model = build_model(base, seed)
        base_metrics = evaluate(model, x[test_idx], dest[test_idx],
                                labels[test_idx], use_dest[test_idx], roles)
        model.train(x[train_idx], dest[train_idx], labels[train_idx],
                    use_dest[train_idx], epochs=args.epochs, lr=args.lr,
                    batch=args.batch, dest_weight=args.dest_weight,
                    seed=seed + 1)
        train_metrics = evaluate(model, x[train_idx], dest[train_idx],
                                 labels[train_idx], use_dest[train_idx], roles)
        test_metrics = evaluate(model, x[test_idx], dest[test_idx],
                                labels[test_idx], use_dest[test_idx], roles)
        out = model.to_dict(roles, list(base["feature_names"]) + FEATURE_NAMES_V7,
                            schema="commander_nn2_v7")
        out["zero_history_inputs"] = bool(base.get("zero_history_inputs", True))
        out["stall_break_engage"] = json.loads(
            json.dumps(teacher["stall_break_engage"]))
        out["weapon_availability_mask"] = False
        out["policy_data_log"] = str(
            Path(r"C:\AIWorkspace") / f"{args.prefix}_s{seed}_log.jsonl")
        out["metrics"] = {
            "stage": "stage4_distill",
            "seed": seed,
            "teacher_weights": str(args.teacher_weights),
            "teacher_log": str(args.teacher_log),
            "base_weights": str(args.base_weights),
            "train_samples": int(len(train_idx)),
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
        path = out_dir / f"{args.prefix}_s{seed}.json"
        path.write_text(json.dumps(out), encoding="utf-8")
        entry = {
            "seed": seed, "weights": str(path),
            "train_samples": int(len(train_idx)),
            "heldout_samples": int(len(test_idx)),
            "base_heldout_role_accuracy": base_metrics["role_accuracy"],
            "heldout_role_accuracy": test_metrics["role_accuracy"],
            "heldout_per_role": test_metrics["per_role"],
            "heldout_destination": test_metrics["destination"],
        }
        summary.append(entry)
        print("SEED " + json.dumps(entry))
    (out_dir / "stage4_b_train_summary.json").write_text(
        json.dumps({"stats": stats, "seeds": summary}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
