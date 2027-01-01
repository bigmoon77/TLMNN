"""Train the Stage 1 learned stall detector from candidate-A teacher samples.

The teacher log is JSONL written by NeuralCommander2 when a weights file has
``stall_break_engage.training_log`` and ``feature_indices``.  Each line is one
trigger-check decision (no burst active, no cooldown) with:

  label            1 when candidate A's rule actually started a burst
  safety_eligible  rule safety conditions (melee mask, hp, distance, cap, no HP drop)
  features         values of the already-existing 109-value v5 observation vector
                   at the configured ``feature_indices``

Training uses only rows with ``safety_eligible == true`` because the learned
detector replaces only candidate A's stagnation detection; the Java path keeps
every safety condition, burst length, cooldown, per-episode cap and abort.

Multiple seeds use stratified bootstrap resampling of the teacher rows so each
seed learns a slightly different linear detector.  Each detector is a
standardized logistic regression with an L2 penalty.  The decision threshold is
calibrated on the teacher rows so the predicted positive rate matches the
candidate-A rule positive rate (this keeps the arena engage rate comparable).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

FEATURE_INDICES = [
    0, 1, 2, 6, 7, 8, 11, 12, 17, 25, 26, 27, 28, 30, 35, 36, 37,
    38, 39, 61, 63, 64, 70, 71, 74, 75, 76, 81, 86, 93, 96, 97,
    98, 99, 100, 101, 108,
]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def fit_logistic(x, y, l2=1.0, iterations=30):
    """Newton/IRLS logistic regression with L2 penalty (no bias penalty)."""
    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1))])
    w = np.zeros(d + 1)
    reg = np.full(d + 1, l2)
    reg[-1] = 0.0
    for _ in range(iterations):
        p = sigmoid(xb @ w)
        grad = xb.T @ (p - y) + reg * w
        weight = np.maximum(p * (1.0 - p), 1e-6)
        hessian = (xb.T * weight) @ xb + np.diag(reg + 1e-6)
        step = np.linalg.solve(hessian, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return w[:-1], float(w[-1])


def auc_score(labels, scores):
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--base-weights", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="stage01_stall_det")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--l2", type=float, default=1.0)
    args = ap.parse_args()

    rows = []
    with Path(args.teacher).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("safety_eligible"):
                continue
            feats = row.get("features", [])
            if len(feats) != len(FEATURE_INDICES):
                raise SystemExit(f"feature length {len(feats)} != {len(FEATURE_INDICES)}")
            if not all(math.isfinite(float(v)) for v in feats):
                continue
            rows.append((feats, int(row.get("label", 0))))
    if not rows:
        raise SystemExit("no eligible teacher rows")
    x_all = np.asarray([r[0] for r in rows], dtype=float)
    y_all = np.asarray([r[1] for r in rows], dtype=int)
    n_pos = int(y_all.sum())
    n_neg = len(y_all) - n_pos
    print(json.dumps({
        "eligible_rows": len(rows), "positives": n_pos, "negatives": n_neg,
        "positive_rate": n_pos / len(rows),
    }))
    if n_pos == 0:
        raise SystemExit("teacher has no positives")
    pos_idx = np.where(y_all == 1)[0]
    neg_idx = np.where(y_all == 0)[0]
    base_weights = json.loads(Path(args.base_weights).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for seed in [s.strip() for s in args.seeds.split(",") if s.strip()]:
        rng = np.random.default_rng(int(seed))
        boot_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        boot_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        boot = np.concatenate([boot_pos, boot_neg])
        rng.shuffle(boot)
        xb_raw = x_all[boot]
        yb = y_all[boot]
        mean = xb_raw.mean(axis=0)
        std = xb_raw.std(axis=0)
        std = np.where(std > 1e-8, std, 1.0)
        xb = (xb_raw - mean) / std
        weights, bias = fit_logistic(xb, yb, l2=args.l2)
        # Scores and threshold calibration on all eligible teacher rows.
        x_all_std = (x_all - mean) / std
        z_all = x_all_std @ weights + bias
        scores_all = sigmoid(z_all)
        k = min(max(n_pos, 1), len(scores_all))
        sorted_scores = np.sort(scores_all)[::-1]
        threshold = float(sorted_scores[k - 1])
        # Slightly conservative tie break so exactly <= k rows pass.
        if k < len(sorted_scores) and sorted_scores[k] == threshold:
            threshold += 1e-9
        pred = (scores_all >= threshold).astype(int)
        tp = int(((pred == 1) & (y_all == 1)).sum())
        fp = int(((pred == 1) & (y_all == 0)).sum())
        fn = int(((pred == 0) & (y_all == 1)).sum())
        metrics = {
            "seed": seed,
            "threshold": threshold,
            "bias": bias,
            "predicted_positive_rate": float(pred.mean()),
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "tp": tp, "fp": fp, "fn": fn,
            "auc": auc_score(y_all, scores_all),
        }
        print(json.dumps(metrics))
        summary.append(metrics)
        weights_obj = json.loads(json.dumps(base_weights))
        stall = weights_obj.setdefault("stall_break_engage", {})
        stall["feature_indices"] = FEATURE_INDICES
        stall.pop("training_log", None)
        stall["detector"] = {
            "type": "learned",
            "feature_indices": FEATURE_INDICES,
            "mean": [float(v) for v in mean],
            "std": [float(v) for v in std],
            "weights": [float(v) for v in weights],
            "bias": float(bias),
            "threshold": float(threshold),
        }
        out_path = out_dir / f"{args.prefix}_s{seed}.json"
        out_path.write_text(json.dumps(weights_obj, indent=2), encoding="utf-8")
        print(f"wrote {out_path}")
    (out_dir / f"{args.prefix}_summary.json").write_text(
        json.dumps({"eligible_rows": len(rows), "positives": n_pos,
                    "negatives": n_neg, "models": summary}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
