"""Train the Transformer commander v1 with NumPy only.

Reads the dataset exported by export_transformer_dataset.py and writes
commander_transformer_weights.json in the server run directory plus a copy
under tools/commander/.

Usage:
  py tools/commander/train_transformer_commander.py \
      --dataset run/commander_transformer_dataset.npz \
      --out run/commander_transformer_weights.json
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformer_commander_model import (  # noqa: E402
    TransformerCommanderModel, TOKEN_COUNT, CONTENT_DIM, POS_DIM, MAX_MAIDS,
    MAX_ENEMIES, MAX_CANDIDATES, ROLES, POINTER_NONE_INDEX, MAID_START,
    ENEMY_START, CANDIDATE_START, softmax,
)


def load_dataset(path: Path):
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    content = data["content"].astype(np.float32)
    pos = data["pos"].astype(np.float32)
    token_mask = data["token_mask"].astype(bool)
    role_labels = data["role_labels"].astype(np.int64)
    enemy_labels = data["enemy_labels"].astype(np.int64)
    candidate_labels = data["candidate_labels"].astype(np.int64)
    candidate_cells = data["candidate_cells"].astype(np.float32) \
        if "candidate_cells" in data else None
    return {
        "content": content, "pos": pos, "token_mask": token_mask,
        "role_labels": role_labels, "enemy_labels": enemy_labels,
        "candidate_labels": candidate_labels,
        "candidate_cells": candidate_cells, "meta": meta,
    }


def split_indices(n: int, test_fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    rng.shuffle(indices)
    n_test = max(1, int(round(n * test_fraction))) if n > 1 else 0
    return indices[n_test:], indices[:n_test]


def evaluate(model: TransformerCommanderModel, dataset: dict, indices: np.ndarray,
             batch_size: int = 64, with_loss: bool = True):
    content = dataset["content"]
    pos = dataset["pos"]
    mask = dataset["token_mask"]
    role_labels = dataset["role_labels"]
    enemy_labels = dataset["enemy_labels"]
    candidate_labels = dataset["candidate_labels"]
    cells = dataset["candidate_cells"]
    role_correct = 0
    role_total = 0
    enemy_correct = 0
    enemy_total = 0
    cand_correct = 0
    cand_total = 0
    cand_errors = []
    loss_sum = 0.0
    loss_batches = 0
    per_role = {name: {"samples": 0, "correct": 0} for name in ROLES}
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        outputs = model.forward(content[idx], pos[idx], TOKEN_TYPES, mask[idx], cache=False)
        role_pred = outputs["role_logits"].argmax(axis=-1)  # B,3
        enemy_pred = outputs["enemy_logits"].argmax(axis=-1)
        cand_pred = outputs["candidate_logits"].argmax(axis=-1)
        r_true = role_labels[idx]
        e_true = enemy_labels[idx]
        c_true = candidate_labels[idx]
        r_valid = r_true >= 0
        role_correct += int((role_pred[r_valid] == r_true[r_valid]).sum())
        role_total += int(r_valid.sum())
        for slot in range(MAX_MAIDS):
            for row in range(len(idx)):
                label = int(r_true[row, slot])
                if label >= 0:
                    name = ROLES[label]
                    per_role[name]["samples"] += 1
                    if int(role_pred[row, slot]) == label:
                        per_role[name]["correct"] += 1
        e_valid = e_true >= 0
        enemy_correct += int((enemy_pred[e_valid] == e_true[e_valid]).sum())
        enemy_total += int(e_valid.sum())
        c_valid = c_true >= 0
        cand_correct += int((cand_pred[c_valid] == c_true[c_valid]).sum())
        cand_total += int(c_valid.sum())
        if cells is not None and np.any(c_valid):
            rows, slots = np.where(c_valid)
            pred_cells = cells[idx[rows], cand_pred[rows, slots]]
            true_cells = cells[idx[rows], c_true[rows, slots]]
            diff = pred_cells - true_cells
            err = np.sqrt((diff * diff).sum(axis=-1))
            cand_errors.extend(err.tolist())
        if with_loss:
            loss, _, metrics, _ = model.loss_and_grad(
                content[idx], pos[idx], TOKEN_TYPES, mask[idx],
                r_true, e_true, c_true, value_weight=0.0)
            loss_sum += loss
            loss_batches += 1
    role_acc = role_correct / role_total if role_total else 0.0
    enemy_acc = enemy_correct / enemy_total if enemy_total else 0.0
    cand_acc = cand_correct / cand_total if cand_total else 0.0
    for name, entry in per_role.items():
        entry["accuracy"] = entry["correct"] / entry["samples"] if entry["samples"] else 0.0
    result = {
        "samples": int(len(indices)),
        "loss": loss_sum / loss_batches if loss_batches else None,
        "role_accuracy": role_acc,
        "role_labels": int(role_total),
        "per_role": per_role,
        "enemy_pointer_accuracy": enemy_acc,
        "enemy_labels": int(enemy_total),
        "candidate_pointer_accuracy": cand_acc,
        "candidate_labels": int(cand_total),
    }
    if cand_errors:
        arr = np.asarray(cand_errors)
        result["candidate_distance_mean_blocks"] = float(arr.mean())
        result["candidate_distance_p95_blocks"] = float(np.percentile(arr, 95))
    return result


def main():
    parser = argparse.ArgumentParser(description="Train Transformer commander v1 (NumPy)")
    parser.add_argument("--dataset", default="run/commander_transformer_dataset.npz")
    parser.add_argument("--out", default="run/commander_transformer_weights.json")
    parser.add_argument("--copy-tools", default="tools/commander/commander_transformer_weights.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--role-weight", type=float, default=1.0)
    parser.add_argument("--enemy-weight", type=float, default=1.0)
    parser.add_argument("--candidate-weight", type=float, default=1.0)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ffn", type=int, default=384)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--init-weights", default=None,
                        help="optional existing weights JSON to warm-start from")
    parser.add_argument("--zero-feature-proj-from", type=int, default=None,
                        help="with --init-weights, zero feature_proj rows from this index")
    args = parser.parse_args()

    dataset = load_dataset(Path(args.dataset))
    meta = dataset["meta"]
    n = len(dataset["content"])
    print(f"dataset={args.dataset} samples={n} role_counts={json.dumps(meta.get('role_counts', {}))}")
    if n == 0:
        raise SystemExit("no training samples: collect new-condition trajectory rows first")
    train_idx, test_idx = split_indices(n, args.test_fraction, args.seed)
    print(f"train={len(train_idx)} heldout={len(test_idx)}")

    if args.init_weights:
        data = json.loads(Path(args.init_weights).read_text(encoding="utf-8"))
        model = TransformerCommanderModel.from_weights_dict(data, dtype=np.float32)
        if args.zero_feature_proj_from is not None:
            model.params["feature_proj"][args.zero_feature_proj_from:] = 0.0
        print(f"warm-start weights={args.init_weights} zero_feature_proj_from={args.zero_feature_proj_from}")
    else:
        model = TransformerCommanderModel(
            d_model=args.d_model, layers=args.layers, heads=args.heads,
            ffn=args.ffn, role_count=len(ROLES), seed=args.seed, dtype=np.float32)
    params = model.params
    m = {name: np.zeros_like(value) for name, value in params.items()}
    v = {name: np.zeros_like(value) for name, value in params.items()}
    step = 0
    content = dataset["content"]
    pos = dataset["pos"]
    role_labels = dataset["role_labels"]
    enemy_labels = dataset["enemy_labels"]
    candidate_labels = dataset["candidate_labels"]
    token_mask = dataset["token_mask"]
    rng = np.random.default_rng(args.seed + 1)
    start_time = time.time()
    for epoch in range(args.epochs):
        perm = rng.permutation(train_idx)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(perm), args.batch):
            idx = perm[start:start + args.batch]
            loss, grads, metrics, _ = model.loss_and_grad(
                content[idx], pos[idx], TOKEN_TYPES, token_mask[idx],
                role_labels[idx], enemy_labels[idx], candidate_labels[idx],
                value_weight=0.0, role_weight=args.role_weight,
                enemy_weight=args.enemy_weight,
                candidate_weight=args.candidate_weight)
            # Global gradient norm clip.
            norm_sq = sum(float((g * g).sum()) for g in grads.values())
            norm = math.sqrt(norm_sq)
            scale = 1.0
            if args.grad_clip > 0.0 and norm > args.grad_clip:
                scale = args.grad_clip / (norm + 1e-12)
            step += 1
            lr_t = args.lr
            for name in params:
                grad = grads[name] * scale
                m[name] = 0.9 * m[name] + 0.1 * grad
                v[name] = 0.999 * v[name] + 0.001 * grad * grad
                m_hat = m[name] / (1.0 - 0.9 ** step)
                v_hat = v[name] / (1.0 - 0.999 ** step)
                params[name] -= lr_t * m_hat / (np.sqrt(v_hat) + 1e-8)
            epoch_loss += metrics["loss"]
            batches += 1
        elapsed = time.time() - start_time
        print(f"epoch {epoch + 1}/{args.epochs} loss={epoch_loss / max(1, batches):.4f} "
              f"elapsed={elapsed:.1f}s", flush=True)

    train_metrics = evaluate(model, dataset, train_idx, with_loss=False)
    heldout_metrics = evaluate(model, dataset, test_idx, with_loss=False)
    print(f"train_role_acc={train_metrics['role_accuracy']:.4f} "
          f"heldout_role_acc={heldout_metrics['role_accuracy']:.4f}")
    print("heldout_metrics=" + json.dumps(heldout_metrics))
    weights = model.to_weights_dict(ROLES)
    weights["metrics"] = {
        "train": train_metrics,
        "heldout": heldout_metrics,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch": args.batch,
        "seed": args.seed,
        "dataset": str(args.dataset),
        "init_weights": args.init_weights,
        "train_samples": int(len(train_idx)),
        "heldout_samples": int(len(test_idx)),
        "source_decisions": meta.get("source_decisions"),
        "far_distance": meta.get("far_distance"),
        "value_head_pretrained": False,
        "note": "Value head is present but not pretrained (BC outcome labels not derived).",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(weights), encoding="utf-8")
    print(f"wrote {out} bytes={out.stat().st_size}")
    if args.copy_tools:
        copy_path = Path(args.copy_tools)
        copy_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out, copy_path)
        print(f"copied {copy_path}")


TOKEN_TYPES = np.zeros(TOKEN_COUNT, dtype=np.int64)
TOKEN_TYPES[1:1 + MAX_MAIDS] = 1
TOKEN_TYPES[4:4 + MAX_ENEMIES] = 2
TOKEN_TYPES[12:12 + 16] = 3
TOKEN_TYPES[28:28 + MAX_CANDIDATES] = 4

if __name__ == "__main__":
    main()
