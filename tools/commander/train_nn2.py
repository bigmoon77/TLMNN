"""Train the NN commander v2 numpy MLP (role classification + destination offset).

Reads the dataset exported by tools/commander/export_dataset.py and writes
commander_weights2.json in the server run directory plus a copy under
tools/commander/. Numpy only.

Usage:
  py tools/commander/train_nn2.py
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np


class CommanderMlp2:
    def __init__(self, input_dim: int, hidden, role_count: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        if isinstance(hidden, int):
            hidden = [hidden]
        self.hidden_layers = [int(h) for h in hidden]
        if not self.hidden_layers:
            raise ValueError("at least one hidden layer is required")
        self.input_dim = input_dim
        self.hidden = self.hidden_layers[-1]
        self.role_count = role_count
        self.weights = []
        self.biases = []
        prev = input_dim
        for width in self.hidden_layers:
            self.weights.append(
                rng.normal(0.0, 1.0 / math.sqrt(prev), (prev, width)).astype(np.float64))
            self.biases.append(np.zeros(width, dtype=np.float64))
            prev = width
        last = self.hidden_layers[-1]
        self.Wr = rng.normal(0.0, 1.0 / math.sqrt(last), (last, role_count)).astype(np.float64)
        self.br = np.zeros(role_count, dtype=np.float64)
        self.Wd = rng.normal(0.0, 0.1 / math.sqrt(last), (last, role_count * 2)).astype(np.float64)
        self.bd = np.zeros(role_count * 2, dtype=np.float64)

    def _hidden_forward(self, x: np.ndarray):
        activations = [x]
        h = x
        for W, b in zip(self.weights, self.biases):
            h = np.tanh(h @ W + b)
            activations.append(h)
        return activations, h

    def forward(self, x: np.ndarray):
        _, h = self._hidden_forward(x)
        logits = h @ self.Wr + self.br
        dest = (h @ self.Wd + self.bd).reshape(-1, self.role_count, 2)
        return h, logits, dest

    def train(self, x, dest_target, roles, use_dest, epochs=150, lr=0.01,
              batch=128, dest_weight=5.0, seed=1,
              history_start=None, history_count=0, history_dropout=0.0,
              sample_weights=None):
        rng = np.random.default_rng(seed)
        if sample_weights is None:
            sample_weights = np.ones(len(x), dtype=np.float64)
        else:
            sample_weights = np.asarray(sample_weights, dtype=np.float64)
        params = []
        for W, b in zip(self.weights, self.biases):
            params.extend([W, b])
        params.extend([self.Wr, self.br, self.Wd, self.bd])
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0
        n_total = len(x)
        for _ in range(epochs):
            perm = rng.permutation(n_total)
            for start in range(0, n_total, batch):
                idx = perm[start:start + batch]
                xb = x[idx]
                if (history_dropout > 0.0 and history_start is not None
                        and history_count > 0):
                    # Zero the whole previous-decision history block on a
                    # random fraction of training samples each epoch so the
                    # policy cannot rely on self-reinforcing history loops.
                    xb = xb.copy()
                    drop = rng.random(len(idx)) < history_dropout
                    xb[drop, history_start:history_start + history_count] = 0.0
                rb = roles[idx]
                yb = dest_target[idx]
                active = use_dest[idx]
                wb = sample_weights[idx]
                n = len(idx)
                weight_sum = float(wb.sum())
                if weight_sum <= 0.0:
                    continue
                activations, h = self._hidden_forward(xb)
                logits = h @ self.Wr + self.br
                dest = (h @ self.Wd + self.bd).reshape(-1, self.role_count, 2)

                probs = np.exp(logits - logits.max(axis=1, keepdims=True))
                probs /= probs.sum(axis=1, keepdims=True)
                dlogits = probs
                dlogits[np.arange(n), rb] -= 1.0
                dlogits *= (wb / weight_sum)[:, None]

                dpred_dest = np.zeros_like(dest)
                active_count = int(active.sum())
                active_weight = float(wb[active].sum()) if active_count > 0 else 0.0
                if active_count > 0 and active_weight > 0.0:
                    rows = np.where(active)[0]
                    pred_active = dest[rows, rb[rows]]
                    diff = pred_active - yb[rows]
                    # Weighted mean squared error over both offset components.
                    dpred_dest[rows, rb[rows]] = (
                        dest_weight * 2.0 * diff * wb[rows, None]
                        / (active_weight * 2.0)
                    )
                dest_dense = dpred_dest.reshape(n, self.role_count * 2)

                dh_last = dlogits @ self.Wr.T + dest_dense @ self.Wd.T
                head_grads = [
                    h.T @ dlogits,
                    dlogits.sum(axis=0),
                    h.T @ dest_dense,
                    dest_dense.sum(axis=0),
                ]
                layer_grads = [None] * len(self.weights)
                gh = dh_last
                for layer in range(len(self.weights) - 1, -1, -1):
                    h_in = activations[layer]
                    h_out = activations[layer + 1]
                    dz = gh * (1.0 - h_out ** 2)
                    layer_grads[layer] = (
                        h_in.T @ dz,
                        dz.sum(axis=0),
                    )
                    if layer > 0:
                        gh = dz @ self.weights[layer].T
                grads = []
                for dW, db in layer_grads:
                    grads.extend([dW, db])
                grads.extend(head_grads)
                step += 1
                for j, (param, grad) in enumerate(zip(params, grads)):
                    m[j] = 0.9 * m[j] + 0.1 * grad
                    v[j] = 0.999 * v[j] + 0.001 * grad * grad
                    m_hat = m[j] / (1.0 - 0.9 ** step)
                    v_hat = v[j] / (1.0 - 0.999 ** step)
                    param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return self

    def to_dict(self, roles, feature_names, schema="commander_nn2_v4"):
        out = {
            "schema": schema,
            "roles": roles,
            "feature_names": feature_names,
            "input_dim": self.input_dim,
            "hidden": self.hidden,
            "hidden_layers": self.hidden_layers,
        }
        for i, (W, b) in enumerate(zip(self.weights, self.biases), start=1):
            out[f"W{i}"] = W.tolist()
            out[f"b{i}"] = b.tolist()
        out["Wr"] = self.Wr.tolist()
        out["br"] = self.br.tolist()
        out["Wd"] = self.Wd.tolist()
        out["bd"] = self.bd.tolist()
        return out


def stratified_split(roles: np.ndarray, test_fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    train_idx = []
    test_idx = []
    for role in np.unique(roles):
        indices = np.where(roles == role)[0]
        rng.shuffle(indices)
        n_test = max(1, int(round(len(indices) * test_fraction)))
        if len(indices) > 1:
            n_test = min(n_test, len(indices) - 1)
        test_idx.extend(indices[:n_test].tolist())
        train_idx.extend(indices[n_test:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return np.array(train_idx, dtype=np.int64), np.array(test_idx, dtype=np.int64)


def zero_history_block(features: np.ndarray, history_start: int,
                       history_count: int, probability: float, rng) -> np.ndarray:
    """Return a copy with the history block zeroed on sampled rows."""
    out = np.array(features, dtype=np.float64, copy=True)
    if probability <= 0.0 or history_count <= 0:
        return out
    drop = rng.random(len(out)) < probability
    out[drop, history_start:history_start + history_count] = 0.0
    return out


def evaluate(model, x, dest_target, roles, use_dest, role_names):
    h, logits, dest = model.forward(x)
    predicted = logits.argmax(axis=1)
    role_acc = float((predicted == roles).mean()) if len(roles) else 0.0
    per_role = {}
    for idx, name in enumerate(role_names):
        mask = roles == idx
        if mask.any():
            per_role[name] = {
                "samples": int(mask.sum()),
                "accuracy": float((predicted[mask] == idx).mean()),
            }
    active = np.where(use_dest)[0]
    dest_metrics = {}
    if len(active):
        true_role_dest = dest[active, roles[active]]
        pred_role_dest = dest[active, predicted[active]]
        target = dest_target[active]
        true_err = np.linalg.norm((true_role_dest - target) * 16.0, axis=1)
        pred_err = np.linalg.norm((pred_role_dest - target) * 16.0, axis=1)
        dest_metrics = {
            "samples": int(len(active)),
            "oracle_role_mean_blocks": float(true_err.mean()),
            "oracle_role_p95_blocks": float(np.percentile(true_err, 95)),
            "predicted_role_mean_blocks": float(pred_err.mean()),
            "predicted_role_p95_blocks": float(np.percentile(pred_err, 95)),
        }
    return {
        "role_accuracy": role_acc,
        "per_role": per_role,
        "destination": dest_metrics,
    }


def parse_extra_dataset(spec: str):
    """Parse ``path`` or ``path@weight`` into (path, weight)."""
    text = spec.strip()
    if "@" in text:
        path_part, weight_part = text.rsplit("@", 1)
        try:
            return path_part, float(weight_part)
        except ValueError:
            pass
    return text, 1.0


def main():
    parser = argparse.ArgumentParser(description="Train NN commander v2 MLP")
    parser.add_argument("--dataset", default="run/commander_nn2_v4_dataset.json")
    parser.add_argument("--dataset-weight", type=float, default=1.0,
                        help="sample weight applied to the primary --dataset")
    parser.add_argument("--extra-dataset", action="append", default=[],
                        help="additional dataset path or path@weight appended to training")
    parser.add_argument("--out", default="run/commander_weights2_v4.json")
    parser.add_argument("--copy-tools", default="tools/commander/commander_weights2_v4.json")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--hidden-layers", default=None,
                        help="comma-separated hidden widths, e.g. 512,512")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--dest-weight", type=float, default=5.0)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-dropout", type=float, default=0.0,
                        help="zero the previous-decision history block on this fraction of training samples")
    parser.add_argument("--zero-history", action="store_true",
                        help="permanently zero the previous-decision history block (85-100) "
                             "and mark the weights so Java inference zeroes it too")
    args = parser.parse_args()

    dataset_specs = [(args.dataset, args.dataset_weight)]
    for spec in args.extra_dataset:
        dataset_specs.append(parse_extra_dataset(spec))
    datasets = []
    primary_feature_names = None
    primary_schema = None
    roles = []
    seen_roles = set()
    for path_text, weight in dataset_specs:
        loaded = json.loads(Path(path_text).read_text(encoding="utf-8"))
        if primary_feature_names is None:
            primary_feature_names = loaded["feature_names"]
            primary_schema = loaded.get("schema")
        elif loaded["feature_names"] != primary_feature_names:
            raise ValueError(f"feature_names mismatch in {path_text}")
        elif loaded.get("schema") != primary_schema:
            raise ValueError(
                f"schema mismatch in {path_text}: {loaded.get('schema')} vs {primary_schema}")
        for role_name in loaded.get("roles", []):
            if role_name not in seen_roles:
                seen_roles.add(role_name)
                roles.append(role_name)
        datasets.append((path_text, weight, loaded))
    role_to_index = {name: i for i, name in enumerate(roles)}
    feature_names = primary_feature_names
    x_rows = []
    dest_rows = []
    role_rows = []
    use_dest_rows = []
    weight_rows = []
    dataset_usage = []
    for path_text, weight, loaded in datasets:
        count = 0
        for sample in loaded["samples"]:
            role_name = sample["role"]
            if role_name not in role_to_index:
                continue
            x_rows.append(sample["features"])
            dest_rows.append(sample["dest_offset"])
            role_rows.append(role_to_index[role_name])
            use_dest_rows.append(bool(sample.get("use_destination", True)))
            weight_rows.append(float(weight))
            count += 1
        dataset_usage.append({
            "dataset": str(path_text), "weight": float(weight), "samples": count,
            "schema": loaded.get("schema"),
        })
    x = np.array(x_rows, dtype=np.float64)
    dest_target = np.array(dest_rows, dtype=np.float64)
    role_labels = np.array(role_rows, dtype=np.int64)
    use_dest = np.array(use_dest_rows, dtype=bool)
    sample_weights = np.array(weight_rows, dtype=np.float64)

    train_idx, test_idx = stratified_split(role_labels, args.test_fraction, args.seed)
    print(f"schema={primary_schema} feature_count={len(feature_names)} "
          f"samples={len(x)} train={len(train_idx)} heldout={len(test_idx)} "
          f"roles={roles}")
    print("datasets=" + json.dumps(dataset_usage))
    print("weight_sum=" + json.dumps(
        {str(item["dataset"]): item["weight"] for item in dataset_usage}))

    if args.hidden_layers:
        hidden = [int(part.strip()) for part in args.hidden_layers.split(",") if part.strip()]
    else:
        hidden = args.hidden
    history_start = None
    history_count = 0
    outcome_start = None
    outcome_count = 0
    if (primary_schema in ("commander_nn2_v4", "commander_nn2_v5", "commander_nn2_v6",
                           "commander_nn2_v5_unitvec")
            and x.shape[1] >= 101):
        history_start = 85
        history_count = 16
    if primary_schema == "commander_nn2_v6" and x.shape[1] >= 113:
        outcome_start = 109
        outcome_count = 4
    if args.zero_history and history_start is not None and history_count > 0:
        x[:, history_start:history_start + history_count] = 0.0
    model = CommanderMlp2(x.shape[1], hidden, len(roles), seed=args.seed)
    print(f"hidden_layers={model.hidden_layers} history_dropout={args.history_dropout} "
          f"zero_history={args.zero_history} "
          f"history_start={history_start} history_count={history_count} "
          f"outcome_start={outcome_start} outcome_count={outcome_count}")
    model.train(
        x[train_idx], dest_target[train_idx], role_labels[train_idx],
        use_dest[train_idx], epochs=args.epochs, lr=args.lr,
        batch=args.batch, dest_weight=args.dest_weight, seed=args.seed + 1,
        history_start=history_start, history_count=history_count,
        history_dropout=args.history_dropout, sample_weights=sample_weights[train_idx],
    )
    train_metrics = evaluate(
        model, x[train_idx], dest_target[train_idx], role_labels[train_idx],
        use_dest[train_idx], roles,
    )
    heldout_metrics = evaluate(
        model, x[test_idx], dest_target[test_idx], role_labels[test_idx],
        use_dest[test_idx], roles,
    )
    print(f"train_role_acc={train_metrics['role_accuracy']:.4f}")
    print(f"heldout_role_acc={heldout_metrics['role_accuracy']:.4f}")
    print("heldout_per_role=" + json.dumps(heldout_metrics["per_role"]))
    print("heldout_destination=" + json.dumps(heldout_metrics["destination"]))
    zeroed_metrics = None
    if history_start is not None and history_count > 0:
        x_zero = x.copy()
        x_zero[:, history_start:history_start + history_count] = 0.0
        zeroed_metrics = evaluate(
            model, x_zero[test_idx], dest_target[test_idx], role_labels[test_idx],
            use_dest[test_idx], roles,
        )
        print(f"heldout_zeroed_history_role_acc={zeroed_metrics['role_accuracy']:.4f}")
        print("heldout_zeroed_history_destination="
              + json.dumps(zeroed_metrics["destination"]))
    zeroed_outcome_metrics = None
    if outcome_start is not None and outcome_count > 0:
        x_zero_outcome = x.copy()
        x_zero_outcome[:, outcome_start:outcome_start + outcome_count] = 0.0
        zeroed_outcome_metrics = evaluate(
            model, x_zero_outcome[test_idx], dest_target[test_idx],
            role_labels[test_idx], use_dest[test_idx], roles,
        )
        print(f"heldout_zeroed_outcome_role_acc="
              f"{zeroed_outcome_metrics['role_accuracy']:.4f}")
        print("heldout_zeroed_outcome_destination="
              + json.dumps(zeroed_outcome_metrics["destination"]))

    weights = model.to_dict(
        roles, feature_names, primary_schema or "commander_nn2_v4")
    if args.zero_history:
        weights["zero_history_inputs"] = True
    weights["metrics"] = {
        "zero_history_inputs": bool(args.zero_history),
        "train_role_accuracy": train_metrics["role_accuracy"],
        "heldout_role_accuracy": heldout_metrics["role_accuracy"],
        "heldout_per_role": heldout_metrics["per_role"],
        "heldout_destination": heldout_metrics["destination"],
        "train_samples": int(len(train_idx)),
        "heldout_samples": int(len(test_idx)),
        "history_dropout": args.history_dropout,
        "datasets": dataset_usage,
    }
    if zeroed_metrics is not None:
        weights["metrics"]["heldout_zeroed_history_role_accuracy"] = (
            zeroed_metrics["role_accuracy"])
        weights["metrics"]["heldout_zeroed_history_destination"] = (
            zeroed_metrics["destination"])
    if zeroed_outcome_metrics is not None:
        weights["metrics"]["heldout_zeroed_outcome_role_accuracy"] = (
            zeroed_outcome_metrics["role_accuracy"])
        weights["metrics"]["heldout_zeroed_outcome_destination"] = (
            zeroed_outcome_metrics["destination"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(weights), encoding="utf-8")
    print(f"wrote {out}")
    if args.copy_tools:
        copy_path = Path(args.copy_tools)
        copy_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out, copy_path)
        print(f"copied {copy_path}")


if __name__ == "__main__":
    main()
