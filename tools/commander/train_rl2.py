"""Train an RL2-style GRU commander on the verified ctrl trajectory slice.

Reads C:/AIWorkspace/rl2_traj_ctrl.jsonl (first 7993 lines of
run/commander_trajectory.jsonl), reuses tools/commander/export_dataset.py
feature construction, groups samples into per-(scope, squad_slot bucket)
sequences ordered by (tick, decision), appends an episode_boundary feature
(index 109), trains a GRUCell(110, 128) with role + destination heads
(truncated BPTT, chunk 64), and exports Java-compatible weights JSON files.

Usage:
  py tools/commander/train_rl2.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMANDER_DIR = Path(__file__).resolve().parent
if str(COMMANDER_DIR) not in sys.path:
    sys.path.insert(0, str(COMMANDER_DIR))

import export_dataset as ed  # noqa: E402

TRAJ_SLICE = Path(r"C:\AIWorkspace\rl2_traj_ctrl.jsonl")
REF_DATASET = REPO_ROOT / "run" / "par_spatial_v5_dataset.json"
WEIGHTS_DIR = REPO_ROOT / "run"
RESULT_PATH = Path(r"C:\AIWorkspace\rl2_train_result3.json")

ROLES = ["engage-ranged", "retreat", "rally"]
ROLE_INDEX = {role: i for i, role in enumerate(ROLES)}
# Round3 class-weighted CE weights (engage-ranged, retreat, rally).
ROLE_CLASS_WEIGHTS = [1.0, 4.0, 1.0]
INPUT_DIM = 110
HIDDEN_DIM = 128
DEST_WEIGHT = 2.0
EPOCHS_DEFAULT = 100
# Round3: zero the 16-value flat previous-decision history block (85-100)
# in training/eval inputs at all steps; the GRU hidden state supersedes it.
ZERO_HISTORY_INPUTS = True
HISTORY_ZERO_START = 85
HISTORY_ZERO_END = 101  # exclusive: 16 values
BATCH_SEQUENCES = 32
CHUNK_STEPS = 64
GRAD_CLIP = 1.0
LR = 1e-3
SEEDS = (101, 202)
BOUNDARY_TICK_GAP = 120
ADAPTATION_WINDOW_DECISIONS = 5
SEQUENCE_UNIT = "scope+slot"
BOUNDARY_DEFINITION = (
    "episode_boundary=1 iff first step of (scope, round(squad_slot*6)) sequence OR "
    "(previous sample enemies==0 AND current sample enemies>0) OR "
    f"tick gap > {BOUNDARY_TICK_GAP}"
)
EPOCH_TIME_LIMIT_S = 180.0
TOTAL_TIME_BUDGET_S = 40 * 60.0  # both seeds combined


# ---------------------------------------------------------------------------
# Verification + sequence construction
# ---------------------------------------------------------------------------

def verify_slice():
    """Re-export the slice with export_dataset internals and compare to ctrl."""
    ds = ed.export_dataset(TRAJ_SLICE, ed.FEATURE_SCHEMA_V5, 100.0)
    ref = json.loads(REF_DATASET.read_text(encoding="utf-8"))
    max_feature_diff = 0.0
    meta_mismatch = 0
    for a, b in zip(ds["samples"], ref["samples"]):
        if (a["role"] != b["role"] or a["use_destination"] != b["use_destination"]
                or a["dest_offset"] != b["dest_offset"]):
            meta_mismatch += 1
        if a["features"] != b["features"]:
            diff = max(abs(x - y) for x, y in zip(a["features"], b["features"]))
            max_feature_diff = max(max_feature_diff, diff)
    first_equal = ds["samples"][0]["features"] == ref["samples"][0]["features"]
    last_equal = ds["samples"][-1]["features"] == ref["samples"][-1]["features"]
    result = {
        "source_decisions": ds["source_decisions"],
        "excluded_lethal_rows": ds["excluded_lethal_rows"],
        "samples": len(ds["samples"]),
        "skipped_without_materials": ds["skipped_without_materials"],
        "role_distribution": ds["role_distribution"],
        "first_sample_exact": first_equal,
        "last_sample_exact": last_equal,
        "max_feature_diff_all": max_feature_diff,
        "meta_mismatch_all": meta_mismatch,
        "feature_names_equal": ds["feature_names"] == ref["feature_names"],
        "matches_reference": (
            ds["source_decisions"] == ref["source_decisions"]
            and ds["excluded_lethal_rows"] == ref["excluded_lethal_rows"]
            and len(ds["samples"]) == len(ref["samples"])
            and ds["role_distribution"] == ref["role_distribution"]
            and first_equal and last_equal
            and max_feature_diff == 0.0 and meta_mismatch == 0
            and ds["feature_names"] == ref["feature_names"]
        ),
    }
    if not result["matches_reference"]:
        raise RuntimeError("slice verification mismatch: " + json.dumps(result))
    return result


def load_samples_with_metadata():
    """Replicate export_dataset's loop while keeping record/maid metadata.

    Uses only export_dataset helpers so feature construction is identical.
    """
    history_states = {}
    samples = []
    skipped_no_materials = 0
    total_rows = 0
    with TRAJ_SLICE.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            total_rows += 1
            if ed.is_lethal_melee_record(record, 100.0):
                continue
            scope = record.get("scope")
            tick = record.get("tick")
            decision = record.get("decision")
            for maid in record.get("maids", []):
                role = maid.get("role")
                if role not in ed.CANONICAL_ROLES:
                    continue
                maid_id = maid.get("uuid")
                has_materials = "mask" in maid and "candidates" in maid
                base_features = ed._base_features(record, maid) if has_materials else None
                state = history_states.get(maid_id)
                history_features = ed.compute_history_features(state, record, maid, base_features)
                if not has_materials:
                    skipped_no_materials += 1
                else:
                    features = list(base_features)
                    features.extend(history_features)
                    features.extend(ed.build_risk_features(record, maid))
                    dx, dz, use_dest = ed.destination_label(record, maid, role)
                    samples.append({
                        "scope": scope,
                        "uuid": maid_id,
                        "slot_bucket": int(round(float(features[82]) * 6.0)),
                        "enemies": int(ed._enemy_count(record)),
                        "tick": int(tick),
                        "decision": int(decision),
                        "features": features,
                        "role": role,
                        "dest_offset": [dx, dz],
                        "use_destination": bool(use_dest),
                    })
                if maid_id is not None:
                    history_states[maid_id] = ed._update_history_state(
                        state, record, maid, base_features)
    if skipped_no_materials:
        raise RuntimeError(f"unexpected skipped_no_materials={skipped_no_materials}")
    return samples, total_rows


def build_sequences(samples):
    groups = {}
    for sample in samples:
        key = (sample["scope"], sample["slot_bucket"])
        groups.setdefault(key, []).append(sample)
    sequences = []
    boundary_count = 0
    interior_boundary_count = 0
    sample_total = 0
    for key in sorted(groups.keys(), key=lambda k: (str(k[0]), int(k[1]))):
        rows = sorted(groups[key], key=lambda s: (s["tick"], s["decision"]))
        x = np.zeros((len(rows), INPUT_DIM), dtype=np.float32)
        y = np.zeros(len(rows), dtype=np.int64)
        dest = np.zeros((len(rows), 2), dtype=np.float32)
        use = np.zeros(len(rows), dtype=np.float32)
        boundary = np.zeros(len(rows), dtype=np.float32)
        prev_tick = None
        prev_enemies = None
        interior_indices = []
        for i, row in enumerate(rows):
            enemies = int(row["enemies"])
            if prev_tick is None:
                is_boundary = True
            else:
                is_boundary = ((prev_enemies == 0 and enemies > 0)
                               or row["tick"] - prev_tick > BOUNDARY_TICK_GAP)
            prev_tick = row["tick"]
            prev_enemies = enemies
            boundary[i] = 1.0 if is_boundary else 0.0
            if is_boundary:
                boundary_count += 1
                if i > 0:
                    interior_boundary_count += 1
                    interior_indices.append(i)
            x[i, :109] = row["features"]
            if ZERO_HISTORY_INPUTS:
                x[i, HISTORY_ZERO_START:HISTORY_ZERO_END] = 0.0
            x[i, 109] = 1.0 if is_boundary else 0.0
            y[i] = ROLE_INDEX[row["role"]]
            dest[i] = row["dest_offset"]
            use[i] = 1.0 if row["use_destination"] else 0.0
        sample_total += len(rows)
        sequences.append({
            "scope": key[0],
            "slot_bucket": int(key[1]),
            "uuid": rows[0]["uuid"],
            "x": x,
            "y": y,
            "dest": dest,
            "use": use,
            "boundary": boundary,
            "interior_boundary_indices": interior_indices,
            "length": len(rows),
        })
    return sequences, boundary_count, interior_boundary_count, sample_total


def scope_heldout(scope) -> bool:
    digest = hashlib.sha256(str(scope).encode("utf-8")).digest()
    frac = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return frac < 0.2


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class RL2Commander(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden=HIDDEN_DIM, role_count=3):
        super().__init__()
        self.input_dim = input_dim
        self.hidden = hidden
        self.role_count = role_count
        self.gru = nn.GRUCell(input_dim, hidden)
        self.role_head = nn.Linear(hidden, role_count)
        self.dest_head = nn.Linear(hidden, role_count * 2)

    def forward_sequence(self, x, reset_at_boundary=False, h0=None,
                         chunk_steps=None, carry_detached=False):
        """x: [T, B, input_dim] (already padded).

        Returns role_logits [T, B, 3], dest [T, B, 6].
        If reset_at_boundary, hidden is zeroed before steps whose feature 109 == 1.
        """
        T, B, _ = x.shape
        h = torch.zeros(B, self.hidden, dtype=x.dtype, device=x.device) if h0 is None else h0
        logits_out = []
        dest_out = []
        boundary_flags = x[:, :, 109]
        for t in range(T):
            if reset_at_boundary:
                reset_mask = boundary_flags[t].unsqueeze(1) > 0.5
                h = torch.where(reset_mask, torch.zeros_like(h), h)
            h = self.gru(x[t], h)
            logits_out.append(self.role_head(h))
            dest_out.append(self.dest_head(h))
        return torch.stack(logits_out, dim=0), torch.stack(dest_out, dim=0)


def batch_tensors(seqs, device="cpu"):
    max_len = max(s["length"] for s in seqs)
    B = len(seqs)
    x = torch.zeros(max_len, B, INPUT_DIM, dtype=torch.float32, device=device)
    y = torch.zeros(max_len, B, dtype=torch.long, device=device)
    dest = torch.zeros(max_len, B, 2, dtype=torch.float32, device=device)
    use = torch.zeros(max_len, B, dtype=torch.float32, device=device)
    mask = torch.zeros(max_len, B, dtype=torch.float32, device=device)
    lengths = [s["length"] for s in seqs]
    for i, s in enumerate(seqs):
        L = s["length"]
        x[:L, i, :] = torch.from_numpy(s["x"])
        y[:L, i] = torch.from_numpy(s["y"])
        dest[:L, i, :] = torch.from_numpy(s["dest"])
        use[:L, i] = torch.from_numpy(s["use"])
        mask[:L, i] = 1.0
    return x, y, dest, use, mask, lengths


def masked_loss(logits, dest_pred, y, dest, use, mask):
    valid = mask > 0.5
    n_valid = valid.sum().clamp_min(1.0)
    class_weights = torch.tensor(
        ROLE_CLASS_WEIGHTS, dtype=logits.dtype, device=logits.device)
    ce = F.cross_entropy(logits[valid], y[valid], reduction="mean",
                         weight=class_weights)
    # destination MSE on active (use_destination) samples at their target role
    dest3 = dest_pred.view(dest_pred.shape[0], dest_pred.shape[1],
                          3, 2)
    role_idx = y.clamp_min(0)
    gather_idx = role_idx.unsqueeze(-1).unsqueeze(-1).expand(
        dest3.shape[0], dest3.shape[1], 1, 2)
    pred_selected = dest3.gather(2, gather_idx).squeeze(2)  # [T, B, 2]
    active = valid & (use > 0.5)
    n_active = (active.sum().float() * 2.0).clamp_min(1.0)
    diff = (pred_selected - dest)[active]
    if diff.numel() > 0:
        mse = (diff * diff).sum() / n_active
    else:
        mse = torch.zeros((), dtype=torch.float32, device=logits.device)
    loss = ce + DEST_WEIGHT * mse
    return loss, ce.detach(), mse.detach(), int(n_valid.item())


def adaptation_keep(seqs, window=ADAPTATION_WINDOW_DECISIONS):
    """Boolean step masks for decisions within ``window`` decisions after an
    interior boundary. The boundary-flagged decision itself is the first
    decision after the boundary, so the window covers offsets 0..window-1."""
    keeps = []
    for seq in seqs:
        length = seq["length"]
        keep = np.zeros(length, dtype=bool)
        for index in seq["interior_boundary_indices"]:
            keep[index:min(length, index + window)] = True
        keeps.append(keep)
    return keeps


def evaluate(model, seqs, reset_at_boundary, step_keep=None):
    model.eval()
    correct = 0
    total = 0
    role_correct = Counter()
    role_total = Counter()
    ce_sum = 0.0
    weighted_ce_sum = 0.0
    class_norm = 0.0
    dest_sq = 0.0
    dest_n = 0
    with torch.no_grad():
        for start in range(0, len(seqs), BATCH_SEQUENCES):
            batch = seqs[start:start + BATCH_SEQUENCES]
            x, y, dest, use, mask, _ = batch_tensors(batch)
            logits, dest_pred = model.forward_sequence(
                x, reset_at_boundary=reset_at_boundary)
            if step_keep is None:
                valid = mask > 0.5
            else:
                keep_t = torch.zeros_like(mask, dtype=torch.bool)
                for i, seq in enumerate(batch):
                    length = seq["length"]
                    keep_t[:length, i] = torch.from_numpy(
                        step_keep[start + i].astype(bool))
                valid = keep_t
            logits_valid = logits[valid]
            y_valid = y[valid]
            loss_ce = F.cross_entropy(logits_valid, y_valid, reduction="sum")
            ce_sum += float(loss_ce.item())
            weighted_ce = F.cross_entropy(
                logits_valid, y_valid, reduction="sum",
                weight=torch.tensor(ROLE_CLASS_WEIGHTS, dtype=logits.dtype,
                                    device=logits.device))
            weighted_ce_sum += float(weighted_ce.item())
            class_norm += float(sum(
                ROLE_CLASS_WEIGHTS[int(label)] for label in y_valid.tolist()))
            preds = logits_valid.argmax(dim=1)
            eq = preds == y_valid
            correct += int(eq.sum().item())
            total += int(y_valid.numel())
            for label in range(3):
                sel = y_valid == label
                role_total[label] += int(sel.sum().item())
                role_correct[label] += int((eq & sel).sum().item())
            dest3 = dest_pred.view(dest_pred.shape[0], dest_pred.shape[1], 3, 2)
            gather_idx = y.unsqueeze(-1).unsqueeze(-1).expand(
                dest3.shape[0], dest3.shape[1], 1, 2)
            pred_selected = dest3.gather(2, gather_idx).squeeze(2)
            active = valid & (use > 0.5)
            if active.any():
                d = (pred_selected - dest)[active]
                dest_sq += float((d * d).sum().item())
                dest_n += int(d.numel())
    return {
        "accuracy": correct / max(1, total),
        "ce": ce_sum / max(1, total),
        "class_weighted_ce": weighted_ce_sum / max(1.0, class_norm),
        "dest_mse": dest_sq / max(1, dest_n),
        "dest_weighted_mse": DEST_WEIGHT * dest_sq / max(1, dest_n),
        "total_loss": ce_sum / max(1, total) + DEST_WEIGHT * dest_sq / max(1, dest_n),
        "samples": total,
        "per_role_accuracy": {
            ROLES[i]: (role_correct[i] / role_total[i] if role_total[i] else None)
            for i in range(3)
        },
        "per_role_support": {ROLES[i]: role_total[i] for i in range(3)},
    }


def train_model(train_seqs, heldout_seqs, seed, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = RL2Commander()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-5)

    epoch_times = []
    history = []
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(train_seqs))
        total_loss = 0.0
        total_batches = 0
        for start in range(0, len(order), BATCH_SEQUENCES):
            batch = [train_seqs[int(i)] for i in order[start:start + BATCH_SEQUENCES]]
            x, y, dest, use, mask, lengths = batch_tensors(batch)
            max_len = x.shape[0]
            optimizer.zero_grad()
            h = torch.zeros(len(batch), HIDDEN_DIM, dtype=torch.float32)
            batch_loss_val = 0.0
            chunk_count = 0
            for c_start in range(0, max_len, CHUNK_STEPS):
                c_end = min(c_start + CHUNK_STEPS, max_len)
                # Slice chunk and forward with carried hidden.
                xc = x[c_start:c_end]
                h = h.detach()
                logits_list = []
                dest_list = []
                for t in range(xc.shape[0]):
                    h = model.gru(xc[t], h)
                    logits_list.append(model.role_head(h))
                    dest_list.append(model.dest_head(h))
                logits_c = torch.stack(logits_list, dim=0)
                dest_c = torch.stack(dest_list, dim=0)
                loss, ce, mse, n_valid = masked_loss(
                    logits_c, dest_c,
                    y[c_start:c_end], dest[c_start:c_end], use[c_start:c_end],
                    mask[c_start:c_end])
                loss.backward()
                h = h.detach()
                batch_loss_val += float(loss.item())
                chunk_count += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            total_loss += batch_loss_val / max(1, chunk_count)
            total_batches += 1
        scheduler.step()
        dt = time.time() - t0
        epoch_times.append(dt)
        mean_loss = total_loss / max(1, total_batches)
        history.append({"epoch": epoch + 1, "loss": mean_loss,
                        "lr": optimizer.param_groups[0]["lr"],
                        "seconds": dt})
        if epoch == 0:
            print(f"[seed {seed}] epoch 1 loss={mean_loss:.4f} ({dt:.1f}s)", flush=True)
        elif (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(f"[seed {seed}] epoch {epoch + 1}/{epochs} loss={mean_loss:.4f} "
                  f"lr={optimizer.param_groups[0]['lr']:.6f} ({dt:.1f}s)", flush=True)
    heldout_adapt_keep = adaptation_keep(heldout_seqs)
    metrics = {
        "train_carry": evaluate(model, train_seqs, reset_at_boundary=False),
        "train_reset": evaluate(model, train_seqs, reset_at_boundary=True),
        "heldout_carry": evaluate(model, heldout_seqs, reset_at_boundary=False),
        "heldout_reset": evaluate(model, heldout_seqs, reset_at_boundary=True),
        "heldout_carry_adaptation": evaluate(
            model, heldout_seqs, reset_at_boundary=False,
            step_keep=heldout_adapt_keep),
        "heldout_reset_adaptation": evaluate(
            model, heldout_seqs, reset_at_boundary=True,
            step_keep=heldout_adapt_keep),
        "adaptation_window_decisions": ADAPTATION_WINDOW_DECISIONS,
        "adaptation_subset_definition": (
            "heldout steps at offsets 0.."
            f"{ADAPTATION_WINDOW_DECISIONS - 1} decisions after an interior "
            "episode boundary (the boundary-flagged decision is offset 0)"),
        "rl2_sequence_unit": SEQUENCE_UNIT,
        "episode_boundary_definition": BOUNDARY_DEFINITION,
        "zero_history_inputs": ZERO_HISTORY_INPUTS,
        "history_zeroed_feature_indices": [HISTORY_ZERO_START, HISTORY_ZERO_END - 1],
        "class_weights": dict(zip(ROLES, ROLE_CLASS_WEIGHTS)),
        "class_weighting": "weighted CE used for training loss; evaluation reports unweighted ce and class_weighted_ce",
        "dest_weight": DEST_WEIGHT,
        "learning_rate": LR,
        "lr_schedule": "cosine (eta_min=1e-5)",
        "grad_clip": GRAD_CLIP,
        "batch_sequences": BATCH_SEQUENCES,
        "chunk_steps": CHUNK_STEPS,
        "epochs_requested": epochs,
        "epochs_completed": len(epoch_times),
        "epoch_times_seconds": epoch_times,
        "mean_epoch_seconds": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "final_train_loss": history[-1]["loss"] if history else None,
        "history": history,
    }
    return model, metrics


# ---------------------------------------------------------------------------
# Export + parity self-check (numpy GRU matching Java equations)
# ---------------------------------------------------------------------------

def export_dict(model, seed, metrics, reset_per_episode=False):
    gru = model.gru
    with torch.no_grad():
        w_ih = gru.weight_ih.detach().cpu().numpy().astype(np.float64)  # [3H, I]
        w_hh = gru.weight_hh.detach().cpu().numpy().astype(np.float64)  # [3H, H]
        b_ih = gru.bias_ih.detach().cpu().numpy().astype(np.float64)    # [3H]
        b_hh = gru.bias_hh.detach().cpu().numpy().astype(np.float64)    # [3H]
        wr = model.role_head.weight.detach().cpu().numpy().astype(np.float64).T  # [H, 3]
        br = model.role_head.bias.detach().cpu().numpy().astype(np.float64)
        wd = model.dest_head.weight.detach().cpu().numpy().astype(np.float64).T  # [H, 6]
        bd = model.dest_head.bias.detach().cpu().numpy().astype(np.float64)
    H = HIDDEN_DIM
    out = {
        "arch": "gru_rl2",
        "schema": ed.FEATURE_SCHEMA_V5,
        "input_dim": INPUT_DIM,
        "roles": ROLES,
        "feature_names": ed.V5_FEATURE_NAMES + ["episode_boundary"],
        "gru_hidden": H,
        "W_ir": w_ih[0:H].T.tolist(),
        "W_iz": w_ih[H:2 * H].T.tolist(),
        "W_in": w_ih[2 * H:3 * H].T.tolist(),
        "b_ir": b_ih[0:H].tolist(),
        "b_iz": b_ih[H:2 * H].tolist(),
        "b_in": b_ih[2 * H:3 * H].tolist(),
        "U_hr": w_hh[0:H].T.tolist(),
        "U_hz": w_hh[H:2 * H].T.tolist(),
        "U_hn": w_hh[2 * H:3 * H].T.tolist(),
        "b_hr": b_hh[0:H].tolist(),
        "b_hz": b_hh[H:2 * H].tolist(),
        "b_hn": b_hh[2 * H:3 * H].tolist(),
        "Wr": wr.tolist(),
        "br": br.tolist(),
        "Wd": wd.tolist(),
        "bd": bd.tolist(),
        "rl2_reset_per_episode": bool(reset_per_episode),
        "zero_history_inputs": ZERO_HISTORY_INPUTS,
        "seed": seed,
        "metrics": metrics,
    }
    return out


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def numpy_forward(weights, x, reset_at_boundary=False):
    W_ir = np.asarray(weights["W_ir"], dtype=np.float64)
    W_iz = np.asarray(weights["W_iz"], dtype=np.float64)
    W_in = np.asarray(weights["W_in"], dtype=np.float64)
    b_ir = np.asarray(weights["b_ir"], dtype=np.float64)
    b_iz = np.asarray(weights["b_iz"], dtype=np.float64)
    b_in = np.asarray(weights["b_in"], dtype=np.float64)
    U_hr = np.asarray(weights["U_hr"], dtype=np.float64)
    U_hz = np.asarray(weights["U_hz"], dtype=np.float64)
    U_hn = np.asarray(weights["U_hn"], dtype=np.float64)
    b_hr = np.asarray(weights["b_hr"], dtype=np.float64)
    b_hz = np.asarray(weights["b_hz"], dtype=np.float64)
    b_hn = np.asarray(weights["b_hn"], dtype=np.float64)
    Wr = np.asarray(weights["Wr"], dtype=np.float64)
    br = np.asarray(weights["br"], dtype=np.float64)
    H = int(weights["gru_hidden"])
    h = np.zeros(H, dtype=np.float64)
    logits = []
    dests = []
    zero_history = bool(weights.get("zero_history_inputs", False))
    for t in range(x.shape[0]):
        xt = np.array(x[t], dtype=np.float64, copy=True)
        if zero_history and xt.shape[0] >= HISTORY_ZERO_END:
            xt[HISTORY_ZERO_START:HISTORY_ZERO_END] = 0.0
        if reset_at_boundary and xt[109] > 0.5:
            h = np.zeros(H, dtype=np.float64)
        r = _sigmoid(xt @ W_ir + b_ir + h @ U_hr + b_hr)
        z = _sigmoid(xt @ W_iz + b_iz + h @ U_hz + b_hz)
        n = np.tanh(xt @ W_in + b_in + r * (h @ U_hn + b_hn))
        h = (1.0 - z) * n + z * h
        logits.append(h @ Wr + br)
        dests.append(h @ np.asarray(weights["Wd"]) + np.asarray(weights["bd"]))
    return np.stack(logits, axis=0), np.stack(dests, axis=0)


def torch_from_weights(weights):
    """Build a double-precision torch GRUCell model from exported JSON."""
    H = int(weights["gru_hidden"])
    model = RL2Commander().double()
    with torch.no_grad():
        W_ir = torch.tensor(weights["W_ir"], dtype=torch.float64).T
        W_iz = torch.tensor(weights["W_iz"], dtype=torch.float64).T
        W_in = torch.tensor(weights["W_in"], dtype=torch.float64).T
        model.gru.weight_ih.copy_(torch.cat([W_ir, W_iz, W_in], dim=0))
        U_hr = torch.tensor(weights["U_hr"], dtype=torch.float64).T
        U_hz = torch.tensor(weights["U_hz"], dtype=torch.float64).T
        U_hn = torch.tensor(weights["U_hn"], dtype=torch.float64).T
        model.gru.weight_hh.copy_(torch.cat([U_hr, U_hz, U_hn], dim=0))
        model.gru.bias_ih.copy_(torch.tensor(
            weights["b_ir"] + weights["b_iz"] + weights["b_in"], dtype=torch.float64))
        model.gru.bias_hh.copy_(torch.tensor(
            weights["b_hr"] + weights["b_hz"] + weights["b_hn"], dtype=torch.float64))
        model.role_head.weight.copy_(torch.tensor(weights["Wr"], dtype=torch.float64).T)
        model.role_head.bias.copy_(torch.tensor(weights["br"], dtype=torch.float64))
        model.dest_head.weight.copy_(torch.tensor(weights["Wd"], dtype=torch.float64).T)
        model.dest_head.bias.copy_(torch.tensor(weights["bd"], dtype=torch.float64))
    model.eval()
    return model


def parity_check(weights, seq, reset_at_boundary=False):
    x_np = seq["x"].astype(np.float64)
    np_logits, np_dest = numpy_forward(weights, x_np, reset_at_boundary=reset_at_boundary)
    torch_model = torch_from_weights(weights)
    with torch.no_grad():
        x_t = torch.from_numpy(seq["x"]).double().unsqueeze(1)  # [T,1,110]
        t_logits, t_dest = torch_model.forward_sequence(
            x_t, reset_at_boundary=reset_at_boundary)
        t_logits = t_logits[:, 0, :].numpy()
        t_dest = t_dest[:, 0, :].numpy()
    role_diff = float(np.max(np.abs(np_logits - t_logits)))
    dest_diff = float(np.max(np.abs(np_dest - t_dest)))
    return role_diff, dest_diff


def sha256_file(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t_all = time.time()
    verification = verify_slice()
    print("slice verification:", json.dumps(verification), flush=True)

    samples, total_rows = load_samples_with_metadata()
    sequences, boundary_count, interior_boundary_count, sample_total = build_sequences(samples)
    reference_total = verification["samples"]
    lengths = np.array([s["length"] for s in sequences], dtype=np.int64)
    dropped = reference_total - sample_total
    if dropped != 0 or sample_total != 19802:
        raise RuntimeError(f"grouping dropped samples: sample_total={sample_total} "
                           f"reference={reference_total}")

    scopes = sorted({s["scope"] for s in sequences}, key=str)
    heldout_scopes = sorted([s for s in scopes if scope_heldout(s)], key=str)
    train_scopes = [s for s in scopes if s not in heldout_scopes]
    train_seqs = [s for s in sequences if s["scope"] not in heldout_scopes]
    heldout_seqs = [s for s in sequences if s["scope"] in heldout_scopes]
    if not heldout_seqs or not train_seqs:
        raise RuntimeError("scope split produced empty side")

    percentiles = {
        "min": int(lengths.min()),
        "p25": float(np.percentile(lengths, 25)),
        "p50": float(np.percentile(lengths, 50)),
        "p75": float(np.percentile(lengths, 75)),
        "p90": float(np.percentile(lengths, 90)),
        "p95": float(np.percentile(lengths, 95)),
        "max": int(lengths.max()),
        "mean": float(lengths.mean()),
        "std": float(lengths.std()),
    }
    heldout_adapt_keep = adaptation_keep(heldout_seqs)
    interior_boundary_sequences = sum(
        1 for s in sequences if s["interior_boundary_indices"])
    sequence_stats = {
        "sequence_unit": SEQUENCE_UNIT,
        "episode_boundary_definition": BOUNDARY_DEFINITION,
        "sequence_count": len(sequences),
        "slot_bucket_counts": dict(Counter(
            s["slot_bucket"] for s in sequences)),
        "length_percentiles": percentiles,
        "boundary_count": boundary_count,
        "interior_boundary_count": interior_boundary_count,
        "sequences_with_interior_boundary": interior_boundary_sequences,
        "heldout_interior_boundary_count": sum(
            len(s["interior_boundary_indices"]) for s in heldout_seqs),
        "heldout_adaptation_steps": int(sum(
            int(k.sum()) for k in heldout_adapt_keep)),
        "samples_total": sample_total,
        "samples_reference": reference_total,
        "samples_dropped": dropped,
        "scopes_total": len(scopes),
        "train_scope_count": len(train_scopes),
        "heldout_scope_count": len(heldout_scopes),
        "train_scopes": train_scopes,
        "heldout_scopes": heldout_scopes,
        "train_sequence_count": len(train_seqs),
        "heldout_sequence_count": len(heldout_seqs),
        "train_samples": sum(s["length"] for s in train_seqs),
        "heldout_samples": sum(s["length"] for s in heldout_seqs),
        "role_counts": dict(Counter(
            ROLES[int(v)] for s in sequences for v in s["y"])),
        "boundary_fraction": boundary_count / sample_total,
        "interior_boundary_fraction": interior_boundary_count / sample_total,
        "long_sequences_gt_chunk": int((lengths > CHUNK_STEPS).sum()),
    }
    print("sequence stats:", json.dumps(sequence_stats, default=str), flush=True)

    result = {
        "verification": verification,
        "sequence_stats": sequence_stats,
        "config": {
            "input_dim": INPUT_DIM,
            "gru_hidden": HIDDEN_DIM,
            "roles": ROLES,
            "epochs_default": EPOCHS_DEFAULT,
            "batch_sequences": BATCH_SEQUENCES,
            "chunk_steps": CHUNK_STEPS,
            "dest_weight": DEST_WEIGHT,
            "class_weights": dict(zip(ROLES, ROLE_CLASS_WEIGHTS)),
            "zero_history_inputs": ZERO_HISTORY_INPUTS,
            "history_zero_range": [HISTORY_ZERO_START, HISTORY_ZERO_END],
            "lr": LR,
            "grad_clip": GRAD_CLIP,
            "seeds": list(SEEDS),
            "boundary_tick_gap": BOUNDARY_TICK_GAP,
            "split": "sha256(scope) first 8 bytes / 2^64 < 0.2",
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cpu_threads": torch.get_num_threads(),
        },
        "seeds": {},
    }

    # Determine epochs, respecting time limits. Run seed 101 first, time epoch 1;
    # if slower than 3 minutes reduce epochs to fit the total budget.
    epochs = EPOCHS_DEFAULT
    for seed_idx, seed in enumerate(SEEDS):
        if seed_idx == 1:
            elapsed_total = time.time() - t_all
            remaining = max(60.0, TOTAL_TIME_BUDGET_S - elapsed_total)
            # Reserve half the remaining budget conservatively for this seed.
            est_epoch = result["seeds"][str(SEEDS[0])]["metrics"]["mean_epoch_seconds"]
            max_epochs_for_budget = max(1, int((remaining * 0.9) / max(est_epoch, 1e-6)))
            epochs = min(epochs, max_epochs_for_budget)
            if epochs < EPOCHS_DEFAULT:
                result["config"]["epochs_reduced_note"] = (
                    f"seed {seed} epochs reduced to {epochs} to respect time budget")
        model, metrics = train_model(train_seqs, heldout_seqs, seed, epochs)
        first_epoch_s = metrics["epoch_times_seconds"][0]
        if first_epoch_s > EPOCH_TIME_LIMIT_S and len(metrics["epoch_times_seconds"]) > 1:
            result["config"]["epoch_slow_note"] = (
                f"seed {seed} epoch 1 took {first_epoch_s:.1f}s > "
                f"{EPOCH_TIME_LIMIT_S:.0f}s limit")
        metrics["first_epoch_seconds"] = first_epoch_s
        weights = export_dict(model, seed, metrics, reset_per_episode=False)
        path = WEIGHTS_DIR / f"rl2b_s{seed}.json"
        path.write_text(json.dumps(weights), encoding="utf-8")
        weight_files = [path]
        reset_path = None
        if seed == 101:
            reset_weights = export_dict(model, seed, metrics, reset_per_episode=True)
            reset_path = WEIGHTS_DIR / f"rl2b_s{seed}_reset.json"
            reset_path.write_text(json.dumps(reset_weights), encoding="utf-8")
            weight_files.append(reset_path)
        # Reload from disk to make sure parity uses exactly what was exported.
        loaded = json.loads(path.read_text(encoding="utf-8"))
        probe = heldout_seqs[0]
        carry_diff_role, carry_diff_dest = parity_check(
            loaded, probe, reset_at_boundary=False)
        reset_diff_role, reset_diff_dest = parity_check(
            loaded, probe, reset_at_boundary=True)
        parity = {
            "probe_sequence": {"scope": str(probe["scope"]),
                               "slot_bucket": int(probe["slot_bucket"]),
                               "uuid": str(probe["uuid"]),
                               "length": probe["length"]},
            "carry_role_logits_max_abs_diff": carry_diff_role,
            "carry_dest_max_abs_diff": carry_diff_dest,
            "reset_role_logits_max_abs_diff": reset_diff_role,
            "reset_dest_max_abs_diff": reset_diff_dest,
            "passed": (carry_diff_role < 1e-5 and reset_diff_role < 1e-5
                       and carry_diff_dest < 1e-5 and reset_diff_dest < 1e-5),
        }
        print(f"[seed {seed}] parity: role_carry={carry_diff_role:.3e} "
              f"role_reset={reset_diff_role:.3e} passed={parity['passed']}", flush=True)
        if not parity["passed"]:
            raise RuntimeError(f"parity check failed for seed {seed}: {parity}")
        seed_entry = {
            "seed": seed,
            "metrics": metrics,
            "parity": parity,
            "files": [
                {"path": str(p), "size_bytes": p.stat().st_size,
                 "sha256": sha256_file(p)}
                for p in weight_files
            ],
        }
        result["seeds"][str(seed)] = seed_entry
        carry = metrics["heldout_carry"]["accuracy"]
        reset = metrics["heldout_reset"]["accuracy"]
        print(f"[seed {seed}] heldout carry acc={carry:.4f} "
              f"reset acc={reset:.4f}", flush=True)
        # Persist intermediate results as we go.
        RESULT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    result["total_seconds"] = time.time() - t_all
    RESULT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("wrote", RESULT_PATH, "in", round(result["total_seconds"], 1), "s", flush=True)


if __name__ == "__main__":
    main()
