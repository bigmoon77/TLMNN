"""OG-PPO fine-tuning for the NN2 commander.

Adds K option heads with zero-initialized gated low-rank corrections to the
existing role and destination heads, records full behavior probabilities
(option + role + destination), and trains with PPO, KL anchoring toward the
initial checkpoint, entropy regularization, load-balancing, state-cluster
stratified batches, and coverage diagnostics.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_nn2 import CommanderMlp2  # noqa: E402
from train_ppo_nn2 import (  # noqa: E402
    ValueNet, allowed_role_mask, compute_gae, copy_inference_flags,
    extract_features, gaussian_logprob, iter_lines, load_actor,
    load_episode_rows, mask_log_softmax, stall_engage_bonus_from_metadata,
)

DEFAULT_OPTIONS = 4
DEFAULT_RANK = 2
DEFAULT_OPTION_EPSILON = 0.2


def attach_option_head(actor: CommanderMlp2, checkpoint: dict | None = None,
                       num_options: int = DEFAULT_OPTIONS,
                       rank: int = DEFAULT_RANK, seed: int = 0):
    """Attach OG-PPO option parameters to an actor, expanding legacy weights."""
    if checkpoint is not None and isinstance(checkpoint.get("ogppo"), dict):
        og = checkpoint["ogppo"]
        K = int(og["num_options"])
        r = int(og["rank"])
        hidden = actor.hidden
        R = actor.role_count

        def arr(name, shape):
            a = np.asarray(og[name], dtype=np.float64)
            if a.shape != shape:
                raise ValueError(f"ogppo {name} shape {a.shape} != expected {shape}")
            return a

        params = {
            "option_weights": arr("option_weights", (hidden, K)),
            "option_bias": np.asarray(og["option_bias"], dtype=np.float64).copy(),
            "option_gate": np.asarray([float(og["option_gate"])], dtype=np.float64),
            "role_u": arr("role_u", (hidden, r)),
            "role_v": arr("role_v", (K, r, R)),
            "dest_u": arr("dest_u", (hidden, r)),
            "dest_v": arr("dest_v", (K, r, R * 2)),
            "option_epsilon": float(og.get("option_epsilon", DEFAULT_OPTION_EPSILON)),
            "option_temperature": float(og.get("option_temperature", 1.0)),
        }
        if params["option_bias"].shape != (K,):
            raise ValueError("ogppo option_bias shape mismatch")
        if "state_clusters" in og:
            params["state_clusters"] = og["state_clusters"]
        actor.ogppo = params
        return actor
    rng = np.random.default_rng(seed)
    hidden = actor.hidden
    R = actor.role_count
    K = int(num_options)
    r = int(rank)
    actor.ogppo = {
        "option_weights": rng.normal(0.0, 0.5 / math.sqrt(max(1, hidden)), (hidden, K)),
        "option_bias": np.zeros(K, dtype=np.float64),
        "option_gate": np.array([0.0], dtype=np.float64),
        "role_u": rng.normal(0.0, 1.0 / math.sqrt(max(1, hidden)), (hidden, r)),
        "role_v": rng.normal(0.0, 0.1 / math.sqrt(max(1, r)), (K, r, R)),
        "dest_u": rng.normal(0.0, 1.0 / math.sqrt(max(1, hidden)), (hidden, r)),
        "dest_v": rng.normal(0.0, 0.1 / math.sqrt(max(1, r)), (K, r, R * 2)),
        "option_epsilon": DEFAULT_OPTION_EPSILON,
        "option_temperature": 1.0,
    }
    return actor


def option_forward(actor: CommanderMlp2, x: np.ndarray, options=None):
    """Evaluate option logits and option-conditioned role/destination heads."""
    op = actor.ogppo
    _, h = actor._hidden_forward(x)
    base_role = h @ actor.Wr + actor.br
    base_dest = h @ actor.Wd + actor.bd
    opt_logits = h @ op["option_weights"] + op["option_bias"]
    if options is None:
        options = np.argmax(opt_logits, axis=1)
    options = np.asarray(options, dtype=np.int64)
    gate = float(op["option_gate"][0])
    if gate == 0.0:
        role_corr = np.zeros_like(base_role)
        dest_corr = np.zeros_like(base_dest)
    else:
        a_r = h @ op["role_u"]
        a_d = h @ op["dest_u"]
        role_corr = gate * np.einsum("nl,nlr->nr", a_r, op["role_v"][options])
        dest_corr = gate * np.einsum("nl,nlr->nr", a_d, op["dest_v"][options])
    return {
        "h": h,
        "opt_logits": opt_logits,
        "base_role": base_role,
        "base_dest": base_dest,
        "role_logits": base_role + role_corr,
        "dest_flat": base_dest + dest_corr,
        "options": options,
        "role_corr": role_corr,
        "dest_corr": dest_corr,
    }


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)


def option_behavior(opt_logits: np.ndarray, options: np.ndarray,
                    epsilon: np.ndarray, temperature: np.ndarray):
    K = opt_logits.shape[1]
    t = np.maximum(temperature, 1e-6)
    scaled = opt_logits / t[:, None]
    q = _softmax_rows(scaled)
    selected = q[np.arange(len(options)), options]
    eps = np.clip(epsilon, 0.0, 1.0)
    mixed = (1.0 - eps) * selected + eps / K
    logp = np.log(np.maximum(mixed, 1e-300))
    mix_scale = (1.0 - eps) * selected / np.maximum(mixed, 1e-300)
    log_q = np.log(np.maximum(q, 1e-300))
    entropy = -np.sum(q * log_q, axis=1)
    return q, logp, mix_scale, entropy, log_q


def collect_ogppo_data(trajectory_path: Path, episodes_path: Path,
                       actor: CommanderMlp2, roles: list[str],
                       start_line: int | None, end_line: int | None,
                       episode_start_line: int | None,
                       episode_end_line: int | None,
                       default_temperature: float, dest_sigma: float,
                       zero_history: bool = False):
    episode_by_key, _ = load_episode_rows(
        episodes_path, episode_start_line, episode_end_line)
    transitions = defaultdict(list)
    episode_interval_sum = defaultdict(float)
    seen_episode_keys = set()
    rows_used = 0
    skipped = defaultdict(int)
    input_dim = actor.input_dim
    role_to_index = {name: i for i, name in enumerate(roles)}
    for _, line in iter_lines(trajectory_path, start_line, end_line):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            skipped["invalid_json"] += 1
            continue
        if not isinstance(record, dict):
            skipped["not_object"] += 1
            continue
        rows_used += 1
        scope = str(record.get("scope"))
        try:
            episode = int(record.get("episode"))
        except (TypeError, ValueError):
            skipped["no_episode"] += 1
            continue
        key_ep = (scope, episode)
        seen_episode_keys.add(key_ep)
        reward_comp = record.get("rewardV1Components")
        if not isinstance(reward_comp, dict) or "total" not in reward_comp:
            reward_comp = record.get("rewardComponents") or {}
        interval_reward = float(reward_comp.get("total", 0.0) or 0.0)
        if not math.isfinite(interval_reward):
            interval_reward = 0.0
        episode_interval_sum[key_ep] += interval_reward
        tick = float(record.get("tick", 0) or 0)
        decision = int(record.get("decision", 0) or 0)
        record_temp = float(record.get("explorationTemperature", default_temperature)
                            or default_temperature)
        if record_temp <= 0.0:
            record_temp = default_temperature if default_temperature > 0 else 1.0
        record_epsilon = float(record.get("explorationEpsilon", 0.0) or 0.0)
        record_epsilon = max(0.0, min(1.0, record_epsilon))
        opt_epsilon = float(record.get("explorationOptionEpsilon", 0.0) or 0.0)
        opt_epsilon = max(0.0, min(1.0, opt_epsilon))
        opt_temp = float(record.get("optionTemperature", 1.0) or 1.0)
        if opt_temp <= 0.0:
            opt_temp = 1.0
        maids = record.get("maids") or []
        for maid in maids:
            role = maid.get("role")
            if role not in role_to_index:
                skipped["unknown_role"] += 1
                continue
            features = extract_features(maid, input_dim)
            if features is None:
                skipped["no_features"] += 1
                continue
            if zero_history and len(features) >= 101:
                features = features.copy()
                features[85:101] = 0.0
            allowed = allowed_role_mask(record, maid, roles)
            action_role = role_to_index[role]
            if not allowed[action_role]:
                allowed[action_role] = True
            temp = float(maid.get("explorationTemperature", record_temp) or record_temp)
            if temp <= 0.0:
                temp = default_temperature if default_temperature > 0 else 1.0
            old_role_logprob = maid.get("roleLogprob")
            old_dest_logprob = maid.get("destLogprob")
            has_option = "option" in maid and maid.get("option") is not None
            try:
                option = int(maid.get("option", 0)) if has_option else 0
            except (TypeError, ValueError):
                option = 0
            old_option_logprob = maid.get("optionLogprob")
            dest_offset = maid.get("destOffset")
            if isinstance(dest_offset, list) and len(dest_offset) >= 2:
                dest_action = np.asarray(dest_offset[:2], dtype=np.float64)
            else:
                dest = maid.get("dest")
                pos = maid.get("pos") or [0.0, 0.0, 0.0]
                if isinstance(dest, list) and len(dest) >= 3:
                    dest_action = np.asarray([
                        (float(dest[0]) - float(pos[0])) / 16.0,
                        (float(dest[2]) - float(pos[2])) / 16.0,
                    ], dtype=np.float64)
                else:
                    dest_action = np.zeros(2, dtype=np.float64)
            transition = {
                "scope": scope, "episode": episode, "tick": tick,
                "decision": decision, "maid": str(maid.get("uuid")),
                "features": features, "role": action_role,
                "allowed": allowed, "temperature": temp,
                "epsilon": record_epsilon,
                "dest_action": dest_action,
                "old_role_logprob": None if old_role_logprob is None
                else float(old_role_logprob),
                "old_dest_logprob": None if old_dest_logprob is None
                else float(old_dest_logprob),
                "option": option,
                "option_epsilon": opt_epsilon,
                "option_temperature": opt_temp,
                "has_option": has_option,
                "old_option_logprob": None if old_option_logprob is None
                else float(old_option_logprob),
                "reward": interval_reward,
            }
            transitions[(scope, episode, transition["maid"])].append(transition)

    need = [t for seq in transitions.values() for t in seq
            if t["old_role_logprob"] is None or t["old_dest_logprob"] is None
            or (t["has_option"] and t["old_option_logprob"] is None)]
    if need:
        x_need = np.asarray([t["features"] for t in need], dtype=np.float64)
        opts = np.asarray([t["option"] for t in need], dtype=np.int64)
        fwd = option_forward(actor, x_need, options=opts)
        for i, t in enumerate(need):
            if t["has_option"] and t["old_option_logprob"] is None:
                _, logp_o, _, _, _ = option_behavior(
                    fwd["opt_logits"][i:i + 1], opts[i:i + 1],
                    np.asarray([t["option_epsilon"]]),
                    np.asarray([t["option_temperature"]]))
                t["old_option_logprob"] = float(logp_o[0])
            if t["old_role_logprob"] is None:
                masks = np.asarray([t["allowed"]], dtype=bool)
                _, logp = mask_log_softmax(
                    fwd["role_logits"][i:i + 1], masks, t["temperature"])
                t["old_role_logprob"] = float(logp[0, t["role"]])
            if t["old_dest_logprob"] is None:
                raw_means = np.clip(
                    fwd["dest_flat"][i:i + 1], -4.0, 4.0).reshape(1, len(roles), 2)
                mean = raw_means[0, t["role"]].reshape(1, 2)
                lp = gaussian_logprob(
                    t["dest_action"].reshape(1, 2), mean, dest_sigma)
                t["old_dest_logprob"] = float(lp[0])

    episode_terminal = {}
    for key_ep in seen_episode_keys:
        ep = episode_by_key.get(key_ep)
        if ep is None:
            continue
        try:
            ep_value = ep.get("rewardV1", ep.get("reward", 0.0))
            ep_reward = float(ep_value or 0.0)
        except (TypeError, ValueError):
            ep_reward = 0.0
        if not math.isfinite(ep_reward):
            ep_reward = 0.0
        episode_terminal[key_ep] = ep_reward - episode_interval_sum.get(key_ep, 0.0)

    samples = []
    episode_summaries = []
    for key, seq in transitions.items():
        seq.sort(key=lambda t: (t["tick"], t["decision"]))
        scope, episode, uuid = key
        key_ep = (scope, episode)
        terminal_rem = episode_terminal.get(key_ep)
        for i, t in enumerate(seq):
            t["done"] = 0.0
            if terminal_rem is not None and i == len(seq) - 1:
                t["reward"] = t["reward"] + terminal_rem
                t["done"] = 1.0
            samples.append(t)
        episode_summaries.append({
            "scope": scope, "episode": episode, "maid": uuid,
            "length": len(seq), "completed": terminal_rem is not None,
            "terminal_remainder": terminal_rem,
        })
    return samples, episode_summaries, {
        "trajectory_rows": rows_used,
        "skipped": dict(skipped),
        "transitions": len(samples),
        "episode_maid_trajectories": len(episode_summaries),
        "completed_trajectories": sum(1 for e in episode_summaries if e["completed"]),
        "with_option_logprob": sum(1 for s in samples if s["has_option"]
                                   and s["old_option_logprob"] is not None),
        "mean_interval_reward": float(np.mean([s["reward"] for s in samples]))
        if samples else 0.0,
    }


CLUSTER_FEATURE_NAMES = [
    "health_ratio", "nearest_enemy_dist", "enemy_count",
    "current_ranged_exposure", "best_max_escape",
    "damage_taken_since_last_decision",
]
CLUSTER_FEATURE_INDICES = [0, 12, 11, 6, 9, 98]


def cluster_summary(features: np.ndarray) -> np.ndarray:
    out = np.zeros((len(features), len(CLUSTER_FEATURE_INDICES)), dtype=np.float64)
    for col, idx in enumerate(CLUSTER_FEATURE_INDICES):
        if idx < features.shape[1]:
            out[:, col] = features[:, idx]
    return out


def fit_state_clusters(features: np.ndarray, k: int = 8, seed: int = 0,
                       iterations: int = 30):
    summary = cluster_summary(features)
    mean = summary.mean(axis=0)
    std = summary.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    z = (summary - mean) / std
    rng = np.random.default_rng(seed)
    n = len(z)
    k = max(1, min(int(k), n))
    centers = [z[rng.integers(0, n)]]
    for _ in range(1, k):
        d2 = np.min([((z - c) ** 2).sum(axis=1) for c in centers], axis=0)
        probs = d2 / max(d2.sum(), 1e-12)
        centers.append(z[rng.choice(n, p=probs)])
    centers = np.asarray(centers, dtype=np.float64)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iterations):
        dist = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(dist, axis=1)
        new_centers = centers.copy()
        for c in range(k):
            mask = labels == c
            if mask.any():
                new_centers[c] = z[mask].mean(axis=0)
        if np.allclose(new_centers, centers):
            centers = new_centers
            break
        centers = new_centers
    dist = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = np.argmin(dist, axis=1)
    return {
        "k": int(k),
        "feature_names": list(CLUSTER_FEATURE_NAMES),
        "feature_indices": list(CLUSTER_FEATURE_INDICES),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "centers": centers.tolist(),
        "sample_counts": [int((labels == c).sum()) for c in range(k)],
    }


def assign_state_clusters(features: np.ndarray, model: dict) -> np.ndarray:
    summary = cluster_summary(features)
    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    centers = np.asarray(model["centers"], dtype=np.float64)
    z = (summary - mean) / np.where(std > 1e-6, std, 1.0)
    dist = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(dist, axis=1)


def make_stratified_batches(clusters: np.ndarray, batch: int, rng):
    groups = []
    for c in np.unique(clusters):
        idx = np.where(clusters == c)[0]
        rng.shuffle(idx)
        groups.append(idx.tolist())
    order = []
    active = True
    while active:
        active = False
        for g in groups:
            if g:
                order.append(g.pop())
                active = True
    order = np.asarray(order, dtype=np.int64)
    return [order[i:i + batch] for i in range(0, len(order), batch)]


def option_coverage(features: np.ndarray, q: np.ndarray, options: np.ndarray,
                    clusters: np.ndarray) -> dict:
    K = q.shape[1]
    out = {"overall": {}, "by_cluster": {}}
    for k in range(K):
        out["overall"][str(k)] = {
            "trials": int(len(options)),
            "selected": int((options == k).sum()),
            "selected_rate": float((options == k).mean()) if len(options) else 0.0,
            "mean_probability": float(q[:, k].mean()) if len(q) else 0.0,
        }
    for c in np.unique(clusters):
        mask = clusters == c
        entry = {"trials": int(mask.sum()), "options": {}}
        for k in range(K):
            entry["options"][str(k)] = {
                "selected": int((options[mask] == k).sum()),
                "selected_rate": float((options[mask] == k).mean()) if mask.any() else 0.0,
                "mean_probability": float(q[mask, k].mean()) if mask.any() else 0.0,
            }
        out["by_cluster"][str(int(c))] = entry
    if len(options):
        p_opt = np.bincount(options, minlength=K).astype(np.float64) / len(options)
        h_opt = -float(np.sum(p_opt * np.log(np.maximum(p_opt, 1e-12))))
        h_cond = 0.0
        for c in np.unique(clusters):
            mask = clusters == c
            p_c = mask.mean()
            pc_opt = np.bincount(options[mask], minlength=K).astype(np.float64) / max(1, mask.sum())
            h_cond += p_c * (-float(np.sum(pc_opt * np.log(np.maximum(pc_opt, 1e-12)))))
        out["mutual_information_option_cluster"] = max(0.0, h_opt - h_cond)
        out["option_entropy"] = h_opt
    return out


def ppo_update_ogppo(actor: CommanderMlp2, value_net: ValueNet,
                     samples: list[dict], advantages: np.ndarray,
                     returns: np.ndarray, args, summary: dict,
                     reference: CommanderMlp2 | None = None):
    x = np.asarray([s["features"] for s in samples], dtype=np.float64)
    roles = np.asarray([s["role"] for s in samples], dtype=np.int64)
    allowed = np.asarray([s["allowed"] for s in samples], dtype=bool)
    temps = np.asarray([s["temperature"] for s in samples], dtype=np.float64)
    epsilons = np.asarray([s.get("epsilon", 0.0) for s in samples], dtype=np.float64)
    dest_actions = np.asarray([s["dest_action"] for s in samples], dtype=np.float64)
    old_role_lp = np.asarray([s["old_role_logprob"] for s in samples], dtype=np.float64)
    old_dest_lp = np.asarray([s["old_dest_logprob"] for s in samples], dtype=np.float64)
    options = np.asarray([s["option"] for s in samples], dtype=np.int64)
    opt_eps = np.asarray([s.get("option_epsilon", 0.0) for s in samples], dtype=np.float64)
    opt_temp = np.asarray([s.get("option_temperature", 1.0) for s in samples], dtype=np.float64)
    opt_temp = np.where(opt_temp > 0.0, opt_temp, 1.0)
    has_opt = np.asarray([bool(s.get("has_option", False)) for s in samples], dtype=bool)
    old_opt_lp = np.asarray([
        s.get("old_option_logprob", 0.0) if s.get("old_option_logprob") is not None
        else 0.0 for s in samples], dtype=np.float64)
    clusters = np.asarray([s.get("cluster", 0) for s in samples], dtype=np.int64)
    raw_adv = advantages.copy()
    if args.normalize_advantages:
        adv_std = float(advantages.std())
        if adv_std > 1e-8:
            advantages = (advantages - advantages.mean()) / adv_std
    else:
        advantages = advantages

    op = actor.ogppo
    base_params = []
    for W, b in zip(actor.weights, actor.biases):
        base_params.extend([W, b])
    base_params.extend([actor.Wr, actor.br, actor.Wd, actor.bd])
    opt_params = [op["option_weights"], op["option_bias"], op["option_gate"],
                  op["role_u"], op["role_v"], op["dest_u"], op["dest_v"]]
    params = base_params + opt_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    n_total = len(samples)
    rng = np.random.default_rng(args.seed)
    role_count = len(summary["roles"])
    kl_coef = float(getattr(args, "kl_coef", 0.0) or 0.0)
    kl_dest_weight = float(getattr(args, "kl_dest_weight", 1.0) or 0.0)
    kl_option_weight = float(getattr(args, "kl_option_weight", 1.0) or 0.0)
    entropy_coef = float(getattr(args, "entropy_coef", 0.05) or 0.0)
    bias_coef = float(getattr(args, "load_balance_coef", 0.1) or 0.0)
    dest_weight = float(getattr(args, "dest_weight", 1.0) or 0.0)
    stall_engage_bonus = float(getattr(args, "stall_engage_bonus", 0.0) or 0.0)
    engage_idx = summary["roles"].index("engage") if "engage" in summary["roles"] else None
    ref_data = None
    if reference is not None and kl_coef > 0.0:
        _, ref_h = reference._hidden_forward(x)
        ref_base_role = ref_h @ reference.Wr + reference.br
        ref_base_dest = ref_h @ reference.Wd + reference.bd
        if stall_engage_bonus != 0.0 and engage_idx is not None:
            stall_rows = allowed[:, engage_idx]
            if np.any(stall_rows):
                ref_base_role = ref_base_role.copy()
                ref_base_role[stall_rows, engage_idx] += stall_engage_bonus
        ref_opt_q = None
        ref_opt_logq = None
        if hasattr(reference, "ogppo"):
            rop = reference.ogppo
            ref_opt_logits = ref_h @ rop["option_weights"] + rop["option_bias"]
            ref_opt_scaled = ref_opt_logits / opt_temp[:, None]
            ref_opt_q = _softmax_rows(ref_opt_scaled)
            ref_opt_logq = np.log(np.maximum(ref_opt_q, 1e-300))
        ref_data = (ref_base_role, ref_base_dest, ref_opt_q, ref_opt_logq)
    stats = {
        "policy_losses": [], "value_losses": [], "role_ratios": [],
        "dest_ratios": [], "option_ratios": [],
        "approx_kl_role": [], "clip_fraction_role": [],
        "kl_role_vs_ref": [], "kl_dest_vs_ref": [], "kl_option_vs_ref": [],
        "role_entropies": [], "option_entropies": [], "load_balance_kl": [],
        "gate_values": [],
    }
    all_option_probs = np.zeros((n_total, op["option_weights"].shape[1]))
    option_gate_initial = float(op["option_gate"][0])
    for epoch in range(args.epochs):
        batches = make_stratified_batches(clusters, args.batch, rng)
        for idx in batches:
            n = len(idx)
            if n == 0:
                continue
            xb = x[idx]
            rb = roles[idx]
            mb = allowed[idx]
            tb = temps[idx]
            eb = epsilons[idx]
            yb = dest_actions[idx]
            old_rlp = old_role_lp[idx]
            old_dlp = old_dest_lp[idx]
            ob = options[idx]
            oeb = opt_eps[idx]
            otb = opt_temp[idx]
            hob = has_opt[idx]
            old_olp = old_opt_lp[idx]
            ab = advantages[idx]
            retb = returns[idx]

            activations, h = actor._hidden_forward(xb)
            op = actor.ogppo
            K = op["option_weights"].shape[1]
            gate = float(op["option_gate"][0])
            base_logits = h @ actor.Wr + actor.br
            base_dest_flat = h @ actor.Wd + actor.bd
            opt_logits = h @ op["option_weights"] + op["option_bias"]
            a_r = h @ op["role_u"]
            a_d = h @ op["dest_u"]
            Vr_sel = op["role_v"][ob]
            Vd_sel = op["dest_v"][ob]
            pre_r = np.einsum("nl,nlr->nr", a_r, Vr_sel)
            pre_d = np.einsum("nl,nlr->nr", a_d, Vd_sel)
            role_logits = base_logits + gate * pre_r
            dest_flat = base_dest_flat + gate * pre_d
            if stall_engage_bonus != 0.0 and engage_idx is not None:
                stall_rows = mb[:, engage_idx]
                if np.any(stall_rows):
                    role_logits = role_logits.copy()
                    role_logits[stall_rows, engage_idx] += stall_engage_bonus
            dest_raw = dest_flat.reshape(n, role_count, 2)
            dest_clipped = np.clip(dest_raw, -4.0, 4.0)
            dest_mean = dest_clipped[np.arange(n), rb]

            qt = _softmax_rows(opt_logits / otb[:, None])
            q_selected = qt[np.arange(n), ob]
            opt_mix = (1.0 - oeb) * q_selected + oeb / K
            opt_lp = np.log(np.maximum(opt_mix, 1e-300))
            opt_mix_scale = (1.0 - oeb) * q_selected / np.maximum(opt_mix, 1e-300)
            log_q = np.log(np.maximum(qt, 1e-300))
            option_entropy = -np.sum(qt * log_q, axis=1)
            all_option_probs[idx] = qt

            scaled_logits = role_logits / tb[:, None]
            masked_scaled = np.where(mb, scaled_logits, -np.inf)
            max_scaled = np.max(masked_scaled, axis=1, keepdims=True)
            max_scaled = np.where(np.isfinite(max_scaled), max_scaled, 0.0)
            exp_scaled = np.where(mb, np.exp(masked_scaled - max_scaled), 0.0)
            denom = np.maximum(exp_scaled.sum(axis=1, keepdims=True), 1e-300)
            base_probs = exp_scaled / denom
            log_p_role = masked_scaled - max_scaled - np.log(denom)
            log_p_safe = np.where(mb, log_p_role, 0.0)
            role_entropy = -np.sum(base_probs * log_p_safe, axis=1)
            allowed_count = np.maximum(mb.sum(axis=1, keepdims=True), 1)
            selected_base_prob = base_probs[np.arange(n), rb]
            mixed_prob = (1.0 - eb) * selected_base_prob + eb / allowed_count[:, 0]
            role_lp = np.log(np.maximum(mixed_prob, 1e-300))
            role_mix_scale = (1.0 - eb) * selected_base_prob / np.maximum(mixed_prob, 1e-300)

            dest_lp = gaussian_logprob(yb, dest_mean, args.dest_sigma)

            new_total_lp = role_lp + dest_weight * dest_lp + np.where(hob, opt_lp, 0.0)
            old_total_lp = old_rlp + dest_weight * old_dlp + np.where(hob, old_olp, 0.0)
            log_ratio = np.clip(new_total_lp - old_total_lp, -20.0, 20.0)
            ratio = np.exp(log_ratio)
            unclipped = ratio * ab
            clipped = np.clip(ratio, 1.0 - args.clip, 1.0 + args.clip) * ab
            chosen = np.minimum(unclipped, clipped)
            grad_active = ~(((ab > 0.0) & (ratio > 1.0 + args.clip))
                            | ((ab < 0.0) & (ratio < 1.0 - args.clip)))
            active_f = grad_active.astype(np.float64)
            policy_loss = -float(np.mean(chosen))
            dL_dlp = (-ratio * ab * active_f) / n

            dopt_logits = np.zeros_like(opt_logits)
            if np.any(hob):
                dopt_logits += (dL_dlp * opt_mix_scale * hob)[:, None] * (
                    (np.arange(K)[None, :] == ob[:, None]).astype(np.float64) - qt
                ) / otb[:, None]
            if entropy_coef != 0.0:
                opt_ent_grad = qt * (log_q + option_entropy[:, None]) / otb[:, None]
                dopt_logits += (entropy_coef / n) * np.where(hob[:, None], opt_ent_grad, 0.0)
            n_opt = max(1, int(hob.sum()))
            if bias_coef != 0.0 and np.any(hob):
                pbar = qt[hob].mean(axis=0)
                pbar = np.maximum(pbar, 1e-12)
                kl_bal = float(np.sum(pbar * np.log(pbar * K)))
                stats["load_balance_kl"].append(kl_bal)
                g = np.log(pbar * K)
                qg = qt @ g
                bal_grad = (bias_coef / n_opt) * qt * (g[None, :] - qg[:, None]) / otb[:, None]
                dopt_logits += np.where(hob[:, None], bal_grad, 0.0)
            kl_opt_mean = 0.0
            if ref_data is not None and ref_data[2] is not None and np.any(hob):
                ref_q, ref_logq = ref_data[2][idx], ref_data[3][idx]
                kl_rows = np.sum(qt * (log_q - ref_logq), axis=1)
                kl_opt_mean = float(np.mean(kl_rows[hob]))
                dkl = qt * (log_q - ref_logq - kl_rows[:, None]) / otb[:, None]
                dopt_logits += (kl_coef * kl_option_weight / n) * np.where(
                    hob[:, None], dkl, 0.0)
            dopt_logits = np.where(hob[:, None], dopt_logits, 0.0)
            stats["kl_option_vs_ref"].append(kl_opt_mean)
            stats["option_entropies"].append(float(np.mean(option_entropy)))

            dlogits_role = (dL_dlp * role_mix_scale)[:, None] * (
                (np.arange(role_count)[None, :] == rb[:, None]).astype(np.float64)
                - base_probs
            ) / tb[:, None]
            if entropy_coef != 0.0:
                role_ent_grad = base_probs * (log_p_safe + role_entropy[:, None]) / tb[:, None]
                dlogits_role += (entropy_coef / n) * np.where(mb, role_ent_grad, 0.0)
            kl_role_mean = 0.0
            dkl_dmean = None
            if ref_data is not None:
                ref_role, ref_dest_flat = ref_data[0][idx], ref_data[1][idx]
                ref_scaled = np.where(mb, ref_role / tb[:, None], -np.inf)
                ref_max = np.max(ref_scaled, axis=1, keepdims=True)
                ref_max = np.where(np.isfinite(ref_max), ref_max, 0.0)
                ref_exp = np.where(mb, np.exp(ref_scaled - ref_max), 0.0)
                ref_denom = np.maximum(ref_exp.sum(axis=1, keepdims=True), 1e-300)
                ref_logp = ref_scaled - ref_max - np.log(ref_denom)
                ref_logp_safe = np.where(mb, ref_logp, 0.0)
                log_p = masked_scaled - max_scaled - np.log(denom)
                log_p_safe2 = np.where(mb, log_p, 0.0)
                kl_rows = np.sum(base_probs * (log_p_safe2 - ref_logp_safe), axis=1)
                kl_role_mean = float(np.mean(kl_rows))
                dkl_r = base_probs * (log_p_safe2 - ref_logp_safe - kl_rows[:, None]) / tb[:, None]
                dlogits_role += (kl_coef / n) * np.where(mb, dkl_r, 0.0)
                ref_dest_raw = ref_dest_flat.reshape(n, role_count, 2)
                ref_mean = np.clip(ref_dest_raw, -4.0, 4.0)[np.arange(n), rb]
                diff = dest_mean - ref_mean
                kl_dest_mean = float(np.mean(np.sum(diff * diff, axis=1) / (2.0 * args.dest_sigma ** 2)))
                dkl_dmean = diff / (args.dest_sigma ** 2)
            else:
                kl_dest_mean = 0.0
            dlogits_role = np.where(mb, dlogits_role, 0.0)
            stats["kl_role_vs_ref"].append(kl_role_mean)
            stats["role_entropies"].append(float(np.mean(role_entropy)))

            dL_dlogp_dest = dL_dlp * dest_weight
            dmean = dL_dlogp_dest[:, None] * (yb - dest_mean) / (args.dest_sigma ** 2)
            if dkl_dmean is not None:
                dmean = dmean + (kl_coef * kl_dest_weight / n) * dkl_dmean
            clamp_mask = (dest_raw[np.arange(n), rb] > -4.0) & (
                dest_raw[np.arange(n), rb] < 4.0)
            dmean = dmean * clamp_mask
            dest_dense = np.zeros((n, role_count * 2), dtype=np.float64)
            dest_dense[np.arange(n), rb * 2] = dmean[:, 0]
            dest_dense[np.arange(n), rb * 2 + 1] = dmean[:, 1]
            stats["kl_dest_vs_ref"].append(kl_dest_mean)

            dgate = float(np.sum(dlogits_role * pre_r) + np.sum(dest_dense * pre_d))
            da_r = gate * np.einsum("nr,nlr->nl", dlogits_role, Vr_sel)
            da_d = gate * np.einsum("nr,nlr->nl", dest_dense, Vd_sel)
            dVr = np.zeros_like(op["role_v"])
            dVd = np.zeros_like(op["dest_v"])
            if gate != 0.0:
                for k in range(K):
                    mask = ob == k
                    if np.any(mask):
                        dVr[k] = gate * (a_r[mask].T @ dlogits_role[mask])
                        dVd[k] = gate * (a_d[mask].T @ dest_dense[mask])
            dWo = h.T @ dopt_logits
            dbo = dopt_logits.sum(axis=0)
            dUr = h.T @ da_r
            dUd = h.T @ da_d
            dWr = h.T @ dlogits_role
            dbr = dlogits_role.sum(axis=0)
            dWd = h.T @ dest_dense
            dbd = dest_dense.sum(axis=0)
            dh_last = (dlogits_role @ actor.Wr.T + dest_dense @ actor.Wd.T
                       + dopt_logits @ op["option_weights"].T
                       + da_r @ op["role_u"].T + da_d @ op["dest_u"].T)
            layer_grads = [None] * len(actor.weights)
            gh = dh_last
            for layer in range(len(actor.weights) - 1, -1, -1):
                h_in = activations[layer]
                h_out = activations[layer + 1]
                dz = gh * (1.0 - h_out ** 2)
                layer_grads[layer] = (h_in.T @ dz, dz.sum(axis=0))
                if layer > 0:
                    gh = dz @ actor.weights[layer].T
            grads = []
            for dW, db in layer_grads:
                grads.extend([dW, db])
            grads.extend([dWr, dbr, dWd, dbd])
            grads.extend([dWo, dbo, np.asarray([dgate], dtype=np.float64),
                          dUr, dVr, dUd, dVd])
            step += 1
            for j, (param, grad) in enumerate(zip(params, grads)):
                if args.grad_clip > 0.0:
                    norm = float(np.linalg.norm(grad))
                    if norm > args.grad_clip:
                        grad = grad * (args.grad_clip / norm)
                m[j] = 0.9 * m[j] + 0.1 * grad
                v[j] = 0.999 * v[j] + 0.001 * grad * grad
                m_hat = m[j] / (1.0 - 0.9 ** step)
                v_hat = v[j] / (1.0 - 0.999 ** step)
                param_lr = args.lr
                if param is op["option_gate"]:
                    param_lr = float(getattr(args, "gate_lr", args.lr) or args.lr)
                param -= param_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            for _ in range(args.value_steps):
                vloss = value_net.update(xb, retb, args.value_lr,
                                         clip_grad=args.grad_clip)
            stats["value_losses"].append(vloss)
            stats["policy_losses"].append(policy_loss)
            stats["role_ratios"].append(float(ratio.mean()))
            stats["dest_ratios"].append(float(ratio.mean()))
            stats["option_ratios"].append(float(ratio.mean()))
            stats["approx_kl_role"].append(float(np.mean(old_rlp - role_lp)))
            stats["clip_fraction_role"].append(
                float(np.mean(np.abs(ratio - 1.0) > args.clip)))
            stats["gate_values"].append(float(op["option_gate"][0]))

    q_final = all_option_probs
    coverage = option_coverage(x, q_final, options, clusters)
    summary["update"] = {
        "epochs": args.epochs,
        "batch_size": args.batch,
        "samples": n_total,
        "clip": args.clip,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "lr": args.lr,
        "value_lr": args.value_lr,
        "dest_weight": dest_weight,
        "dest_sigma": args.dest_sigma,
        "temperature_default": args.temperature,
        "advantage_mean": float(raw_adv.mean()) if len(raw_adv) else 0.0,
        "advantage_std": float(raw_adv.std()) if len(raw_adv) else 0.0,
        "policy_loss_mean": float(np.mean(stats["policy_losses"]))
        if stats["policy_losses"] else 0.0,
        "value_loss_mean": float(np.mean(stats["value_losses"]))
        if stats["value_losses"] else 0.0,
        "role_ratio_mean": float(np.mean(stats["role_ratios"]))
        if stats["role_ratios"] else 0.0,
        "dest_ratio_mean": float(np.mean(stats["dest_ratios"]))
        if stats["dest_ratios"] else 0.0,
        "option_ratio_mean": float(np.mean(stats["option_ratios"]))
        if stats["option_ratios"] else 0.0,
        "full_behavior_logprob": True,
        "approx_kl_role": float(np.mean(stats["approx_kl_role"]))
        if stats["approx_kl_role"] else 0.0,
        "clip_fraction_role": float(np.mean(stats["clip_fraction_role"]))
        if stats["clip_fraction_role"] else 0.0,
        "kl_coef": kl_coef,
        "kl_dest_weight": kl_dest_weight,
        "kl_option_weight": kl_option_weight,
        "kl_role_vs_ref": float(np.mean(stats["kl_role_vs_ref"]))
        if stats["kl_role_vs_ref"] else 0.0,
        "kl_dest_vs_ref": float(np.mean(stats["kl_dest_vs_ref"]))
        if stats["kl_dest_vs_ref"] else 0.0,
        "kl_option_vs_ref": float(np.mean(stats["kl_option_vs_ref"]))
        if stats["kl_option_vs_ref"] else 0.0,
        "reference_policy": reference is not None and kl_coef > 0.0,
        "entropy_coef": entropy_coef,
        "entropy_role_mean": float(np.mean(stats["role_entropies"]))
        if stats["role_entropies"] else 0.0,
        "entropy_option_mean": float(np.mean(stats["option_entropies"]))
        if stats["option_entropies"] else 0.0,
        "load_balance_coef": bias_coef,
        "load_balance_kl": float(np.mean(stats["load_balance_kl"]))
        if stats["load_balance_kl"] else 0.0,
        "option_gate_final": float(actor.ogppo["option_gate"][0]),
        "option_gate_initial": option_gate_initial,
        "option_coverage": coverage,
        "stall_engage_bonus": stall_engage_bonus,
    }


def weight_dict_with_ogppo(actor: CommanderMlp2, roles: list[str],
                           feature_names: list[str], schema: str,
                           actor_data: dict, value_net: ValueNet,
                           summary: dict) -> dict:
    weights = actor.to_dict(roles, feature_names, schema)
    weights["hidden"] = actor.hidden
    weights["hidden_layers"] = actor.hidden_layers
    copy_inference_flags(actor_data, weights)
    op = actor.ogppo
    og = {
        "version": 1,
        "num_options": int(op["option_weights"].shape[1]),
        "rank": int(op["role_u"].shape[1]),
        "option_weights": op["option_weights"].tolist(),
        "option_bias": op["option_bias"].tolist(),
        "option_gate": float(op["option_gate"][0]),
        "role_u": op["role_u"].tolist(),
        "role_v": op["role_v"].tolist(),
        "dest_u": op["dest_u"].tolist(),
        "dest_v": op["dest_v"].tolist(),
        "option_epsilon": float(op.get("option_epsilon", DEFAULT_OPTION_EPSILON)),
        "option_temperature": float(op.get("option_temperature", 1.0)),
    }
    if "state_clusters" in op:
        og["state_clusters"] = op["state_clusters"]
    weights["ogppo"] = og
    weights["model_schema"] = "commander_nn2_v7_ogppo_v1"
    weights["value"] = value_net.to_dict()
    weights["ppo"] = summary
    return weights


def main():
    parser = argparse.ArgumentParser(description="OG-PPO fine-tune NN2 commander")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--trajectory", default="run/commander_trajectory.jsonl")
    parser.add_argument("--start-line", type=int, default=None)
    parser.add_argument("--end-line", type=int, default=None)
    parser.add_argument("--episodes", default="run/commander_episodes.jsonl")
    parser.add_argument("--episode-start-line", type=int, default=None)
    parser.add_argument("--episode-end-line", type=int, default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--summary-out", default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gate-lr", type=float, default=1e-3)
    parser.add_argument("--value-lr", type=float, default=3e-4)
    parser.add_argument("--value-steps", type=int, default=1)
    parser.add_argument("--clip", type=float, default=0.15)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--dest-weight", type=float, default=1.0)
    parser.add_argument("--dest-sigma", type=float, default=0.15)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--normalize-advantages", action="store_true", default=True)
    parser.add_argument("--no-normalize-advantages", dest="normalize_advantages",
                        action="store_false")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--bc-checkpoint", default=None)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--kl-dest-weight", type=float, default=1.0)
    parser.add_argument("--kl-option-weight", type=float, default=1.0)
    parser.add_argument("--entropy-coef", type=float, default=0.05)
    parser.add_argument("--load-balance-coef", type=float, default=0.1)
    parser.add_argument("--num-options", type=int, default=DEFAULT_OPTIONS)
    parser.add_argument("--rank", type=int, default=DEFAULT_RANK)
    parser.add_argument("--option-seed", type=int, default=0)
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--cluster-seed", type=int, default=0)
    parser.add_argument("--stall-engage-bonus", type=float, default=-1.0)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    actor, actor_data = load_actor(checkpoint_path)
    attach_option_head(actor, actor_data, num_options=args.num_options,
                       rank=args.rank, seed=args.option_seed)
    if args.stall_engage_bonus < 0.0:
        args.stall_engage_bonus = stall_engage_bonus_from_metadata(actor_data)
    roles = actor_data["roles"]
    schema = actor_data.get("schema", "commander_nn2_v5")
    feature_names = actor_data.get("feature_names", [])
    samples, episode_summaries, data_summary = collect_ogppo_data(
        Path(args.trajectory), Path(args.episodes), actor, roles,
        args.start_line, args.end_line,
        args.episode_start_line, args.episode_end_line,
        args.temperature, args.dest_sigma,
        zero_history=bool(actor_data.get("zero_history_inputs")))
    if args.max_samples and len(samples) > args.max_samples:
        samples = samples[:args.max_samples]
    if not samples:
        raise SystemExit("no usable transitions collected")
    features = np.asarray([s["features"] for s in samples], dtype=np.float64)
    cluster_model = fit_state_clusters(features, k=args.clusters,
                                       seed=args.cluster_seed)
    actor.ogppo["state_clusters"] = cluster_model
    clusters = assign_state_clusters(features, cluster_model)
    for s, c in zip(samples, clusters):
        s["cluster"] = int(c)
    value_net = ValueNet(actor.input_dim, (128, 128), seed=args.seed)
    reference_actor = None
    if args.bc_checkpoint:
        ref_base, ref_data = load_actor(Path(args.bc_checkpoint))
        attach_option_head(ref_base, ref_data, num_options=args.num_options,
                           rank=args.rank, seed=args.option_seed)
        reference_actor = copy.deepcopy(actor)
        if reference_actor.input_dim != actor.input_dim:
            raise SystemExit("--bc-checkpoint input dimension does not match actor")
    values, advantages, returns = compute_gae(
        samples, value_net, args.gamma, args.gae_lambda)
    summary = {
        "checkpoint_in": str(checkpoint_path),
        "trajectory": str(args.trajectory),
        "trajectory_lines": [args.start_line, args.end_line],
        "episodes": str(args.episodes),
        "roles": roles,
        "data": data_summary,
        "ogppo_config": {
            "num_options": args.num_options,
            "rank": args.rank,
            "clusters": args.clusters,
        },
        "value": {
            "mean": float(np.mean(values)),
            "advantage_mean": float(np.mean(advantages)),
            "advantage_std": float(np.std(advantages)),
            "return_mean": float(np.mean(returns)),
        },
    }
    ppo_update_ogppo(actor, value_net, samples, advantages, returns, args,
                     summary, reference=reference_actor)
    weights = weight_dict_with_ogppo(actor, roles, feature_names, schema,
                                     actor_data, value_net, summary)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(weights), encoding="utf-8")
    print(f"wrote {out} samples={len(samples)}")
    print("summary=" + json.dumps(summary["update"]))
    if args.summary_out:
        sp = Path(args.summary_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
