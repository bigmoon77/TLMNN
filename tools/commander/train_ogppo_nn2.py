"""OG-PPO fine-tuning for the NN2 commander.

Adds an option head (K situation stances) on top of the existing NN2 role and
destination outputs, with a zero-initialized gate scaling a low-rank
option-specific correction.  The trainer consumes the same trajectory and
episode JSONL logs as ``train_ppo_nn2.py`` plus the option behavior
probabilities logged by ``NeuralCommander2``.  PPO uses the complete behavior
probability (option selection and conditional role/destination actions).
Training uses situation-cluster stratified minibatches, a KL anchor to the
initial checkpoint, option load-balancing, and a configurable entropy bonus
(default beta=0.05).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from ogppo import (
    DEFAULT_NUM_OPTIONS,
    DEFAULT_OPTION_EPSILON,
    DEFAULT_RANK,
    OgppoHead,
    cluster_analysis,
    cluster_label,
)
from train_ppo_nn2 import (
    DEFAULT_DEST_SIGMA,
    ValueNet,
    collect_data,
    copy_inference_flags,
    gaussian_logprob,
    load_actor,
    load_value,
    stall_engage_bonus_from_metadata,
)


def option_mixture_probs(soft_probs: np.ndarray, epsilon: np.ndarray) -> np.ndarray:
    k_count = soft_probs.shape[1]
    eps = epsilon[:, None]
    return (1.0 - eps) * soft_probs + eps / k_count


def make_stratified_indices(cluster_ids: list[str], batch_size: int,
                            rng: np.random.Generator):
    """Yield batches interleaving shuffled samples from every cluster."""
    groups = defaultdict(list)
    for idx, cluster in enumerate(cluster_ids):
        groups[cluster].append(idx)
    clusters = sorted(groups)
    queues = {}
    for cluster in clusters:
        arr = np.asarray(groups[cluster], dtype=np.int64)
        rng.shuffle(arr)
        queues[cluster] = deque(int(v) for v in arr)
    while any(queues[c] for c in clusters):
        order = list(clusters)
        rng.shuffle(order)
        batch = []
        while len(batch) < batch_size and any(queues[c] for c in order):
            for cluster in order:
                if queues[cluster] and len(batch) < batch_size:
                    batch.append(queues[cluster].popleft())
        if batch:
            yield np.asarray(batch, dtype=np.int64)


def ppo_update_ogppo(actor, head: OgppoHead, value_net: ValueNet,
                     samples: list[dict], advantages: np.ndarray,
                     returns: np.ndarray, args, summary: dict,
                     reference_actor=None,
                     reference_head: OgppoHead | None = None):
    x = np.asarray([s["features"] for s in samples], dtype=np.float64)
    roles = np.asarray([s["role"] for s in samples], dtype=np.int64)
    allowed = np.asarray([s["allowed"] for s in samples], dtype=bool)
    temps = np.asarray([s["temperature"] for s in samples], dtype=np.float64)
    epsilons = np.asarray([s.get("epsilon", 0.0) for s in samples],
                          dtype=np.float64)
    dest_actions = np.asarray([s["dest_action"] for s in samples],
                              dtype=np.float64)
    option_indices = np.asarray([s["option"] for s in samples],
                                dtype=np.int64)
    option_epsilons = np.asarray([
        s.get("option_epsilon", getattr(args, "option_epsilon", 0.2))
        for s in samples], dtype=np.float64)
    old_role_lp = np.asarray([s["old_role_logprob"] for s in samples],
                             dtype=np.float64)
    old_dest_lp = np.asarray([s["old_dest_logprob"] for s in samples],
                             dtype=np.float64)
    old_option_lp = np.asarray([
        s["old_option_logprob"] if s.get("old_option_logprob") is not None
        else 0.0 for s in samples], dtype=np.float64)

    raw_adv = advantages.copy()
    if args.normalize_advantages:
        adv_std = float(advantages.std())
        if adv_std > 1e-8:
            advantages = (advantages - advantages.mean()) / adv_std

    k_count = head.num_options
    rank = head.rank
    role_count = actor.role_count
    dest_dim = role_count * 2
    out_dim = role_count * 3
    dest_sigma = args.dest_sigma
    kl_coef = float(getattr(args, "kl_coef", 0.0) or 0.0)
    kl_dest_weight = float(getattr(args, "kl_dest_weight", 1.0) or 0.0)
    entropy_coef = float(getattr(args, "entropy_coef", 0.05) or 0.0)
    option_balance_coef = float(getattr(args, "option_balance_coef", 0.0) or 0.0)
    stall_bonus = float(getattr(args, "stall_engage_bonus", 0.0) or 0.0)
    engage_idx = summary["roles"].index("engage") if "engage" in summary["roles"] else None
    cluster_ids = [s.get("cluster", "?") for s in samples]

    ref_logits_all = None
    ref_dest_all = None
    if reference_actor is not None and kl_coef > 0.0:
        _, ref_logits_all, ref_dest_all = reference_actor.forward(x)
        ref_dest_all = np.clip(ref_dest_all, -4.0, 4.0)

    params = []
    for W, b in zip(actor.weights, actor.biases):
        params.extend([W, b])
    params.extend([actor.Wr, actor.br, actor.Wd, actor.bd])
    params.extend([head.Wo, head.bo, head.E, head.U])
    # gate is a scalar parameter stored in a one-element array
    gate_param = np.asarray([head.gate], dtype=np.float64)
    params.append(gate_param)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    n_total = len(samples)
    rng = np.random.default_rng(args.seed)

    stats = {
        "policy_losses": [], "value_losses": [], "role_ratios": [],
        "dest_ratios": [], "discrete_ratios": [], "approx_kl_role": [],
        "clip_fraction_discrete": [], "dest_pg_losses": [],
        "kl_role_vs_bc": [], "kl_dest_vs_bc": [], "role_entropies": [],
        "option_entropies": [], "option_balance_loss": [], "gates": [],
    }
    for epoch in range(args.epochs):
        for idx in make_stratified_indices(cluster_ids, args.batch, rng):
            n = len(idx)
            if n == 0:
                continue
            xb = x[idx]
            rb = roles[idx]
            mb = allowed[idx]
            tb = temps[idx]
            eb = epsilons[idx]
            yb = dest_actions[idx]
            ob = option_indices[idx]
            oeps = option_epsilons[idx]
            old_rlp = old_role_lp[idx]
            old_dlp = old_dest_lp[idx]
            old_olp = old_option_lp[idx]
            ab = advantages[idx]
            retb = returns[idx]
            ref_logits_b = ref_logits_all[idx] if ref_logits_all is not None else None
            ref_dest_b = ref_dest_all[idx] if ref_dest_all is not None else None

            # ---- forward ----
            activations, h_last = actor._hidden_forward(xb)
            base_logits = h_last @ actor.Wr + actor.br
            base_dest_flat = h_last @ actor.Wd + actor.bd
            base_dest = base_dest_flat.reshape(n, role_count, 2)

            opt_logits = head.option_logits(h_last)
            opt_soft = _stable_softmax(opt_logits)
            q_opt = option_mixture_probs(opt_soft, oeps)
            chosen_q_opt = q_opt[np.arange(n), ob]
            opt_lp = np.log(np.maximum(chosen_q_opt, 1e-300))
            mix_scale_opt = (1.0 - oeps) * opt_soft[np.arange(n), ob] \
                / np.maximum(chosen_q_opt, 1e-300)

            e_sel = head.E[ob]
            corr = np.zeros((n, out_dim), dtype=np.float64)
            if head.gate != 0.0:
                corr = head.gate * (e_sel @ head.U)
            role_delta = corr[:, :role_count]
            dest_delta = corr[:, role_count:].reshape(n, role_count, 2)
            logits_corr = base_logits + role_delta
            dest_corr = base_dest + dest_delta

            if stall_bonus != 0.0 and engage_idx is not None:
                stall_rows = mb[:, engage_idx]
                if np.any(stall_rows):
                    logits_corr = logits_corr.copy()
                    logits_corr[stall_rows, engage_idx] += stall_bonus
                    if ref_logits_b is not None:
                        ref_logits_b = ref_logits_b.copy()
                        ref_logits_b[stall_rows, engage_idx] += stall_bonus

            # ---- conditional role behaviour probability ----
            scaled = logits_corr / tb[:, None]
            masked_scaled = np.where(mb, scaled, -np.inf)
            max_scaled = np.max(masked_scaled, axis=1, keepdims=True)
            max_scaled = np.where(np.isfinite(max_scaled), max_scaled, 0.0)
            exp_scaled = np.where(mb, np.exp(masked_scaled - max_scaled), 0.0)
            denom = np.maximum(exp_scaled.sum(axis=1, keepdims=True), 1e-300)
            base_probs = exp_scaled / denom
            log_p_base = np.where(
                mb, masked_scaled - max_scaled - np.log(denom), 0.0)
            allowed_count = np.maximum(mb.sum(axis=1, keepdims=True), 1)
            selected_base_prob = base_probs[np.arange(n), rb]
            mixed_role_prob = (1.0 - eb) * selected_base_prob \
                + eb / allowed_count[:, 0]
            role_lp = np.log(np.maximum(mixed_role_prob, 1e-300))
            role_mix_scale = (1.0 - eb) * selected_base_prob \
                / np.maximum(mixed_role_prob, 1e-300)
            role_entropy = -np.sum(base_probs * log_p_base, axis=1)

            clipped_dest_raw = np.clip(dest_corr, -4.0, 4.0)
            dest_mean = clipped_dest_raw[np.arange(n), rb]
            dest_lp = gaussian_logprob(yb, dest_mean, dest_sigma)

            # ---- PPO ratios from full logged behaviour probability ----
            discrete_lp_new = opt_lp + role_lp
            discrete_lp_old = old_olp + old_rlp
            log_ratio_disc = np.clip(discrete_lp_new - discrete_lp_old,
                                     -20.0, 20.0)
            log_ratio_dest = np.clip(dest_lp - old_dlp, -20.0, 20.0)
            ratio_disc = np.exp(log_ratio_disc)
            ratio_dest = np.exp(log_ratio_dest)

            def clipped_surrogate(ratio, adv):
                unclipped = ratio * adv
                clipped = np.clip(ratio, 1.0 - args.clip,
                                  1.0 + args.clip) * adv
                chosen = np.minimum(unclipped, clipped)
                grad_active = ~(((adv > 0.0) & (ratio > 1.0 + args.clip))
                                | ((adv < 0.0) & (ratio < 1.0 - args.clip)))
                return chosen, grad_active.astype(np.float64)

            disc_chosen, disc_active = clipped_surrogate(ratio_disc, ab)
            dest_chosen, dest_active = clipped_surrogate(ratio_dest, ab)

            # ---- KL anchor toward the reference/base policy ----
            dkl_dlogits = None
            dkl_dmean = None
            kl_role_mean = 0.0
            kl_dest_mean = 0.0
            if ref_logits_b is not None:
                ref_scaled = np.where(mb, ref_logits_b / tb[:, None], -np.inf)
                ref_max = np.max(ref_scaled, axis=1, keepdims=True)
                ref_max = np.where(np.isfinite(ref_max), ref_max, 0.0)
                ref_exp = np.where(mb, np.exp(ref_scaled - ref_max), 0.0)
                ref_denom = np.maximum(ref_exp.sum(axis=1, keepdims=True), 1e-300)
                ref_logp = ref_scaled - ref_max - np.log(ref_denom)
                ref_logp_safe = np.where(mb, ref_logp, 0.0)
                kl_rows = np.sum(
                    base_probs * (log_p_base - ref_logp_safe), axis=1)
                kl_role_mean = float(np.mean(kl_rows))
                dkl_dlogits = base_probs * (
                    log_p_base - ref_logp_safe - kl_rows[:, None]) / tb[:, None]
                dkl_dlogits = np.where(mb, dkl_dlogits, 0.0)
                if ref_dest_b is not None:
                    ref_mean = ref_dest_b[np.arange(n), rb]
                    diff = dest_mean - ref_mean
                    kl_dest_rows = np.sum(diff * diff, axis=1) \
                        / (2.0 * dest_sigma ** 2)
                    kl_dest_mean = float(np.mean(kl_dest_rows))
                    dkl_dmean = diff / (dest_sigma ** 2)
                if epoch == 0:
                    stats["kl_role_vs_bc"].append(kl_role_mean)
                    stats["kl_dest_vs_bc"].append(kl_dest_mean)

            # ---- option load-balancing KL(mean option softmax || uniform) ----
            pbar = np.mean(opt_soft, axis=0)
            balance_loss = float(np.sum(
                pbar * np.log(np.maximum(pbar * k_count, 1e-300))))
            balance_grad = option_balance_coef * (
                np.log(np.maximum(pbar * k_count, 1e-300)) + 1.0)

            # ---- loss terms ----
            policy_loss = -float(np.mean(disc_chosen)) \
                - args.dest_weight * float(np.mean(dest_chosen)) \
                + kl_coef * kl_role_mean \
                + kl_coef * kl_dest_weight * kl_dest_mean \
                + option_balance_coef * balance_loss
            if epoch == 0:
                stats["policy_losses"].append(float(np.mean(disc_chosen)))
                stats["dest_pg_losses"].append(float(np.mean(dest_chosen)))
                stats["discrete_ratios"].append(float(ratio_disc.mean()))
                stats["role_ratios"].append(float(np.exp(
                    np.mean(log_ratio_disc - (opt_lp - old_olp)))))
                stats["dest_ratios"].append(float(ratio_dest.mean()))
                stats["approx_kl_role"].append(
                    float(np.mean(old_rlp - role_lp)))
                stats["clip_fraction_discrete"].append(float(np.mean(
                    np.abs(ratio_disc - 1.0) > args.clip)))
                stats["role_entropies"].append(float(np.mean(role_entropy)))
                opt_entropy = -np.sum(
                    opt_soft * np.log(np.maximum(opt_soft, 1e-300)), axis=1)
                stats["option_entropies"].append(float(np.mean(opt_entropy)))
                stats["option_balance_loss"].append(balance_loss)
                stats["gates"].append(float(head.gate))

            w_disc = (-ratio_disc * ab * disc_active) / n
            w_dest = (-args.dest_weight * ratio_dest * ab * dest_active) / n

            # ---- option logits gradient ----
            onehot_opt = np.zeros((n, k_count), dtype=np.float64)
            onehot_opt[np.arange(n), ob] = 1.0
            d_opt_logits = w_disc[:, None] * mix_scale_opt[:, None] * (
                onehot_opt - opt_soft)
            if entropy_coef != 0.0:
                log_opt = np.log(np.maximum(opt_soft, 1e-300))
                opt_entropy = -np.sum(opt_soft * log_opt, axis=1)
                d_opt_logits += (entropy_coef / n) * opt_soft * (
                    log_opt + opt_entropy[:, None])
            if option_balance_coef != 0.0:
                dot_g = np.sum(opt_soft * balance_grad[None, :], axis=1,
                               keepdims=True)
                d_opt_logits += (1.0 / n) * opt_soft * (
                    balance_grad[None, :] - dot_g)

            # ---- role logits gradient ----
            onehot_role = np.zeros((n, role_count), dtype=np.float64)
            onehot_role[np.arange(n), rb] = 1.0
            d_role_logits = w_disc[:, None] * role_mix_scale[:, None] * (
                onehot_role - base_probs) / tb[:, None]
            if dkl_dlogits is not None:
                d_role_logits += (kl_coef / n) * dkl_dlogits
            if entropy_coef != 0.0:
                entropy_grad = base_probs * (
                    log_p_base + role_entropy[:, None]) / tb[:, None]
                d_role_logits += (entropy_coef / n) * np.where(
                    mb, entropy_grad, 0.0)
            d_role_logits = np.where(mb, d_role_logits, 0.0)

            # ---- destination mean gradient ----
            dmean = w_dest[:, None] * (yb - dest_mean) / (dest_sigma ** 2)
            if dkl_dmean is not None:
                dmean = dmean + (kl_coef * kl_dest_weight / n) * dkl_dmean
            clamp_mask = (dest_corr[np.arange(n), rb] > -4.0) \
                & (dest_corr[np.arange(n), rb] < 4.0)
            dmean = dmean * clamp_mask
            d_dest_corr = np.zeros((n, role_count, 2), dtype=np.float64)
            d_dest_corr[np.arange(n), rb] = dmean
            d_dest_corr_flat = d_dest_corr.reshape(n, dest_dim)

            # ---- low-rank correction gradients ----
            d_combined = np.concatenate([d_role_logits, d_dest_corr_flat],
                                        axis=1)
            corr_before_gate = e_sel @ head.U
            d_gate = float(np.sum(d_combined * corr_before_gate))
            d_E = np.zeros_like(head.E)
            if head.gate != 0.0:
                contrib = head.gate * (d_combined @ head.U.T)
                np.add.at(d_E, ob, contrib)
                d_U = head.gate * (e_sel.T @ d_combined)
            else:
                d_U = np.zeros_like(head.U)

            # ---- base head and hidden gradients ----
            d_base_logits = d_role_logits
            d_base_dest = d_dest_corr_flat
            d_Wr = h_last.T @ d_base_logits
            d_br = d_base_logits.sum(axis=0)
            d_Wd = h_last.T @ d_base_dest
            d_bd = d_base_dest.sum(axis=0)
            d_Wo = h_last.T @ d_opt_logits
            d_bo = d_opt_logits.sum(axis=0)
            dh_last = d_base_logits @ actor.Wr.T \
                + d_base_dest @ actor.Wd.T \
                + d_opt_logits @ head.Wo.T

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
            grads.extend([d_Wr, d_br, d_Wd, d_bd,
                          d_Wo, d_bo, d_E, d_U, np.asarray([d_gate])])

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
                param -= args.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            head.gate = float(gate_param[0])

            for _ in range(args.value_steps):
                vloss = value_net.update(xb, retb, args.value_lr,
                                         clip_grad=args.grad_clip)
            stats["value_losses"].append(vloss)

    usage = cluster_analysis(cluster_ids, option_indices, k_count)
    summary["option_coverage"] = usage
    summary["update"] = {
        "epochs": args.epochs,
        "batch_size": args.batch,
        "samples": n_total,
        "clip": args.clip,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "lr": args.lr,
        "value_lr": args.value_lr,
        "dest_weight": args.dest_weight,
        "dest_sigma": dest_sigma,
        "temperature_default": args.temperature,
        "advantage_mean": float(raw_adv.mean()) if len(raw_adv) else 0.0,
        "advantage_std": float(raw_adv.std()) if len(raw_adv) else 0.0,
        "policy_loss_mean": float(np.mean(stats["policy_losses"]))
        if stats["policy_losses"] else 0.0,
        "value_loss_mean": float(np.mean(stats["value_losses"]))
        if stats["value_losses"] else 0.0,
        "discrete_ratio_mean": float(np.mean(stats["discrete_ratios"]))
        if stats["discrete_ratios"] else 0.0,
        "role_ratio_mean": float(np.mean(stats["role_ratios"]))
        if stats["role_ratios"] else 0.0,
        "dest_ratio_mean": float(np.mean(stats["dest_ratios"]))
        if stats["dest_ratios"] else 0.0,
        "approx_kl_role": float(np.mean(stats["approx_kl_role"]))
        if stats["approx_kl_role"] else 0.0,
        "clip_fraction_discrete": float(np.mean(stats["clip_fraction_discrete"]))
        if stats["clip_fraction_discrete"] else 0.0,
        "kl_coef": kl_coef,
        "kl_dest_weight": kl_dest_weight,
        "kl_role_vs_bc": float(np.mean(stats["kl_role_vs_bc"]))
        if stats["kl_role_vs_bc"] else 0.0,
        "kl_dest_vs_bc": float(np.mean(stats["kl_dest_vs_bc"]))
        if stats["kl_dest_vs_bc"] else 0.0,
        "reference_policy": reference_actor is not None and kl_coef > 0.0,
        "entropy_coef": entropy_coef,
        "entropy_role_mean": float(np.mean(stats["role_entropies"]))
        if stats["role_entropies"] else 0.0,
        "entropy_option_mean": float(np.mean(stats["option_entropies"]))
        if stats["option_entropies"] else 0.0,
        "option_balance_coef": option_balance_coef,
        "option_balance_loss_mean": float(np.mean(stats["option_balance_loss"]))
        if stats["option_balance_loss"] else 0.0,
        "gate_before": float(stats["gates"][0]) if stats["gates"] else float(head.gate),
        "gate_after": float(head.gate),
        "num_options": int(k_count),
        "rank": int(rank),
        "option_epsilon_behavior": float(getattr(args, "option_epsilon", 0.2)),
        "stall_engage_bonus": stall_bonus,
        "cluster_counts": {
            k: int(v) for k, v in sorted(
                _count(cluster_ids).items())
        },
    }


def _count(items):
    from collections import Counter
    return Counter(items)


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def load_ogppo_actor(path: Path, args):
    actor, data = load_actor(path)
    hidden_dim = actor.hidden_layers[-1]
    roles = data["roles"]
    if isinstance(data.get("ogppo"), dict):
        head = OgppoHead.from_dict(
            data["ogppo"], hidden_dim, len(roles))
    else:
        head = OgppoHead(
            hidden_dim, len(roles),
            num_options=args.num_options, rank=args.rank,
            seed=args.seed, gate=0.0,
            option_epsilon=args.option_epsilon)
    head.option_epsilon = float(args.option_epsilon)
    return actor, head, data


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
    parser.add_argument("--bc-checkpoint", default=None)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--kl-dest-weight", type=float, default=1.0)
    parser.add_argument("--entropy-coef", type=float, default=0.05)
    parser.add_argument("--option-balance-coef", type=float, default=0.02)
    parser.add_argument("--num-options", type=int, default=DEFAULT_NUM_OPTIONS)
    parser.add_argument("--rank", type=int, default=DEFAULT_RANK)
    parser.add_argument("--option-epsilon", type=float,
                        default=DEFAULT_OPTION_EPSILON)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--value-lr", type=float, default=3e-4)
    parser.add_argument("--value-steps", type=int, default=1)
    parser.add_argument("--clip", type=float, default=0.15)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--dest-weight", type=float, default=0.5)
    parser.add_argument("--dest-sigma", type=float, default=DEFAULT_DEST_SIGMA)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--normalize-advantages", action="store_true", default=True)
    parser.add_argument("--no-normalize-advantages", dest="normalize_advantages",
                        action="store_false")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--stall-engage-bonus", type=float, default=-1.0)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    actor, head, actor_data = load_ogppo_actor(checkpoint_path, args)
    if args.stall_engage_bonus < 0.0:
        args.stall_engage_bonus = stall_engage_bonus_from_metadata(actor_data)
    roles = actor_data["roles"]
    schema = actor_data.get("schema", "commander_nn2_v5")
    feature_names = actor_data.get("feature_names", [])
    samples, episode_summaries, data_summary = collect_data(
        Path(args.trajectory), Path(args.episodes), actor, roles,
        args.start_line, args.end_line,
        args.episode_start_line, args.episode_end_line,
        args.temperature, args.dest_sigma,
        zero_history=bool(actor_data.get("zero_history_inputs")),
        option_epsilon_default=args.option_epsilon)
    kept = []
    skipped_options = 0
    for sample in samples:
        if sample.get("option", -1) < 0 or sample.get("old_option_logprob") is None:
            skipped_options += 1
            continue
        if sample.get("old_role_logprob") is None:
            sample["old_role_logprob"] = 0.0
        if sample.get("old_dest_logprob") is None:
            sample["old_dest_logprob"] = 0.0
        sample["cluster"] = cluster_label(sample["features"], feature_names)
        kept.append(sample)
    samples = kept
    if args.max_samples and len(samples) > args.max_samples:
        samples = samples[:args.max_samples]
    if not samples:
        raise SystemExit("no usable OG-PPO transitions collected")
    value_net = load_value(actor_data, actor.input_dim, args.seed)
    reference_actor = None
    if args.bc_checkpoint:
        reference_actor, _ = load_actor(Path(args.bc_checkpoint))
        if reference_actor.input_dim != actor.input_dim:
            raise SystemExit("--bc-checkpoint input dimension does not match actor")
    # compute GAE with base value net (same trajectory grouping)
    from train_ppo_nn2 import compute_gae
    values, advantages, returns = compute_gae(
        samples, value_net, args.gamma, args.gae_lambda)
    summary = {
        "checkpoint_in": str(checkpoint_path),
        "trajectory": str(args.trajectory),
        "trajectory_lines": [args.start_line, args.end_line],
        "episodes": str(args.episodes),
        "roles": roles,
        "data": {
            **data_summary,
            "ogppo_transitions": len(samples),
            "skipped_missing_option": skipped_options,
        },
        "value": {
            "mean": float(np.mean(values)),
            "advantage_mean": float(np.mean(advantages)),
            "advantage_std": float(np.std(advantages)),
            "return_mean": float(np.mean(returns)),
        },
    }
    ppo_update_ogppo(actor, head, value_net, samples, advantages, returns,
                     args, summary, reference_actor=reference_actor)
    weights = actor.to_dict(roles, feature_names, schema)
    weights["hidden"] = actor.hidden
    weights["hidden_layers"] = actor.hidden_layers
    copy_inference_flags(actor_data, weights)
    weights["ogppo"] = head.to_dict()
    weights["value"] = value_net.to_dict()
    weights["ppo"] = summary
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(weights), encoding="utf-8")
    print(f"wrote {out} samples={len(samples)} "
          f"gate={head.gate:.6f} "
          f"option_usage={summary['option_coverage']['option_usage']}")
    print("summary=" + json.dumps({
        k: v for k, v in summary["update"].items()
        if k != "cluster_counts"
    }))
    if args.summary_out:
        sp = Path(args.summary_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
