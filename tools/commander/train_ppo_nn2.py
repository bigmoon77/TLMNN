"""PPO fine-tuning for the NN2 commander (role distribution + destination head).

Rollouts are the arena trajectory rows appended by ``NeuralCommander2`` while
temperature (or epsilon) exploration is enabled, joined with the terminal
episode rows in ``commander_episodes.jsonl``.  Each decision carries reward v0
components for its decision interval; the episode's reward v0 total minus the
sum of logged decision-interval rewards is credited as the terminal reward
(outcome + final partial interval).  Returns are computed with GAE
(gamma=0.99, lambda=0.95) and the policy is updated with the clipped PPO
surrogate for the mask-respecting role distribution and the Gaussian
destination regression head, plus a learned scalar value head.

Usage:
  py tools/commander/train_ppo_nn2.py \
      --checkpoint run/commander_weights2_v5_128x3_bc.json \
      --trajectory run/commander_trajectory.jsonl --start-line 100 --end-line 200 \
      --episodes run/commander_episodes.jsonl --out run/commander_weights2_v5_128x3_ppo_r1.json
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from train_nn2 import CommanderMlp2
except ImportError:  # pragma: no cover
    from tools.commander.train_nn2 import CommanderMlp2

ROLE_CANONICAL = [
    "engage", "engage-ranged", "retreat", "rally",
    "defend", "guard", "heal", "move",
]
DEFAULT_DEST_SIGMA = 0.15


INFERENCE_FLAG_KEYS = (
    "zero_history_inputs",
    "pure_fallback_ban",
    "conditional_engage_allow",
    "prototype_role_head",
    "stall_break_engage",
    "weapon_availability_mask",
    "weapon_availability_mask_mode",
    "adaptive_cell_refinement",
)


def copy_inference_flags(source: dict, destination: dict) -> None:
    """Carry Java inference flags from the input checkpoint to the output."""
    for key in INFERENCE_FLAG_KEYS:
        if key in source:
            destination[key] = source[key]


def stall_engage_bonus_from_metadata(actor_data: dict) -> float:
    """Engage logit bonus Java applies on stall-burst rows, or 0 when off."""
    stall = actor_data.get("stall_break_engage")
    if isinstance(stall, dict) and stall.get("enabled", True):
        return float(stall.get("engage_logit_bonus", 30.0))
    return 0.0


def load_actor(path: Path) -> tuple[CommanderMlp2, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    roles = data["roles"]
    hidden_layers = data.get("hidden_layers") or [data["hidden"]]
    input_dim = int(data["input_dim"])
    model = CommanderMlp2(input_dim, hidden_layers, len(roles), seed=0)
    for i in range(1, len(hidden_layers) + 1):
        model.weights[i - 1] = np.asarray(data[f"W{i}"], dtype=np.float64)
        model.biases[i - 1] = np.asarray(data[f"b{i}"], dtype=np.float64)
    model.Wr = np.asarray(data["Wr"], dtype=np.float64)
    model.br = np.asarray(data["br"], dtype=np.float64)
    model.Wd = np.asarray(data["Wd"], dtype=np.float64)
    model.bd = np.asarray(data["bd"], dtype=np.float64)
    return model, data


class ValueNet:
    def __init__(self, input_dim: int, hidden=(128, 128), seed: int = 0):
        rng = np.random.default_rng(seed)
        self.hidden_layers = [int(h) for h in hidden]
        self.weights = []
        self.biases = []
        prev = input_dim
        for width in self.hidden_layers:
            self.weights.append(
                rng.normal(0.0, 1.0 / math.sqrt(prev), (prev, width)).astype(np.float64))
            self.biases.append(np.zeros(width, dtype=np.float64))
            prev = width
        self.Wv = rng.normal(0.0, 0.1 / math.sqrt(prev), (prev, 1)).astype(np.float64)
        self.bv = np.zeros(1, dtype=np.float64)
        self.params = []
        for W, b in zip(self.weights, self.biases):
            self.params.extend([W, b])
        self.params.extend([self.Wv, self.bv])
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.step = 0

    def forward(self, x: np.ndarray):
        activations = [x]
        h = x
        for W, b in zip(self.weights, self.biases):
            h = np.tanh(h @ W + b)
            activations.append(h)
        value = (h @ self.Wv + self.bv).reshape(-1)
        return value, activations

    def predict(self, x: np.ndarray) -> np.ndarray:
        value, _ = self.forward(x)
        return value

    def update(self, x: np.ndarray, target: np.ndarray, lr: float,
               clip_grad: float = 5.0) -> float:
        n = len(x)
        if n == 0:
            return 0.0
        value, activations = self.forward(x)
        diff = value - target
        loss = float(np.mean(diff * diff))
        dv = (2.0 * diff / n).reshape(n, 1)
        h_last = activations[-1]
        dWv = h_last.T @ dv
        dbv = dv.sum(axis=0)
        dh = dv @ self.Wv.T
        layer_grads = [None] * len(self.weights)
        for layer in range(len(self.weights) - 1, -1, -1):
            h_out = activations[layer + 1]
            dz = dh * (1.0 - h_out ** 2)
            layer_grads[layer] = (activations[layer].T @ dz, dz.sum(axis=0))
            if layer > 0:
                dh = dz @ self.weights[layer].T
        grads = []
        for dW, db in layer_grads:
            grads.extend([dW, db])
        grads.extend([dWv, dbv])
        self.step += 1
        for j, (param, grad) in enumerate(zip(self.params, grads)):
            norm = float(np.linalg.norm(grad))
            if clip_grad > 0.0 and norm > clip_grad:
                grad = grad * (clip_grad / norm)
            self.m[j] = 0.9 * self.m[j] + 0.1 * grad
            self.v[j] = 0.999 * self.v[j] + 0.001 * grad * grad
            m_hat = self.m[j] / (1.0 - 0.9 ** self.step)
            v_hat = self.v[j] / (1.0 - 0.999 ** self.step)
            param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return loss

    def to_dict(self) -> dict:
        out = {
            "hidden_layers": self.hidden_layers,
            "Wv": self.Wv.tolist(),
            "bv": self.bv.tolist(),
        }
        for i, (W, b) in enumerate(zip(self.weights, self.biases), start=1):
            out[f"W{i}"] = W.tolist()
            out[f"b{i}"] = b.tolist()
        return out


def load_value(data: dict, input_dim: int, seed: int) -> ValueNet:
    vdata = data.get("value")
    if not vdata:
        return ValueNet(input_dim, hidden=(128, 128), seed=seed)
    net = ValueNet(input_dim, hidden=vdata.get("hidden_layers", [128, 128]), seed=seed)
    for i, width in enumerate(net.hidden_layers, start=1):
        net.weights[i - 1] = np.asarray(vdata[f"W{i}"], dtype=np.float64)
        net.biases[i - 1] = np.asarray(vdata[f"b{i}"], dtype=np.float64)
    net.Wv = np.asarray(vdata["Wv"], dtype=np.float64)
    net.bv = np.asarray(vdata["bv"], dtype=np.float64)
    net.params = []
    for W, b in zip(net.weights, net.biases):
        net.params.extend([W, b])
    net.params.extend([net.Wv, net.bv])
    net.m = [np.zeros_like(p) for p in net.params]
    net.v = [np.zeros_like(p) for p in net.params]
    return net


def iter_lines(path: Path, start_line: int | None, end_line: int | None):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if start_line is not None and line_no < start_line:
                continue
            if end_line is not None and line_no > end_line:
                break
            if line.strip():
                yield line_no, line


def load_episode_rows(path: Path, start_line: int | None, end_line: int | None):
    by_key = {}
    all_rows = []
    for _, line in iter_lines(path, start_line, end_line):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        all_rows.append(row)
        if "arena" in row and "episode" in row:
            by_key[(str(row["arena"]), int(row["episode"]))] = row
    return by_key, all_rows


def extract_features(maid: dict, input_dim: int) -> np.ndarray | None:
    model_features = maid.get("nn2ModelFeatures")
    if isinstance(model_features, list) and len(model_features) >= input_dim:
        return np.asarray(model_features[:input_dim], dtype=np.float64)
    base = maid.get("nn2Features")
    if not isinstance(base, list) or len(base) != 85:
        return None
    parts = [base]
    history = maid.get("history")
    hist_features = history.get("features") if isinstance(history, dict) else None
    if isinstance(hist_features, list) and len(hist_features) >= 16:
        parts.append(hist_features[:16])
    else:
        parts.append([0.0] * 16)
    risk = maid.get("nn2RiskFeatures")
    if isinstance(risk, list) and len(risk) >= 8:
        parts.append(risk[:8])
    else:
        parts.append([0.0] * 8)
    if input_dim >= 113 and isinstance(maid.get("nn2OutcomeFeatures"), list):
        parts.append(maid["nn2OutcomeFeatures"][:4])
    vector = []
    for part in parts:
        vector.extend(float(v) for v in part)
    if len(vector) < input_dim:
        vector.extend([0.0] * (input_dim - len(vector)))
    return np.asarray(vector[:input_dim], dtype=np.float64)


def allowed_role_mask(record: dict, maid: dict, roles: list[str]) -> np.ndarray:
    logged = maid.get("allowedRoles")
    mask = np.zeros(len(roles), dtype=bool)
    if isinstance(logged, list) and logged:
        allowed = set(str(r) for r in logged)
        for i, role in enumerate(roles):
            if role in allowed:
                mask[i] = True
        if mask.any():
            return mask
    action_mask = maid.get("mask") or {}
    has_target = record.get("target") is not None or int(record.get("enemies") or 0) > 0
    for i, role in enumerate(roles):
        if role == "engage":
            ok = bool(action_mask.get("melee")) and has_target
        elif role == "engage-ranged":
            ok = bool(action_mask.get("ranged")) and has_target
        elif role == "retreat":
            ok = bool(action_mask.get("move"))
        elif role == "move":
            ok = bool(action_mask.get("move"))
        elif role == "rally":
            ok = bool(action_mask.get("move")) or bool(action_mask.get("hold"))
        elif role == "defend":
            ok = bool(action_mask.get("defend"))
        elif role == "guard":
            ok = bool(action_mask.get("guard"))
        elif role == "heal":
            ok = bool(action_mask.get("heal"))
        else:
            ok = False
        if not action_mask:
            ok = role in ("rally", "retreat")
        mask[i] = ok
    return mask


def mask_log_softmax(logits: np.ndarray, mask: np.ndarray, temperature: float):
    scaled = logits / max(temperature, 1e-6)
    masked = np.where(mask, scaled, -np.inf)
    max_v = np.max(masked, axis=1, keepdims=True)
    max_v = np.where(np.isfinite(max_v), max_v, 0.0)
    exp_v = np.where(mask, np.exp(masked - max_v), 0.0)
    denom = exp_v.sum(axis=1, keepdims=True)
    denom = np.maximum(denom, 1e-300)
    probs = exp_v / denom
    log_probs = masked - max_v - np.log(denom)
    return probs, log_probs


def gaussian_logprob(action: np.ndarray, mean: np.ndarray, sigma: float) -> np.ndarray:
    z = (action - mean) / sigma
    return (-0.5 * z * z - math.log(sigma * math.sqrt(2.0 * math.pi))).sum(axis=1)


def collect_data(trajectory_path: Path, episodes_path: Path, model: CommanderMlp2,
                 roles: list[str], start_line: int | None, end_line: int | None,
                 episode_start_line: int | None, episode_end_line: int | None,
                 default_temperature: float, dest_sigma: float,
                 zero_history: bool = False, option_epsilon_default: float = 0.2):
    episode_by_key, _ = load_episode_rows(
        episodes_path, episode_start_line, episode_end_line)
    transitions = defaultdict(list)
    episode_interval_sum = defaultdict(float)
    seen_episode_keys = set()
    rows_used = 0
    skipped = defaultdict(int)
    input_dim = model.input_dim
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
        record_option_epsilon = float(
            record.get("ogppoOptionEpsilon", option_epsilon_default) or 0.0)
        record_option_epsilon = max(0.0, min(1.0, record_option_epsilon))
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
                # Match Java inference for checkpoints trained with the
                # zero_history_inputs history ablation (indices 85-100).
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
            option_value = maid.get("ogppoOption")
            try:
                option = int(option_value) if option_value is not None else -1
            except (TypeError, ValueError):
                option = -1
            old_option_logprob = maid.get("ogppoOptionLogprob")
            dest_offset = maid.get("destOffset")
            if isinstance(dest_offset, list) and len(dest_offset) >= 2:
                dest_action = np.asarray(dest_offset[:2], dtype=np.float64)
            else:
                # Fallback for trajectories without explicit sampled offsets.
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
                "old_option_logprob": None if old_option_logprob is None
                else float(old_option_logprob),
                "option_epsilon": float(maid.get(
                    "ogppoOptionEpsilon", record_option_epsilon)
                    if maid.get("ogppoOptionEpsilon") is not None
                    else record_option_epsilon),
                "reward": interval_reward,
            }
            transitions[(scope, episode, transition["maid"])].append(transition)

    # Fallback old logprobs if a trajectory predates the explicit logging.
    need_role = [t for seq in transitions.values() for t in seq
                 if t["old_role_logprob"] is None]
    need_dest = [t for seq in transitions.values() for t in seq
                 if t["old_dest_logprob"] is None]
    if need_role or need_dest:
        x_all = np.asarray([t["features"] for t in (need_role + need_dest)],
                           dtype=np.float64) if (need_role or need_dest) else None
        if need_role:
            x_role = np.asarray([t["features"] for t in need_role], dtype=np.float64)
            _, logits, _ = model.forward(x_role)
            masks = np.asarray([t["allowed"] for t in need_role], dtype=bool)
            temps = np.asarray([t["temperature"] for t in need_role], dtype=np.float64)
            for i, t in enumerate(need_role):
                _, logp = mask_log_softmax(logits[i:i + 1], masks[i:i + 1], temps[i])
                t["old_role_logprob"] = float(logp[0, t["role"]])
        if need_dest:
            x_dest = np.asarray([t["features"] for t in need_dest], dtype=np.float64)
            _, _, dest_all = model.forward(x_dest)
            for i, t in enumerate(need_dest):
                raw_means = np.clip(
                    dest_all[i, t["role"]], -4.0, 4.0).reshape(1, 2)
                lp = gaussian_logprob(
                    t["dest_action"].reshape(1, 2), raw_means, dest_sigma)
                t["old_dest_logprob"] = float(lp[0])

    # Terminal remainder reward (episode reward v0 total minus logged interval sum)
    # and done flags.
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
            "length": len(seq),
            "completed": terminal_rem is not None,
            "terminal_remainder": terminal_rem,
        })
    return samples, episode_summaries, {
        "trajectory_rows": rows_used,
        "skipped": dict(skipped),
        "transitions": len(samples),
        "episode_maid_trajectories": len(episode_summaries),
        "completed_trajectories": sum(1 for e in episode_summaries if e["completed"]),
        "mean_interval_reward": float(np.mean([s["reward"] for s in samples]))
        if samples else 0.0,
    }


def compute_gae(samples: list[dict], value_net: ValueNet,
                gamma: float, gae_lambda: float):
    by_traj = defaultdict(list)
    for idx, s in enumerate(samples):
        by_traj[(s["scope"], s["episode"], s["maid"])].append(idx)
    x_all = np.asarray([s["features"] for s in samples], dtype=np.float64)
    values = value_net.predict(x_all) if len(samples) else np.zeros(0)
    advantages = np.zeros(len(samples), dtype=np.float64)
    returns = np.zeros(len(samples), dtype=np.float64)
    for key, indices in by_traj.items():
        indices.sort(key=lambda idx: (samples[idx]["tick"], samples[idx]["decision"]))
        gae = 0.0
        next_value = 0.0
        for pos in range(len(indices) - 1, -1, -1):
            idx = indices[pos]
            s = samples[idx]
            if pos == len(indices) - 1:
                if s["done"] >= 0.5:
                    next_value = 0.0
                else:
                    next_value = float(values[idx])
            delta = s["reward"] + gamma * next_value - float(values[idx])
            gae = delta + gamma * gae_lambda * (0.0 if s["done"] >= 0.5 else 1.0) * gae
            advantages[idx] = gae
            returns[idx] = gae + float(values[idx])
            next_value = float(values[idx])
    return values, advantages, returns


def ppo_update(actor: CommanderMlp2, value_net: ValueNet, samples: list[dict],
               advantages: np.ndarray, returns: np.ndarray,
               args, summary: dict, reference: CommanderMlp2 | None = None):
    x = np.asarray([s["features"] for s in samples], dtype=np.float64)
    roles = np.asarray([s["role"] for s in samples], dtype=np.int64)
    allowed = np.asarray([s["allowed"] for s in samples], dtype=bool)
    temps = np.asarray([s["temperature"] for s in samples], dtype=np.float64)
    epsilons = np.asarray([s.get("epsilon", 0.0) for s in samples], dtype=np.float64)
    dest_actions = np.asarray([s["dest_action"] for s in samples], dtype=np.float64)
    old_role_lp = np.asarray([s["old_role_logprob"] for s in samples], dtype=np.float64)
    old_dest_lp = np.asarray([s["old_dest_logprob"] for s in samples], dtype=np.float64)
    raw_adv = advantages.copy()
    if args.normalize_advantages:
        adv_std = float(advantages.std())
        if adv_std > 1e-8:
            advantages = (advantages - advantages.mean()) / adv_std
    else:
        advantages = advantages

    params = []
    for W, b in zip(actor.weights, actor.biases):
        params.extend([W, b])
    params.extend([actor.Wr, actor.br, actor.Wd, actor.bd])
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    n_total = len(samples)
    rng = np.random.default_rng(args.seed)
    dest_sigma = args.dest_sigma
    role_count = len(summary["roles"])
    kl_coef = float(getattr(args, "kl_coef", 0.0) or 0.0)
    kl_dest_weight = float(getattr(args, "kl_dest_weight", 1.0) or 0.0)
    entropy_coef = float(getattr(args, "entropy_coef", 0.0) or 0.0)
    stall_engage_bonus = float(getattr(args, "stall_engage_bonus", 0.0) or 0.0)
    engage_idx = summary["roles"].index("engage") if "engage" in summary["roles"] else None
    ref_logits_all = None
    ref_dest_all = None
    if reference is not None and kl_coef > 0.0:
        _, ref_logits_all, ref_dest_all = reference.forward(x)
        ref_dest_all = np.clip(ref_dest_all, -4.0, 4.0)
    stats = {
        "policy_losses": [], "value_losses": [], "role_ratios": [],
        "dest_ratios": [], "approx_kl_role": [], "clip_fraction_role": [],
        "dest_pg_losses": [], "kl_role_vs_bc": [], "kl_dest_vs_bc": [],
        "role_entropies": [],
    }
    for epoch in range(args.epochs):
        perm = rng.permutation(n_total)
        for start in range(0, n_total, args.batch):
            idx = perm[start:start + args.batch]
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
            ab = advantages[idx]
            retb = returns[idx]
            ref_logits_b = ref_logits_all[idx] if ref_logits_all is not None else None
            ref_dest_b = ref_dest_all[idx] if ref_dest_all is not None else None

            # ---- actor forward ----
            activations, h_last = actor._hidden_forward(xb)
            logits = h_last @ actor.Wr + actor.br
            if stall_engage_bonus != 0.0 and engage_idx is not None:
                # NeuralCommander2 adds this bonus when the stall breaker has
                # temporarily allowed engage; the trajectory's allowedRoles
                # records exactly those rows.
                stall_rows = mb[:, engage_idx]
                if np.any(stall_rows):
                    logits = logits.copy()
                    logits[stall_rows, engage_idx] += stall_engage_bonus
                    if ref_logits_b is not None:
                        ref_logits_b = ref_logits_b.copy()
                        ref_logits_b[stall_rows, engage_idx] += stall_engage_bonus
            dest_flat = h_last @ actor.Wd + actor.bd
            dest_raw = dest_flat.reshape(n, role_count, 2)
            dest_clipped = np.clip(dest_raw, -4.0, 4.0)
            dest_mean = dest_clipped[np.arange(n), rb]
            # Base temperature-scaled probabilities plus optional epsilon-uniform
            # mixture, matching NeuralCommander2's recorded behavior policy.
            scaled_logits = logits / tb[:, None]
            masked_scaled = np.where(mb, scaled_logits, -np.inf)
            max_scaled = np.max(masked_scaled, axis=1, keepdims=True)
            exp_scaled = np.where(mb, np.exp(masked_scaled - max_scaled), 0.0)
            denom = np.maximum(exp_scaled.sum(axis=1, keepdims=True), 1e-300)
            base_probs = exp_scaled / denom
            allowed_count = np.maximum(mb.sum(axis=1, keepdims=True), 1)
            selected_base_prob = base_probs[np.arange(n), rb]
            mixed_prob = (1.0 - eb) * selected_base_prob + eb / allowed_count[:, 0]
            role_lp = np.log(np.maximum(mixed_prob, 1e-300))
            # d log(mixed_prob) / d logit = ((1-eps)*p_a / mixed_prob) * (onehot - p)/T
            mix_scale = (1.0 - eb) * selected_base_prob / np.maximum(mixed_prob, 1e-300)
            # SAC-style entropy bonus: H(pi) over the mask-valid role policy at
            # the behavior temperature. Masked log-probabilities are zeroed so
            # 0 * -inf cannot produce NaN.
            log_p_safe = np.where(
                mb, masked_scaled - max_scaled - np.log(denom), 0.0)
            role_entropy = -np.sum(base_probs * log_p_safe, axis=1)
            stats["role_entropies"].append(float(np.mean(role_entropy)))
            dest_lp = gaussian_logprob(yb, dest_mean, dest_sigma)

            log_ratio_role = np.clip(role_lp - old_rlp, -20.0, 20.0)
            log_ratio_dest = np.clip(dest_lp - old_dlp, -20.0, 20.0)
            ratio_role = np.exp(log_ratio_role)
            ratio_dest = np.exp(log_ratio_dest)

            def clipped_surrogate(ratio, adv):
                unclipped = ratio * adv
                clipped = np.clip(ratio, 1.0 - args.clip, 1.0 + args.clip) * adv
                chosen = np.minimum(unclipped, clipped)
                # Gradient is zero where the clipped branch is selected.
                grad_active = ~(((adv > 0.0) & (ratio > 1.0 + args.clip))
                                | ((adv < 0.0) & (ratio < 1.0 - args.clip)))
                return chosen, grad_active.astype(np.float64)

            role_chosen, role_active = clipped_surrogate(ratio_role, ab)
            dest_chosen, dest_active = clipped_surrogate(ratio_dest, ab)
            # KL constraint toward the fixed BC/reference policy (masked role
            # distribution + Gaussian destination mean). Diagonally Gaussian
            # destination KL with fixed sigma reduces to squared mean difference.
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
                log_p = masked_scaled - max_scaled - np.log(denom)
                log_p_safe = np.where(mb, log_p, 0.0)
                ref_logp_safe = np.where(mb, ref_logp, 0.0)
                kl_rows = np.sum(
                    base_probs * (log_p_safe - ref_logp_safe), axis=1)
                kl_role_mean = float(np.mean(kl_rows))
                # d KL(p || q) / d z_j = p_j * (log p_j - log q_j - KL) / T
                dkl_dlogits = base_probs * (
                    log_p_safe - ref_logp_safe - kl_rows[:, None]) / tb[:, None]
                dkl_dlogits = np.where(mb, dkl_dlogits, 0.0)
                if ref_dest_b is not None:
                    ref_mean = ref_dest_b[np.arange(n), rb]
                    diff = dest_mean - ref_mean
                    kl_dest_rows = np.sum(diff * diff, axis=1) / (2.0 * dest_sigma ** 2)
                    kl_dest_mean = float(np.mean(kl_dest_rows))
                    dkl_dmean = diff / (dest_sigma ** 2)
                stats["kl_role_vs_bc"].append(kl_role_mean)
                stats["kl_dest_vs_bc"].append(kl_dest_mean)
            policy_loss = -float(np.mean(role_chosen)) \
                - args.dest_weight * float(np.mean(dest_chosen))
            if ref_logits_b is not None:
                policy_loss += kl_coef * kl_role_mean \
                    + kl_coef * kl_dest_weight * kl_dest_mean
            stats["policy_losses"].append(float(np.mean(role_chosen)))
            stats["dest_pg_losses"].append(float(np.mean(dest_chosen)))
            stats["role_ratios"].append(float(ratio_role.mean()))
            stats["dest_ratios"].append(float(ratio_dest.mean()))
            stats["approx_kl_role"].append(
                float(np.mean(old_rlp - role_lp)))
            stats["clip_fraction_role"].append(
                float(np.mean(np.abs(ratio_role - 1.0) > args.clip)))

            # dL/dlogp_new for minimization; L = -mean(ratio * adv).
            dL_dlogp_role = (-ratio_role * ab * role_active) / n
            dL_dlogp_dest = (-args.dest_weight * ratio_dest * ab * dest_active) / n

            # Role logprob gradient for the (possibly epsilon-mixed) policy:
            # d log p_a / d logit = (onehot(a) - p) / T.
            dlogits = -base_probs.copy()
            dlogits[np.arange(n), rb] += 1.0
            dlogits /= tb[:, None]
            dlogits *= (dL_dlogp_role * mix_scale)[:, None]
            if dkl_dlogits is not None:
                dlogits += (kl_coef / n) * dkl_dlogits
            if entropy_coef != 0.0:
                # Minimize -entropy_coef * H(pi), so dL/dz adds
                # +entropy_coef * p * (log p + H) / T for each valid role.
                entropy_grad = base_probs * (
                    log_p_safe + role_entropy[:, None]) / tb[:, None]
                dlogits += (entropy_coef / n) * np.where(mb, entropy_grad, 0.0)
            # Masked entries must have zero probability/gradient.
            dlogits = np.where(mb, dlogits, 0.0)

            # Destination Gaussian logprob gradient wrt clipped mean.
            dmean = dL_dlogp_dest[:, None] * (yb - dest_mean) / (dest_sigma ** 2)
            if dkl_dmean is not None:
                dmean = dmean + (kl_coef * kl_dest_weight / n) * dkl_dmean
            clamp_mask = (dest_raw[np.arange(n), rb] > -4.0) \
                & (dest_raw[np.arange(n), rb] < 4.0)
            # If both coordinates are outside their bounds, zero the corresponding
            # gradient component.
            dmean = dmean * clamp_mask
            dest_dense = np.zeros((n, role_count * 2), dtype=np.float64)
            dest_dense[np.arange(n), rb * 2] = dmean[:, 0]
            dest_dense[np.arange(n), rb * 2 + 1] = dmean[:, 1]

            dh_last = dlogits @ actor.Wr.T + dest_dense @ actor.Wd.T
            head_grads = [
                h_last.T @ dlogits,
                dlogits.sum(axis=0),
                h_last.T @ dest_dense,
                dest_dense.sum(axis=0),
            ]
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
            grads.extend(head_grads)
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

            # ---- value head update ----
            for _ in range(args.value_steps):
                vloss = value_net.update(xb, retb, args.value_lr,
                                         clip_grad=args.grad_clip)
            stats["value_losses"].append(vloss)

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
        "role_ratio_mean": float(np.mean(stats["role_ratios"]))
        if stats["role_ratios"] else 0.0,
        "dest_ratio_mean": float(np.mean(stats["dest_ratios"]))
        if stats["dest_ratios"] else 0.0,
        "approx_kl_role": float(np.mean(stats["approx_kl_role"]))
        if stats["approx_kl_role"] else 0.0,
        "clip_fraction_role": float(np.mean(stats["clip_fraction_role"]))
        if stats["clip_fraction_role"] else 0.0,
        "kl_coef": kl_coef,
        "kl_dest_weight": kl_dest_weight,
        "kl_role_vs_bc": float(np.mean(stats["kl_role_vs_bc"]))
        if stats["kl_role_vs_bc"] else 0.0,
        "kl_dest_vs_bc": float(np.mean(stats["kl_dest_vs_bc"]))
        if stats["kl_dest_vs_bc"] else 0.0,
        "reference_policy": reference is not None and kl_coef > 0.0,
        "entropy_coef": entropy_coef,
        "entropy_role_mean": float(np.mean(stats["role_entropies"]))
        if stats["role_entropies"] else 0.0,
        "stall_engage_bonus": stall_engage_bonus,
    }


def main():
    parser = argparse.ArgumentParser(description="PPO fine-tune NN2 commander")
    parser.add_argument("--checkpoint", required=True,
                        help="actor weights JSON (BC or previous PPO checkpoint)")
    parser.add_argument("--trajectory", default="run/commander_trajectory.jsonl")
    parser.add_argument("--start-line", type=int, default=None)
    parser.add_argument("--end-line", type=int, default=None)
    parser.add_argument("--episodes", default="run/commander_episodes.jsonl")
    parser.add_argument("--episode-start-line", type=int, default=None)
    parser.add_argument("--episode-end-line", type=int, default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--copy-tools", default=None)
    parser.add_argument("--summary-out", default=None)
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
    parser.add_argument("--bc-checkpoint", default=None,
                        help="fixed BC/reference actor for the KL constraint")
    parser.add_argument("--kl-coef", type=float, default=0.0,
                        help="weak KL penalty coefficient toward --bc-checkpoint")
    parser.add_argument("--kl-dest-weight", type=float, default=1.0,
                        help="relative weight of destination Gaussian KL vs role KL")
    parser.add_argument("--entropy-coef", "--entropy-temperature", dest="entropy_coef",
                        type=float, default=0.05,
                        help="SAC-style entropy bonus coefficient (temperature) on "
                             "the mask-valid role policy; default 0.05, 0 disables")
    parser.add_argument("--entropy-coef-override", dest="entropy_coef", type=float,
                        help=argparse.SUPPRESS)
    parser.add_argument("--stall-engage-bonus", type=float, default=-1.0,
                        help="logit bonus Java adds to engage on stall-burst rows; "
                             "negative auto-detects from checkpoint stall_break_engage")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    actor, actor_data = load_actor(checkpoint_path)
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
        zero_history=bool(actor_data.get("zero_history_inputs")))
    if args.max_samples and len(samples) > args.max_samples:
        # Keep whole trajectories up to the cap by tick order.
        samples = samples[:args.max_samples]
    if not samples:
        raise SystemExit("no usable transitions collected")
    value_net = load_value(actor_data, actor.input_dim, args.seed)
    reference_actor = None
    if args.bc_checkpoint:
        reference_actor, _ = load_actor(Path(args.bc_checkpoint))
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
        "value": {
            "mean": float(np.mean(values)),
            "advantage_mean": float(np.mean(advantages)),
            "advantage_std": float(np.std(advantages)),
            "return_mean": float(np.mean(returns)),
        },
    }
    ppo_update(actor, value_net, samples, advantages, returns, args, summary,
               reference=reference_actor)
    weights = actor.to_dict(roles, feature_names, schema)
    weights["hidden"] = actor.hidden
    weights["hidden_layers"] = actor.hidden_layers
    copy_inference_flags(actor_data, weights)
    weights["value"] = value_net.to_dict()
    weights["ppo"] = summary
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(weights), encoding="utf-8")
    print(f"wrote {out} samples={len(samples)}"
          f" trajectories={data_summary['episode_maid_trajectories']}"
          f" completed={data_summary['completed_trajectories']}")
    print("summary=" + json.dumps(summary["update"]))
    if args.summary_out:
        sp = Path(args.summary_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.copy_tools:
        cp = Path(args.copy_tools)
        cp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out, cp)
        print(f"copied {cp}")


if __name__ == "__main__":
    main()
