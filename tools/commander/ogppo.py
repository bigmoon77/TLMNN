"""OG-PPO option head, low-rank corrections, and situation-cluster helpers.

The commander NN2 actor keeps its existing role and destination heads.  An
additional option head chooses one of K short-horizon stances at the start of
each decision, and a zero-initialized scalar gate scales a low-rank,
option-specific correction added to the existing role logits and destination
offsets.  With ``gate == 0`` the corrected outputs are numerically identical to
the legacy checkpoint.

Situation clusters use only existing observation features (no arena/face ID):
health ratio, nearest-enemy distance, nearby enemy count, current ranged
exposure, movement availability, and recent damage taken.
"""
from __future__ import annotations

import math

import numpy as np

DEFAULT_NUM_OPTIONS = 4
DEFAULT_RANK = 2
DEFAULT_OPTION_EPSILON = 0.2

# Feature indices in the NN2 v7 vector (see docs/architecture.md).
HEALTH_RATIO = 0
CURRENT_EXPOSURE = 6
ENEMY_COUNT = 11
NEAREST_ENEMY_DIST = 12
RECENT_DAMAGE_TAKEN = 98
TIME_SINCE_DAMAGE = 71
ON_GROUND = 58
MOVE_REACHABLE = 108


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class OgppoHead:
    """Parameters of the OG-PPO option head and low-rank correction."""

    def __init__(self, hidden_dim: int, role_count: int,
                 num_options: int = DEFAULT_NUM_OPTIONS,
                 rank: int = DEFAULT_RANK, seed: int = 0,
                 gate: float = 0.0,
                 option_epsilon: float = DEFAULT_OPTION_EPSILON):
        if num_options < 1:
            raise ValueError("num_options must be positive")
        if rank < 1:
            raise ValueError("rank must be positive")
        rng = np.random.default_rng(seed)
        self.hidden_dim = int(hidden_dim)
        self.role_count = int(role_count)
        self.num_options = int(num_options)
        self.rank = int(rank)
        self.gate = float(gate)
        self.option_epsilon = float(option_epsilon)
        # Option head zero-initialized so the pre-training option prior is
        # uniform.  E and U are non-zero so the gate gradient is non-zero at
        # gate=0 while the applied correction (gate * E @ U) stays exactly 0.
        self.Wo = np.zeros((self.hidden_dim, self.num_options), dtype=np.float64)
        self.bo = np.zeros(self.num_options, dtype=np.float64)
        self.E = rng.normal(0.0, 0.5, (self.num_options, self.rank)).astype(np.float64)
        self.U = rng.normal(
            0.0, 0.1 / math.sqrt(max(1, self.rank)),
            (self.rank, self.role_count * 3)).astype(np.float64)

    @property
    def output_dim(self) -> int:
        return self.role_count * 3

    def option_logits(self, h: np.ndarray) -> np.ndarray:
        return h @ self.Wo + self.bo

    def option_probs(self, h: np.ndarray) -> np.ndarray:
        return _softmax(self.option_logits(h))

    def correction(self, option_index: int) -> np.ndarray:
        if self.gate == 0.0:
            return np.zeros(self.output_dim, dtype=np.float64)
        return self.gate * (self.E[option_index] @ self.U)

    def corrections_for(self, option_indices: np.ndarray) -> np.ndarray:
        if self.gate == 0.0:
            return np.zeros((len(option_indices), self.output_dim), dtype=np.float64)
        return self.gate * (self.E[option_indices] @ self.U)

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "num_options": int(self.num_options),
            "rank": int(self.rank),
            "gate": float(self.gate),
            "option_epsilon": float(self.option_epsilon),
            "Wo": self.Wo.tolist(),
            "bo": self.bo.tolist(),
            "E": self.E.tolist(),
            "U": self.U.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict, hidden_dim: int,
                  role_count: int) -> "OgppoHead":
        head = cls(
            hidden_dim, role_count,
            num_options=int(data.get("num_options", DEFAULT_NUM_OPTIONS)),
            rank=int(data.get("rank", DEFAULT_RANK)),
            seed=0,
            gate=float(data.get("gate", 0.0)),
            option_epsilon=float(data.get("option_epsilon", 0.0)))
        head.Wo = np.asarray(data["Wo"], dtype=np.float64)
        head.bo = np.asarray(data["bo"], dtype=np.float64)
        head.E = np.asarray(data["E"], dtype=np.float64)
        head.U = np.asarray(data["U"], dtype=np.float64)
        if head.Wo.shape != (hidden_dim, head.num_options):
            raise ValueError("ogppo Wo shape mismatch")
        if head.bo.shape != (head.num_options,):
            raise ValueError("ogppo bo shape mismatch")
        if head.E.shape != (head.num_options, head.rank):
            raise ValueError("ogppo E shape mismatch")
        if head.U.shape != (head.rank, role_count * 3):
            raise ValueError("ogppo U shape mismatch")
        return head

    def copy(self) -> "OgppoHead":
        clone = OgppoHead(
            self.hidden_dim, self.role_count,
            num_options=self.num_options, rank=self.rank, seed=0,
            gate=self.gate, option_epsilon=self.option_epsilon)
        clone.Wo = self.Wo.copy()
        clone.bo = self.bo.copy()
        clone.E = self.E.copy()
        clone.U = self.U.copy()
        return clone


def cluster_label(features, feature_names=None) -> str:
    """Map a v7 feature vector to a deterministic situation-cluster label.

    Pieces: health (normal/low), nearest enemy distance (far/near),
    enemy count (none/present), ranged exposure (hidden/seen), movement
    availability (blocked/ok), recent damage taken (no/yes).  Face IDs are
    never used.
    """
    f = features

    def value(name, fallback_index):
        if feature_names and name in feature_names:
            idx = feature_names.index(name)
            if idx < len(f):
                return float(f[idx])
        return float(f[fallback_index]) if fallback_index < len(f) else 0.0

    health = value("health_ratio", HEALTH_RATIO)
    exposure = value("current_ranged_exposure", CURRENT_EXPOSURE)
    enemies = value("enemy_count", ENEMY_COUNT)
    distance = value("nearest_enemy_dist", NEAREST_ENEMY_DIST)
    damage = value("damage_taken_since_last_decision", RECENT_DAMAGE_TAKEN)
    time_since_damage = value("time_since_damage", TIME_SINCE_DAMAGE)
    move = value("any_reachable_safe_cell", MOVE_REACHABLE)
    on_ground = value("on_ground", ON_GROUND)
    recent_damage = damage > 1e-4 or time_since_damage < 0.9
    move_ok = move >= 0.5 and on_ground >= 0.5
    return "h{}_d{}_e{}_x{}_m{}_g{}".format(
        0 if health < 0.35 else 1,
        0 if distance >= 0.5 else 1,
        0 if enemies <= 1e-9 else 1,
        0 if exposure < 0.01 else 1,
        1 if move_ok else 0,
        1 if recent_damage else 0,
    )


def cluster_analysis(labels, options, num_options: int) -> dict:
    """Coverage and usage diagnostics for clusters and options."""
    from collections import Counter, defaultdict

    labels = list(labels)
    options = [int(o) for o in options]
    total = len(options)
    option_counts = Counter(o for o in options if o >= 0)
    cluster_counts = Counter(labels)
    per_cluster = {}
    by_cluster = defaultdict(Counter)
    for label, option in zip(labels, options):
        if option >= 0:
            by_cluster[label][option] += 1
    for label in sorted(cluster_counts):
        n = cluster_counts[label]
        counts = {str(k): int(by_cluster[label].get(k, 0))
                  for k in range(num_options)}
        rates = {str(k): (by_cluster[label].get(k, 0) / n if n else 0.0)
                 for k in range(num_options)}
        per_cluster[label] = {
            "count": int(n), "option_counts": counts,
            "option_rates": rates,
        }
    usage = {str(k): (option_counts.get(k, 0) / total if total else 0.0)
             for k in range(num_options)}
    p_opt = np.asarray([option_counts.get(k, 0) for k in range(num_options)],
                       dtype=np.float64)
    if total:
        p_opt /= total
    entropy = float(-sum(p * math.log(p) for p in p_opt if p > 0.0))
    # Mutual information between situation cluster and chosen option.
    mi = 0.0
    if total:
        for label, c in cluster_counts.items():
            pc = c / total
            for k in range(num_options):
                joint = by_cluster[label].get(k, 0) / total
                if joint > 0.0 and p_opt[k] > 0.0:
                    mi += joint * math.log(joint / (pc * p_opt[k] + 1e-300) + 1e-300)
    collapsed = None
    if total:
        best_k, best_count = option_counts.most_common(1)[0]
        if best_count / total >= 0.95:
            collapsed = str(best_k)
    return {
        "total": int(total),
        "option_counts": {str(k): int(option_counts.get(k, 0))
                          for k in range(num_options)},
        "option_usage": usage,
        "option_entropy_nats": entropy,
        "cluster_option_mutual_information": mi,
        "clusters": per_cluster,
        "collapsed_option": collapsed,
    }


def orphan_count(option_counts, num_options: int) -> int:
    present = sum(1 for k in range(num_options) if option_counts.get(k, 0) > 0)
    return num_options - present
