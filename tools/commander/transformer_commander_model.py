"""NumPy Transformer commander v1 model (shared by training and parity checks).

Token layout (76 tokens):
  0       commander
  1..3    maid slots (up to 3)
  4..11   enemy slots (up to 8, padded + masked)
  12..27  spatial summary (4x4 regions)
  28..75  candidate cells (up to 48, padded + masked)

Each token input is:
  type_embedding[type] + feature_proj(content) + b + pos_proj(relative_pos) + b
followed by 3 Pre-LN Transformer encoder layers (d_model=128, 4 heads,
FFN=384, GELU). Heads:
  - role classification over 8 roles for each maid slot,
  - enemy pointer (8 enemy slots + none) for each maid slot,
  - candidate cell pointer (48 slots) for each maid slot,
  - scalar value from the commander token.

Only NumPy is used. The file intentionally mirrors
TransformerCommanderModel.java so the Python/Java numeric parity test can
compare forward outputs on fixed inputs.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

TOKEN_COUNT = 76
CONTENT_DIM = 96
POS_DIM = 6
NUM_TYPES = 5
TYPE_COMMANDER = 0
TYPE_MAID = 1
TYPE_ENEMY = 2
TYPE_SPATIAL = 3
TYPE_CANDIDATE = 4
MAX_MAIDS = 3
MAX_ENEMIES = 8
NUM_SPATIAL = 16
MAX_CANDIDATES = 48
ROLE_COUNT = 8
POINTER_NONE_INDEX = MAX_ENEMIES
DEFAULT_D_MODEL = 128
DEFAULT_LAYERS = 3
DEFAULT_HEADS = 4
DEFAULT_FFN = 384
EPSILON = 1e-5
GELU_CONST = 0.7978845608028654
GELU_COEF = 0.044715
MODEL_SCHEMA = "commander_transformer_v1"
ROLES = [
    "engage",
    "engage-ranged",
    "retreat",
    "rally",
    "defend",
    "guard",
    "heal",
    "move",
]
COMMANDER_INDEX = 0
MAID_START = 1
ENEMY_START = MAID_START + MAX_MAIDS
SPATIAL_START = ENEMY_START + MAX_ENEMIES
CANDIDATE_START = SPATIAL_START + NUM_SPATIAL


def clamp01(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def clamp_signed(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return max(-1.0, min(1.0, value))


def gelu(x: np.ndarray) -> np.ndarray:
    inner = GELU_CONST * (x + GELU_COEF * x * x * x)
    return 0.5 * x * (1.0 + np.tanh(inner))


def gelu_backward(x: np.ndarray, grad: np.ndarray) -> np.ndarray:
    inner = GELU_CONST * (x + GELU_COEF * x * x * x)
    t = np.tanh(inner)
    dt = (1.0 - t * t) * GELU_CONST * (1.0 + 3.0 * GELU_COEF * x * x)
    return grad * (0.5 * (1.0 + t) + 0.5 * x * dt)


def layer_norm_forward(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    var = (centered * centered).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + EPSILON)
    xhat = centered * inv
    out = xhat * gamma + beta
    return out, (xhat, inv)


def layer_norm_backward(dy: np.ndarray, cache, gamma: np.ndarray):
    xhat, inv = cache
    reduce_axes = tuple(range(dy.ndim - 1))
    dgamma = (dy * xhat).sum(axis=reduce_axes)
    dbeta = dy.sum(axis=reduce_axes)
    dxhat = dy * gamma
    mean1 = dxhat.mean(axis=-1, keepdims=True)
    mean2 = (dxhat * xhat).mean(axis=-1, keepdims=True)
    dx = inv * (dxhat - mean1 - xhat * mean2)
    return dx, dgamma, dbeta


def softmax(x: np.ndarray, axis=-1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


class TransformerCommanderModel:
    """Small Transformer with manual NumPy backward pass for BC training."""

    def __init__(self, d_model: int = DEFAULT_D_MODEL, layers: int = DEFAULT_LAYERS,
                 heads: int = DEFAULT_HEADS, ffn: int = DEFAULT_FFN,
                 role_count: int = ROLE_COUNT, seed: int = 0, dtype=np.float64):
        self.d_model = int(d_model)
        self.layers = int(layers)
        self.heads = int(heads)
        self.ffn = int(ffn)
        self.role_count = int(role_count)
        self.dtype = dtype
        self.head_dim = self.d_model // self.heads
        if self.head_dim * self.heads != self.d_model:
            raise ValueError("d_model must be divisible by heads")
        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {}

        def init(name, shape, scale=None):
            if scale is None:
                scale = 1.0 / math.sqrt(shape[0]) if len(shape) >= 2 else 0.0
            if len(shape) == 1:
                self.params[name] = np.zeros(shape, dtype=dtype)
            else:
                self.params[name] = rng.normal(0.0, scale, shape).astype(dtype)

        init("type_embedding", (NUM_TYPES, self.d_model), scale=0.05)
        init("feature_proj", (CONTENT_DIM, self.d_model), scale=1.0 / math.sqrt(CONTENT_DIM))
        init("feature_bias", (self.d_model,))
        init("pos_proj", (POS_DIM, self.d_model), scale=1.0 / math.sqrt(POS_DIM))
        init("pos_bias", (self.d_model,))
        for layer in range(self.layers):
            prefix = f"l{layer}."
            init(prefix + "ln1_g", (self.d_model,))
            self.params[prefix + "ln1_g"][:] = 1.0
            init(prefix + "ln1_b", (self.d_model,))
            init(prefix + "wqkv", (self.d_model, 3 * self.d_model))
            init(prefix + "bqkv", (3 * self.d_model,))
            init(prefix + "wo", (self.d_model, self.d_model))
            init(prefix + "bo", (self.d_model,))
            init(prefix + "ln2_g", (self.d_model,))
            self.params[prefix + "ln2_g"][:] = 1.0
            init(prefix + "ln2_b", (self.d_model,))
            init(prefix + "w1", (self.d_model, self.ffn))
            init(prefix + "b1", (self.ffn,))
            init(prefix + "w2", (self.ffn, self.d_model))
            init(prefix + "b2", (self.d_model,))
        init("final_ln_g", (self.d_model,))
        self.params["final_ln_g"][:] = 1.0
        init("final_ln_b", (self.d_model,))
        init("role_w", (self.d_model, self.role_count), scale=1.0 / math.sqrt(self.d_model))
        init("role_b", (self.role_count,))
        init("enemy_query_w", (self.d_model, self.d_model))
        init("enemy_query_b", (self.d_model,))
        init("enemy_key_w", (self.d_model, self.d_model))
        init("enemy_key_b", (self.d_model,))
        init("enemy_none_w", (self.d_model,), scale=1.0 / math.sqrt(self.d_model))
        init("enemy_none_b", (1,))
        init("candidate_query_w", (self.d_model, self.d_model))
        init("candidate_query_b", (self.d_model,))
        init("candidate_key_w", (self.d_model, self.d_model))
        init("candidate_key_b", (self.d_model,))
        init("value_w", (self.d_model,), scale=1.0 / math.sqrt(self.d_model))
        init("value_b", (1,))

    # ------------------------------------------------------------ forward
    def forward(self, content: np.ndarray, pos: np.ndarray, token_types: np.ndarray,
                token_mask: np.ndarray, cache: bool = False):
        p = self.params
        dtype = self.dtype
        content = np.asarray(content, dtype=dtype)
        pos = np.asarray(pos, dtype=dtype)
        token_mask = np.asarray(token_mask, dtype=bool)
        batch = content.shape[0]
        T = content.shape[1]
        D = self.d_model
        H = self.heads
        dh = self.head_dim
        scale = 1.0 / math.sqrt(dh)
        if token_types.ndim == 1:
            types = np.broadcast_to(token_types[None, :], (batch, T))
        else:
            types = token_types
        caches = [] if cache else None
        # Input projection.
        type_emb = p["type_embedding"][types]  # B,T,D
        feat = content @ p["feature_proj"] + p["feature_bias"]
        pos_proj = pos @ p["pos_proj"] + p["pos_bias"]
        x = type_emb + feat + pos_proj
        key_add = np.where(token_mask, 0.0, -1.0e9).astype(dtype)[:, None, None, :]
        for layer in range(self.layers):
            prefix = f"l{layer}."
            ln1, ln1_cache = layer_norm_forward(x, p[prefix + "ln1_g"], p[prefix + "ln1_b"])
            qkv = ln1 @ p[prefix + "wqkv"] + p[prefix + "bqkv"]
            qkv_reshaped = qkv.reshape(batch, T, 3, H, dh)
            q = qkv_reshaped[:, :, 0].transpose(0, 2, 1, 3)
            k = qkv_reshaped[:, :, 1].transpose(0, 2, 1, 3)
            v = qkv_reshaped[:, :, 2].transpose(0, 2, 1, 3)
            raw_scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale
            scores = raw_scores + key_add
            att = softmax(scores, axis=-1)
            ctx = np.matmul(att, v)
            ctx2 = ctx.transpose(0, 2, 1, 3).reshape(batch, T, D)
            out = ctx2 @ p[prefix + "wo"] + p[prefix + "bo"]
            x_mid = x + out
            ln2, ln2_cache = layer_norm_forward(x_mid, p[prefix + "ln2_g"], p[prefix + "ln2_b"])
            ff_pre = ln2 @ p[prefix + "w1"] + p[prefix + "b1"]
            ff_act = gelu(ff_pre)
            ff_out = ff_act @ p[prefix + "w2"] + p[prefix + "b2"]
            x = x_mid + ff_out
            if cache:
                caches.append({
                    "ln1": ln1, "ln1_cache": ln1_cache, "qkv": qkv,
                    "q": q, "k": k, "v": v, "att": att, "ctx2": ctx2,
                    "ln2": ln2, "ln2_cache": ln2_cache,
                    "ff_pre": ff_pre, "ff_act": ff_act,
                })
        h, final_ln_cache = layer_norm_forward(x, p["final_ln_g"], p["final_ln_b"])
        hm = h[:, MAID_START:MAID_START + MAX_MAIDS, :]  # B,3,D
        he = h[:, ENEMY_START:ENEMY_START + MAX_ENEMIES, :]  # B,8,D
        hc = h[:, CANDIDATE_START:CANDIDATE_START + MAX_CANDIDATES, :]  # B,48,D
        role_logits = hm @ p["role_w"] + p["role_b"]
        eq = hm @ p["enemy_query_w"] + p["enemy_query_b"]
        ek = he @ p["enemy_key_w"] + p["enemy_key_b"]
        enemy_scores = np.einsum("bmd,bjd->bmj", eq, ek) / math.sqrt(D)
        enemy_valid = token_mask[:, ENEMY_START:ENEMY_START + MAX_ENEMIES]
        enemy_scores_masked = np.where(
            enemy_valid[:, None, :], enemy_scores, -1.0e9)
        enemy_none = (hm @ p["enemy_none_w"] + p["enemy_none_b"][0])[:, :, None]
        enemy_logits = np.concatenate([enemy_scores_masked, enemy_none], axis=-1)
        cq = hm @ p["candidate_query_w"] + p["candidate_query_b"]
        ck = hc @ p["candidate_key_w"] + p["candidate_key_b"]
        candidate_scores = np.einsum("bmd,bkd->bmk", cq, ck) / math.sqrt(D)
        candidate_valid = token_mask[:, CANDIDATE_START:CANDIDATE_START + MAX_CANDIDATES]
        candidate_logits = np.where(
            candidate_valid[:, None, :], candidate_scores, -1.0e9)
        value = (h[:, COMMANDER_INDEX, :] @ p["value_w"] + p["value_b"][0]).reshape(batch)
        outputs = {
            "role_logits": role_logits,
            "enemy_logits": enemy_logits,
            "candidate_logits": candidate_logits,
            "value": value,
        }
        if not cache:
            return outputs
        head_cache = {
            "h": h, "hm": hm, "he": he, "hc": hc,
            "eq": eq, "ek": ek, "cq": cq, "ck": ck,
            "enemy_valid": enemy_valid, "candidate_valid": candidate_valid,
            "final_ln_cache": final_ln_cache,
        }
        return outputs, {"layer_caches": caches, "head_cache": head_cache,
                         "types": types, "content": content, "pos": pos,
                         "token_mask": token_mask}

    # ------------------------------------------------------------ loss/backward
    @staticmethod
    def _ce_loss_and_grad(logits: np.ndarray, labels: np.ndarray):
        """CE over last axis; labels<0 ignored. Returns (loss_sum, grad)."""
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_labels = labels.reshape(-1)
        valid = flat_labels >= 0
        grad = np.zeros_like(flat_logits)
        if not np.any(valid):
            return 0.0, grad.reshape(logits.shape)
        selected = flat_logits[valid]
        lab = flat_labels[valid]
        probs = softmax(selected, axis=-1)
        rows = np.arange(len(lab))
        loss = -np.log(np.maximum(probs[rows, lab], 1e-30)).sum()
        probs[rows, lab] -= 1.0
        grad_valid = probs
        tmp = np.zeros_like(flat_logits)
        tmp[valid] = grad_valid
        return float(loss), tmp.reshape(logits.shape)

    def loss_and_grad(self, content, pos, token_types, token_mask,
                      role_labels, enemy_labels, candidate_labels,
                      value_targets=None, value_mask=None,
                      role_weight=1.0, enemy_weight=1.0, candidate_weight=1.0,
                      value_weight=0.0):
        outputs, cache = self.forward(content, pos, token_types, token_mask, cache=True)
        p = self.params
        dtype = self.dtype
        grads = {name: np.zeros_like(value) for name, value in p.items()}
        batch = content.shape[0]
        T = content.shape[1]
        D = self.d_model
        loss_role, d_role_logits = self._ce_loss_and_grad(outputs["role_logits"], role_labels)
        loss_enemy, d_enemy_logits = self._ce_loss_and_grad(outputs["enemy_logits"], enemy_labels)
        loss_cand, d_cand_logits = self._ce_loss_and_grad(
            outputs["candidate_logits"], candidate_labels)
        # Zero gradients on padded pointer slots.
        hc = cache["head_cache"]
        enemy_valid = hc["enemy_valid"]  # B,8
        d_enemy_logits[:, :, :MAX_ENEMIES] *= enemy_valid[:, None, :]
        candidate_valid = hc["candidate_valid"]  # B,48
        d_cand_logits *= candidate_valid[:, None, :]
        # Scale CE gradients by weights and active counts implicitly via summed loss
        # (sum over active labels; optimizer uses average gradient over batch).
        d_role_logits *= role_weight
        d_enemy_logits *= enemy_weight
        d_cand_logits *= candidate_weight
        total_loss = role_weight * loss_role + enemy_weight * loss_enemy \
            + candidate_weight * loss_cand
        loss_value = 0.0
        d_value = np.zeros(batch, dtype=dtype)
        if value_weight > 0.0 and value_targets is not None:
            vm = np.ones(batch, dtype=bool) if value_mask is None else np.asarray(value_mask, bool)
            if np.any(vm):
                diff = outputs["value"] - value_targets
                loss_value = float((diff[vm] ** 2).sum())
                d_value[vm] = 2.0 * diff[vm]
                d_value *= value_weight
                total_loss += value_weight * loss_value

        # ---- head backward
        hm = hc["hm"]
        he = hc["he"]
        h = hc["h"]
        dh = np.zeros_like(h)
        role_logits_2d = d_role_logits.reshape(-1, self.role_count)
        hm_2d = hm.reshape(-1, D)
        grads["role_w"] += hm_2d.T @ role_logits_2d
        grads["role_b"] += role_logits_2d.sum(axis=0)
        d_role_logits_3d = d_role_logits.reshape(batch, MAX_MAIDS, self.role_count)
        dh[:, MAID_START:MAID_START + MAX_MAIDS, :] += d_role_logits_3d @ p["role_w"].T

        # enemy pointer
        d_enemy_scores = d_enemy_logits[:, :, :MAX_ENEMIES] / math.sqrt(D)
        d_enemy_none = d_enemy_logits[:, :, MAX_ENEMIES]
        eq = hc["eq"]
        ek = hc["ek"]
        deq = np.einsum("bmj,bjd->bmd", d_enemy_scores, ek)
        dek = np.einsum("bmj,bmd->bjd", d_enemy_scores, eq)
        dh[:, MAID_START:MAID_START + MAX_MAIDS, :] += deq @ p["enemy_query_w"].T
        dh[:, ENEMY_START:ENEMY_START + MAX_ENEMIES, :] += dek @ p["enemy_key_w"].T
        grads["enemy_query_w"] += hm_2d.T @ deq.reshape(-1, D)
        grads["enemy_query_b"] += deq.reshape(-1, D).sum(axis=0)
        he_2d = he.reshape(-1, D)
        grads["enemy_key_w"] += he_2d.T @ dek.reshape(-1, D)
        grads["enemy_key_b"] += dek.reshape(-1, D).sum(axis=0)
        grads["enemy_none_w"] += hm_2d.T @ d_enemy_none.reshape(-1)
        grads["enemy_none_b"] += np.array([d_enemy_none.sum()], dtype=dtype)
        dh[:, MAID_START:MAID_START + MAX_MAIDS, :] += (
            d_enemy_none[:, :, None] * p["enemy_none_w"][None, None, :])

        # candidate pointer
        d_cand_scores = d_cand_logits / math.sqrt(D)
        cq = hc["cq"]
        ck = hc["ck"]
        dcq = np.einsum("bmk,bkd->bmd", d_cand_scores, ck)
        dck = np.einsum("bmk,bmd->bkd", d_cand_scores, cq)
        dh[:, MAID_START:MAID_START + MAX_MAIDS, :] += dcq @ p["candidate_query_w"].T
        dh[:, CANDIDATE_START:CANDIDATE_START + MAX_CANDIDATES, :] += (
            dck @ p["candidate_key_w"].T)
        grads["candidate_query_w"] += hm_2d.T @ dcq.reshape(-1, D)
        grads["candidate_query_b"] += dcq.reshape(-1, D).sum(axis=0)
        hc_2d = hc["hc"].reshape(-1, D)
        grads["candidate_key_w"] += hc_2d.T @ dck.reshape(-1, D)
        grads["candidate_key_b"] += dck.reshape(-1, D).sum(axis=0)

        # value head
        grads["value_w"] += h[:, COMMANDER_INDEX, :].T @ d_value
        grads["value_b"] += np.array([d_value.sum()], dtype=dtype)
        dh[:, COMMANDER_INDEX, :] += d_value[:, None] * p["value_w"][None, :]

        # final LN backward
        dx, dg, db = layer_norm_backward(dh, hc["final_ln_cache"], p["final_ln_g"])
        grads["final_ln_g"] += dg
        grads["final_ln_b"] += db

        # ---- transformer layers backward
        token_mask = cache["token_mask"]
        key_add_needed = True
        for layer in range(self.layers - 1, -1, -1):
            prefix = f"l{layer}."
            lc = cache["layer_caches"][layer]
            # x = x_mid + ff_out
            d_ff_out = dx
            d_ff_act = d_ff_out @ p[prefix + "w2"].T
            grads[prefix + "w2"] += lc["ff_act"].reshape(-1, self.ffn).T @ \
                d_ff_out.reshape(-1, D)
            grads[prefix + "b2"] += d_ff_out.reshape(-1, D).sum(axis=0)
            d_ff_pre = gelu_backward(lc["ff_pre"], d_ff_act)
            grads[prefix + "w1"] += lc["ln2"].reshape(-1, D).T @ \
                d_ff_pre.reshape(-1, self.ffn)
            grads[prefix + "b1"] += d_ff_pre.reshape(-1, self.ffn).sum(axis=0)
            d_ln2 = d_ff_pre @ p[prefix + "w1"].T
            d_x_mid_from_ln2, dg2, db2 = layer_norm_backward(
                d_ln2, lc["ln2_cache"], p[prefix + "ln2_g"])
            grads[prefix + "ln2_g"] += dg2
            grads[prefix + "ln2_b"] += db2
            d_x_mid = dx + d_x_mid_from_ln2

            # x_mid = x + out
            d_out = d_x_mid
            d_ctx2 = d_out @ p[prefix + "wo"].T
            grads[prefix + "wo"] += lc["ctx2"].reshape(-1, D).T @ d_out.reshape(-1, D)
            grads[prefix + "bo"] += d_out.reshape(-1, D).sum(axis=0)
            # ctx2 back to attention shapes
            d_ctx = d_ctx2.reshape(batch, T, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            att = lc["att"]
            q = lc["q"]
            k = lc["k"]
            v = lc["v"]
            dv = np.matmul(att.transpose(0, 1, 3, 2), d_ctx)
            d_att = np.matmul(d_ctx, v.transpose(0, 1, 3, 2))
            d_scores = att * (d_att - (d_att * att).sum(axis=-1, keepdims=True))
            d_raw = d_scores * (1.0 / math.sqrt(self.head_dim))
            dq = np.matmul(d_raw, k)
            dk = np.matmul(d_raw.transpose(0, 1, 3, 2), q)
            # merge heads to qkv grad
            d_qkv = np.zeros_like(lc["qkv"])
            d_qkv_reshaped = d_qkv.reshape(batch, T, 3, self.heads, self.head_dim)
            d_qkv_reshaped[:, :, 0] = dq.transpose(0, 2, 1, 3)
            d_qkv_reshaped[:, :, 1] = dk.transpose(0, 2, 1, 3)
            d_qkv_reshaped[:, :, 2] = dv.transpose(0, 2, 1, 3)
            grads[prefix + "wqkv"] += lc["ln1"].reshape(-1, D).T @ d_qkv.reshape(-1, 3 * D)
            grads[prefix + "bqkv"] += d_qkv.reshape(-1, 3 * D).sum(axis=0)
            d_ln1 = d_qkv.reshape(-1, 3 * D) @ p[prefix + "wqkv"].T
            d_ln1 = d_ln1.reshape(batch, T, D)
            d_x_from_ln1, dg1, db1 = layer_norm_backward(
                d_ln1, lc["ln1_cache"], p[prefix + "ln1_g"])
            grads[prefix + "ln1_g"] += dg1
            grads[prefix + "ln1_b"] += db1
            dx = d_x_mid + d_x_from_ln1

        # input projection backward
        grads["pos_proj"] += cache["pos"].reshape(-1, POS_DIM).T @ dx.reshape(-1, D)
        grads["pos_bias"] += dx.reshape(-1, D).sum(axis=0)
        grads["feature_proj"] += cache["content"].reshape(-1, CONTENT_DIM).T @ \
            dx.reshape(-1, D)
        grads["feature_bias"] += dx.reshape(-1, D).sum(axis=0)
        types = cache["types"]
        for type_index in range(NUM_TYPES):
            mask_t = (types == type_index)
            if np.any(mask_t):
                grads["type_embedding"][type_index] += dx[mask_t].sum(axis=0)
        total_loss_avg = total_loss / max(1, batch)
        for name in grads:
            grads[name] /= max(1, batch)
        metrics = {
            "role_loss": loss_role / max(1, batch),
            "enemy_loss": loss_enemy / max(1, batch),
            "candidate_loss": loss_cand / max(1, batch),
            "value_loss": loss_value / max(1, batch),
            "loss": total_loss_avg,
        }
        return total_loss_avg, grads, metrics, outputs

    # ------------------------------------------------------------ serialization
    def to_weights_dict(self, roles=None):
        names = ["type_embedding", "feature_proj", "feature_bias", "pos_proj", "pos_bias"]
        for layer in range(self.layers):
            prefix = f"l{layer}."
            names.extend([prefix + n for n in (
                "ln1_g", "ln1_b", "wqkv", "bqkv", "wo", "bo",
                "ln2_g", "ln2_b", "w1", "b1", "w2", "b2")])
        names.extend([
            "final_ln_g", "final_ln_b", "role_w", "role_b",
            "enemy_query_w", "enemy_query_b", "enemy_key_w", "enemy_key_b",
            "enemy_none_w", "enemy_none_b",
            "candidate_query_w", "candidate_query_b",
            "candidate_key_w", "candidate_key_b", "value_w", "value_b",
        ])
        weights = {}
        for name in names:
            weights[name] = np.asarray(self.params[name], dtype=np.float32).tolist()
        return {
            "schema": MODEL_SCHEMA,
            "architecture": {
                "token_count": TOKEN_COUNT,
                "content_dim": CONTENT_DIM,
                "pos_dim": POS_DIM,
                "num_types": NUM_TYPES,
                "d_model": self.d_model,
                "layers": self.layers,
                "heads": self.heads,
                "ffn": self.ffn,
                "role_count": self.role_count,
                "max_maids": MAX_MAIDS,
                "max_enemies": MAX_ENEMIES,
                "num_spatial": NUM_SPATIAL,
                "max_candidates": MAX_CANDIDATES,
            },
            "roles": list(ROLES if roles is None else roles),
            "type_names": ["commander", "maid", "enemy", "spatial", "candidate"],
            "weights": weights,
        }

    @classmethod
    def from_weights_dict(cls, data: dict, dtype=np.float64):
        arch = data["architecture"]
        model = cls(d_model=int(arch.get("d_model", DEFAULT_D_MODEL)),
                    layers=int(arch.get("layers", DEFAULT_LAYERS)),
                    heads=int(arch.get("heads", DEFAULT_HEADS)),
                    ffn=int(arch.get("ffn", DEFAULT_FFN)),
                    role_count=int(arch.get("role_count", ROLE_COUNT)),
                    seed=0, dtype=dtype)
        weights = data["weights"]
        for name in model.params:
            if name not in weights:
                raise ValueError(f"missing weight {name}")
            value = np.asarray(weights[name], dtype=dtype)
            if value.shape != model.params[name].shape:
                raise ValueError(
                    f"weight {name} shape mismatch: {value.shape} != {model.params[name].shape}")
            model.params[name] = value
        return model

    @classmethod
    def load_weights(cls, path, dtype=np.float64):
        import json
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_weights_dict(data, dtype=dtype)


def build_token_type_array() -> np.ndarray:
    types = np.zeros(TOKEN_COUNT, dtype=np.int64)
    types[COMMANDER_INDEX] = TYPE_COMMANDER
    types[MAID_START:MAID_START + MAX_MAIDS] = TYPE_MAID
    types[ENEMY_START:ENEMY_START + MAX_ENEMIES] = TYPE_ENEMY
    types[SPATIAL_START:SPATIAL_START + NUM_SPATIAL] = TYPE_SPATIAL
    types[CANDIDATE_START:CANDIDATE_START + MAX_CANDIDATES] = TYPE_CANDIDATE
    return types


TOKEN_TYPES = build_token_type_array()
