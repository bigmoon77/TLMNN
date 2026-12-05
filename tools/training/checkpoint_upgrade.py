"""Backward-compatible checkpoint expansion for recent-sequence working memory."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
from torch import nn

from unified_combat_policy import (
    RECENT_SEQUENCE_HISTORY_FEATURE_SIZE,
    RECENT_SEQUENCE_HISTORY_SIZE,
    UnifiedCombatPolicy,
)


RECENT_HISTORY_MISSING_KEYS = {
    "recent_history_projection.weight",
    "recent_history_projection.bias",
    "recent_history_position_embedding.weight",
    "recent_history_attention.in_proj_weight",
    "recent_history_attention.in_proj_bias",
    "recent_history_attention.out_proj.weight",
    "recent_history_attention.out_proj.bias",
    "recent_history_gate",
}


def upgrade_checkpoint_for_recent_history(
    checkpoint: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Add the recent-history path while preserving the legacy policy exactly.

    The scalar gate starts at zero, so an upgraded checkpoint produces the
    same actions as its source checkpoint until REINFORCE learns to use history.
    """
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a dictionary")
    if "model_config" not in checkpoint or "model_state_dict" not in checkpoint:
        raise ValueError("checkpoint is missing model configuration or weights")

    upgraded = deepcopy(checkpoint)
    model_config = dict(upgraded["model_config"])
    feature_size = int(model_config.get("recent_history_feature_size", 0))
    if feature_size not in (0, RECENT_SEQUENCE_HISTORY_FEATURE_SIZE):
        raise ValueError(f"unsupported recent-history feature size: {feature_size}")

    model_config["recent_history_feature_size"] = RECENT_SEQUENCE_HISTORY_FEATURE_SIZE
    model = UnifiedCombatPolicy(**model_config)
    state_dict = dict(upgraded["model_state_dict"])
    position_key = "recent_history_position_embedding.weight"
    history_resized = False
    old_history_size = 0
    if position_key in state_dict:
        old_positions = state_dict[position_key]
        expected_positions = model.state_dict()[position_key]
        if old_positions.ndim != 2 or old_positions.shape[1] != expected_positions.shape[1]:
            raise ValueError("checkpoint recent-history position embedding has an incompatible shape")
        old_history_size = old_positions.shape[0]
        if old_history_size > expected_positions.shape[0]:
            raise ValueError("checkpoint recent-history position embedding is newer than this runtime")
        if old_history_size < expected_positions.shape[0]:
            expanded_positions = expected_positions.clone()
            # Runtime history is right-aligned, so preserve old positions at the newest end.
            expanded_positions[-old_history_size:] = old_positions
            state_dict[position_key] = expanded_positions
            history_resized = True
    incompatible = model.load_state_dict(
        state_dict,
        strict=False,
    )

    missing_keys = set(incompatible.missing_keys)
    if not missing_keys.issubset(RECENT_HISTORY_MISSING_KEYS) or incompatible.unexpected_keys:
        raise ValueError(
            "checkpoint cannot be upgraded safely: "
            f"missing={incompatible.missing_keys} "
            f"unexpected={incompatible.unexpected_keys}"
        )

    if not missing_keys:
        upgraded["model_config"] = model_config
        if history_resized:
            upgraded["model_state_dict"] = model.state_dict()
            upgraded["recent_sequence_working_memory"] = {
                "enabled": True,
                "history_size": RECENT_SEQUENCE_HISTORY_SIZE,
                "feature_size": RECENT_SEQUENCE_HISTORY_FEATURE_SIZE,
                "expanded_from_history_size": old_history_size,
                "preserved_recent_position_embeddings": True,
                "requires_reinforce_finetuning": True,
            }
        return upgraded, history_resized

    if "recent_history_projection.weight" in missing_keys:
        nn.init.xavier_uniform_(model.recent_history_projection.weight)
    if "recent_history_projection.bias" in missing_keys:
        nn.init.zeros_(model.recent_history_projection.bias)
    if "recent_history_position_embedding.weight" in missing_keys:
        nn.init.normal_(model.recent_history_position_embedding.weight, mean=0.0, std=0.02)
    if "recent_history_gate" in missing_keys:
        with torch.no_grad():
            model.recent_history_gate.zero_()

    upgraded["model_config"] = model_config
    upgraded["model_state_dict"] = model.state_dict()
    upgraded["recent_sequence_working_memory"] = {
        "enabled": True,
        "history_size": RECENT_SEQUENCE_HISTORY_SIZE,
        "feature_size": RECENT_SEQUENCE_HISTORY_FEATURE_SIZE,
        "initialized_from_legacy": True,
        "gate_initial_value": 0.0,
        "requires_reinforce_finetuning": True,
    }
    return upgraded, True
