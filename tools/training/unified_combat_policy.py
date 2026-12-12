#!/usr/bin/env python3
"""Train and run one autoregressive neural policy for complete combat sequences."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from checkpoint_metadata import build_checkpoint_metadata
from command_schema import (
    ALLOW_MELEE_VALUES,
    APPROACH_VALUES,
    COMMAND_SCHEMA_VERSION,
    ENGAGEMENT_VALUES,
    MAX_TARGET_SLOT,
    OBJECTIVE_VALUES,
    ROLE_VALUES,
    TARGET_KIND_VALUES,
)
from training_telemetry import format_device_memory_metrics, reset_peak_device_memory

MOVE_TO_CELL = 0
ATTACK_TARGET = 1
WAIT = 2
END_SEQUENCE = 3
RAISE_SHIELD = 4
LOWER_SHIELD = 5
ACTION_TYPE_COUNT = 6
BEGIN_SEQUENCE = ACTION_TYPE_COUNT
SHIELD_HOLDING_FEATURE_INDEX = 13
SHIELD_RAISED_FEATURE_INDEX = 14
MAX_STEPS = 32
DEFAULT_GENERATED_ACTION_STEPS = 2
GRID_RADIUS = 8
GRID_WIDTH = GRID_RADIUS * 2 + 1
MAX_ENTITY_TARGETS = 32
RECENT_SEQUENCE_HISTORY_SIZE = 30
RECENT_SEQUENCE_HISTORY_FEATURE_SIZE = 16
LEGACY_TERRAIN_FEATURE_COUNT = 9
CURRENT_TERRAIN_FEATURE_COUNT = 10
SUPPORTED_ENTITY_FEATURE_COUNTS = (12, 16)
COMMAND_CATEGORICAL_SIZES = (
    len(ROLE_VALUES), len(OBJECTIVE_VALUES), len(TARGET_KIND_VALUES),
    MAX_TARGET_SLOT + 2, len(APPROACH_VALUES), len(ENGAGEMENT_VALUES),
    len(ALLOW_MELEE_VALUES),
)
COMMAND_NUMERIC_FEATURE_SIZE = 5
COMMAND_TOKEN_COUNT = 5


def count_non_neutral_commands(command_ids: np.ndarray, command_values: np.ndarray) -> tuple[int, int]:
    """Count rows that differ from the canonical neutral command encoding."""
    ids = np.asarray(command_ids, dtype=np.int64)
    values = np.asarray(command_values, dtype=np.float32)
    if ids.ndim != 2 or ids.shape[1] != len(COMMAND_CATEGORICAL_SIZES):
        raise ValueError("command_ids must have shape [N, 7]")
    if values.shape != (ids.shape[0], COMMAND_NUMERIC_FEATURE_SIZE):
        raise ValueError("command_values must have shape [N, 5]")
    neutral_ids = np.zeros((len(COMMAND_CATEGORICAL_SIZES),), dtype=np.int64)
    neutral_values = np.asarray(
        [0.0, 0.0, 0.0, 0.0, 1.0 / 72000.0], dtype=np.float32
    )
    non_neutral = np.any(ids != neutral_ids, axis=1)
    non_neutral |= np.any(values != neutral_values[None, :], axis=1)
    count = int(non_neutral.sum())
    return count, int(ids.shape[0] - count)


def command_family_indices(
    command_ids: np.ndarray,
    indices: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Group rows by the six initial teacher command families."""
    ids = np.asarray(command_ids, dtype=np.int64)
    if ids.ndim != 2 or ids.shape[1] != len(COMMAND_CATEGORICAL_SIZES):
        raise ValueError("command_ids must have shape [N, 7]")
    selected = (
        np.arange(ids.shape[0], dtype=np.int64)
        if indices is None
        else np.asarray(indices, dtype=np.int64)
    )
    objective = ids[selected, 1]
    approach = ids[selected, 4]
    return {
        "move_to_point": selected[(objective == 2) & (approach == 1)],
        "attack_target": selected[(objective == 1) & (approach == 1)],
        "retreat": selected[(objective == 1) & (approach == 4)],
        "left_flank": selected[(objective == 2) & (approach == 2)],
        "right_flank": selected[(objective == 2) & (approach == 3)],
        "hold_ranged_preferred": selected[(objective == 1) & (approach == 5)],
    }


class SequenceDataset(Dataset):
    def __init__(self, dataset_path: Path) -> None:
        with np.load(dataset_path, allow_pickle=False) as data:
            self.states = data["states"].astype(np.float32)
            self.entity_type_indices = data["entity_type_indices"].astype(np.int64)
            self.terrain_block_indices = data["terrain_block_indices"].astype(np.int64)
            self.terrain_block_vocabulary = (
                data["terrain_block_vocabulary"].astype(str).tolist()
            )
            self.equipment_item_indices = data["equipment_item_indices"].astype(
                np.int64
            )
            self.equipment_counts = data["equipment_counts"].astype(np.float32)
            self.action_types = data["action_types"].astype(np.int64)
            self.move_grid_x = data["move_grid_x"].astype(np.int64)
            self.move_grid_z = data["move_grid_z"].astype(np.int64)
            self.target_indices = data["target_indices"].astype(np.int64)
            self.wait_ticks = data["wait_ticks"].astype(np.int64)
            self.action_mask = data["action_mask"].astype(np.bool_)
            self.rewards = data["rewards"].astype(np.float32)
            self.terminals = data["terminals"].astype(np.bool_)
            self.game_times = data["game_times"].astype(np.int64)
            if "command_ids" in data.files and "command_values" in data.files:
                self.command_ids = data["command_ids"].astype(np.int64)
                self.command_values = data["command_values"].astype(np.float32)
                (
                    self.non_neutral_command_count,
                    self.neutral_command_count,
                ) = count_non_neutral_commands(self.command_ids, self.command_values)
                self.has_command_data = self.non_neutral_command_count > 0
            elif "command_ids" in data.files or "command_values" in data.files:
                raise ValueError("dataset must contain both command_ids and command_values")
            else:
                self.command_ids = np.zeros(
                    (self.states.shape[0], len(COMMAND_CATEGORICAL_SIZES)), dtype=np.int64
                )
                self.command_values = np.zeros(
                    (self.states.shape[0], COMMAND_NUMERIC_FEATURE_SIZE), dtype=np.float32
                )
                self.command_values[:, 4] = 1.0 / 72000.0
                (
                    self.non_neutral_command_count,
                    self.neutral_command_count,
                ) = count_non_neutral_commands(self.command_ids, self.command_values)
                self.has_command_data = False
            if "recent_history" in data.files:
                stored_history = data["recent_history"].astype(np.float32)
                if (
                    stored_history.ndim == 3
                    and stored_history.shape[0] == self.states.shape[0]
                    and stored_history.shape[2] == RECENT_SEQUENCE_HISTORY_FEATURE_SIZE
                    and stored_history.shape[1] <= RECENT_SEQUENCE_HISTORY_SIZE
                ):
                    self.recent_history = np.zeros(
                        (
                            self.states.shape[0],
                            RECENT_SEQUENCE_HISTORY_SIZE,
                            RECENT_SEQUENCE_HISTORY_FEATURE_SIZE,
                        ),
                        dtype=np.float32,
                    )
                    self.recent_history[:, -stored_history.shape[1] :] = stored_history
                else:
                    self.recent_history = stored_history
            else:
                self.recent_history = np.zeros(
                    (
                        self.states.shape[0],
                        RECENT_SEQUENCE_HISTORY_SIZE,
                        RECENT_SEQUENCE_HISTORY_FEATURE_SIZE,
                    ),
                    dtype=np.float32,
                )
            self.entity_type_vocabulary = (
                data["entity_type_vocabulary"].astype(str).tolist()
            )
            self.equipment_vocabulary = (
                data["equipment_vocabulary"].astype(str).tolist()
            )
            self.schema_version = int(data["schema_version"])
            self.categorical_schema_version = int(data["categorical_schema_version"])
            self.schema_fingerprint = str(data["schema_fingerprint"])
            self.feature_names = (
                data["feature_names"].astype(str).tolist()
                if "feature_names" in data.files
                else []
            )

        self._validate()

    def _validate(self) -> None:
        sample_count = self.states.shape[0]
        if self.states.ndim != 2 or sample_count == 0:
            raise ValueError("states must be a non-empty [N, input_size] array")
        if self.categorical_schema_version != 2:
            raise ValueError("unsupported categorical observation schema version")
        expected_shapes = {
            "entity_type_indices": (sample_count, MAX_ENTITY_TARGETS),
            "terrain_block_indices": (sample_count, GRID_WIDTH * GRID_WIDTH, 3),
            "action_types": (sample_count, MAX_STEPS),
            "move_grid_x": (sample_count, MAX_STEPS),
            "move_grid_z": (sample_count, MAX_STEPS),
            "target_indices": (sample_count, MAX_STEPS),
            "wait_ticks": (sample_count, MAX_STEPS),
            "action_mask": (sample_count, MAX_STEPS),
            "rewards": (sample_count,),
            "terminals": (sample_count,),
            "game_times": (sample_count,),
            "recent_history": (
                sample_count,
                RECENT_SEQUENCE_HISTORY_SIZE,
                RECENT_SEQUENCE_HISTORY_FEATURE_SIZE,
            ),
            "command_ids": (sample_count, len(COMMAND_CATEGORICAL_SIZES)),
            "command_values": (sample_count, COMMAND_NUMERIC_FEATURE_SIZE),
        }
        for name, expected in expected_shapes.items():
            actual = getattr(self, name).shape
            if actual != expected:
                raise ValueError(f"{name} has shape {actual}; expected {expected}")
        if (
            self.equipment_item_indices.ndim != 2
            or self.equipment_item_indices.shape[0] != sample_count
        ):
            raise ValueError(
                "equipment_item_indices must have shape [N, inventory_slots]"
            )
        if self.equipment_counts.shape != self.equipment_item_indices.shape:
            raise ValueError("equipment_counts must match equipment_item_indices shape")
        if np.any(self.entity_type_indices < 0) or np.any(
            self.entity_type_indices >= len(self.entity_type_vocabulary)
        ):
            raise ValueError("entity type index is outside its vocabulary")
        if np.any(self.terrain_block_indices < 0) or np.any(
            self.terrain_block_indices >= len(self.terrain_block_vocabulary)
        ):
            raise ValueError("terrain block index is outside its vocabulary")
        if np.any(self.equipment_item_indices < 0) or np.any(
            self.equipment_item_indices >= len(self.equipment_vocabulary)
        ):
            raise ValueError("equipment item index is outside its vocabulary")
        if np.any(self.equipment_counts < 0):
            raise ValueError("equipment counts must be non-negative")
        if np.any(self.command_ids < 0) or any(
            np.any(self.command_ids[:, index] >= size)
            for index, size in enumerate(COMMAND_CATEGORICAL_SIZES)
        ):
            raise ValueError("command ID is outside its vocabulary")
        if not np.isfinite(self.command_values).all():
            raise ValueError("command values must be finite")
        if (
            np.any(np.abs(self.command_values[:, :2]) > 1.0)
            or np.any(self.command_values[:, 2:] < 0.0)
            or np.any(self.command_values[:, 2:] > 1.0)
        ):
            raise ValueError("command values are outside normalized ranges")
        if (
            not np.isfinite(self.states).all()
            or not np.isfinite(self.rewards).all()
            or not np.isfinite(self.recent_history).all()
        ):
            raise ValueError("dataset contains non-finite numeric values")
        if self.action_mask.dtype != np.bool_:
            raise ValueError("action_mask must be boolean")
        for row in range(sample_count):
            mask = self.action_mask[row]
            valid = self.action_types[row, mask]
            if valid.size == 0 or valid[-1] != END_SEQUENCE:
                raise ValueError(f"sample {row} does not end with END_SEQUENCE")
            if np.any(mask[1:] & ~mask[:-1]):
                raise ValueError(
                    f"sample {row} action mask must be a contiguous prefix"
                )
            if np.any(valid < MOVE_TO_CELL) or np.any(valid > LOWER_SHIELD):
                raise ValueError(f"sample {row} contains an unknown action token")
            if np.any(valid[:-1] == END_SEQUENCE):
                raise ValueError(f"sample {row} contains an early END_SEQUENCE token")

    def __len__(self) -> int:
        return self.states.shape[0]

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {
            "states": torch.from_numpy(self.states[index]),
            "entity_type_indices": torch.from_numpy(self.entity_type_indices[index]),
            "terrain_block_indices": torch.from_numpy(
                self.terrain_block_indices[index]
            ),
            "equipment_item_indices": torch.from_numpy(
                self.equipment_item_indices[index]
            ),
            "equipment_counts": torch.from_numpy(self.equipment_counts[index]),
            "action_types": torch.from_numpy(self.action_types[index]),
            "move_grid_x": torch.from_numpy(self.move_grid_x[index]),
            "move_grid_z": torch.from_numpy(self.move_grid_z[index]),
            "target_indices": torch.from_numpy(self.target_indices[index]),
            "wait_ticks": torch.from_numpy(self.wait_ticks[index]),
            "action_mask": torch.from_numpy(self.action_mask[index]),
            "recent_history": torch.from_numpy(self.recent_history[index]),
            "command_ids": torch.from_numpy(self.command_ids[index]),
            "command_values": torch.from_numpy(self.command_values[index]),
        }


class UnifiedCombatPolicy(nn.Module):
    """One shared encoder/decoder that jointly generates movement and attacks."""

    def __init__(
        self,
        input_size: int,
        maid_feature_count: int,
        entity_vocabulary_size: int,
        terrain_block_vocabulary_size: int,
        equipment_vocabulary_size: int,
        inventory_slot_count: int,
        model_width: int = 192,
        attention_heads: int = 4,
        encoder_layers: int = 3,
        decoder_layers: int = 3,
        memory_size: int = 0,
        recent_history_feature_size: int = 0,
        entity_feature_count: int | None = None,
        terrain_feature_count: int | None = None,
        command_conditioning_enabled: bool = False,
    ) -> None:
        super().__init__()
        if model_width % attention_heads != 0:
            raise ValueError("model_width must be divisible by attention_heads")
        if memory_size < 0:
            raise ValueError("memory_size must be non-negative")
        if recent_history_feature_size not in (0, RECENT_SEQUENCE_HISTORY_FEATURE_SIZE):
            raise ValueError(
                "recent_history_feature_size must be zero or the supported 16 features"
            )
        if entity_feature_count is None:
            layouts = [
                (entity_count, terrain_count)
                for entity_count in SUPPORTED_ENTITY_FEATURE_COUNTS
                for terrain_count in (
                    LEGACY_TERRAIN_FEATURE_COUNT,
                    CURRENT_TERRAIN_FEATURE_COUNT,
                )
                if input_size
                == maid_feature_count
                + MAX_ENTITY_TARGETS * entity_count
                + GRID_WIDTH * GRID_WIDTH * terrain_count
            ]
            if len(layouts) != 1:
                raise ValueError("input_size does not identify one supported observation layout")
            inferred_entity_feature_count, inferred_terrain_feature_count = layouts[0]
        else:
            inferred_entity_feature_count = entity_feature_count
            terrain_value_count = (
                input_size
                - maid_feature_count
                - MAX_ENTITY_TARGETS * inferred_entity_feature_count
            )
            if terrain_value_count <= 0 or terrain_value_count % (GRID_WIDTH * GRID_WIDTH) != 0:
                raise ValueError("input_size does not contain a valid fixed terrain feature block")
            inferred_terrain_feature_count = terrain_value_count // (GRID_WIDTH * GRID_WIDTH)

        if inferred_entity_feature_count not in SUPPORTED_ENTITY_FEATURE_COUNTS:
            raise ValueError(
                f"unsupported entity feature count {inferred_entity_feature_count}; "
                f"expected one of {SUPPORTED_ENTITY_FEATURE_COUNTS}"
            )
        if inferred_terrain_feature_count not in (
            LEGACY_TERRAIN_FEATURE_COUNT,
            CURRENT_TERRAIN_FEATURE_COUNT,
        ):
            raise ValueError(
                f"unsupported terrain feature count {inferred_terrain_feature_count}; "
                f"expected {LEGACY_TERRAIN_FEATURE_COUNT} or {CURRENT_TERRAIN_FEATURE_COUNT}"
            )
        if terrain_feature_count is not None and terrain_feature_count != inferred_terrain_feature_count:
            raise ValueError("terrain_feature_count does not match input_size")

        expected_input_size = (
            maid_feature_count
            + MAX_ENTITY_TARGETS * inferred_entity_feature_count
            + GRID_WIDTH * GRID_WIDTH * inferred_terrain_feature_count
        )
        if input_size != expected_input_size:
            raise ValueError(
                f"input_size {input_size} does not match observation layout {expected_input_size}"
            )

        self.input_size = input_size
        self.maid_feature_count = maid_feature_count
        self.entity_feature_count = inferred_entity_feature_count
        self.terrain_feature_count = inferred_terrain_feature_count
        self.inventory_slot_count = inventory_slot_count
        self.model_width = model_width
        self.memory_size = memory_size
        self.recent_history_feature_size = recent_history_feature_size
        self.command_conditioning_enabled = command_conditioning_enabled
        self.command_embeddings = (
            nn.ModuleList(
                nn.Embedding(size, model_width, padding_idx=0)
                for size in COMMAND_CATEGORICAL_SIZES
            )
            if command_conditioning_enabled else None
        )
        self.command_goal_projection = (
            nn.Linear(2, model_width) if command_conditioning_enabled else None
        )
        self.command_rules_projection = (
            nn.Linear(3, model_width) if command_conditioning_enabled else None
        )
        self.command_position_embedding = (
            nn.Embedding(COMMAND_TOKEN_COUNT, model_width)
            if command_conditioning_enabled else None
        )
        self.command_decoder_projection = (
            nn.Linear(model_width, model_width)
            if command_conditioning_enabled else None
        )

        self.maid_projection = nn.Linear(maid_feature_count, model_width)
        self.entity_projection = nn.Linear(self.entity_feature_count, model_width)
        self.entity_type_embedding = nn.Embedding(
            entity_vocabulary_size, model_width, padding_idx=0
        )
        self.entity_position_embedding = nn.Embedding(MAX_ENTITY_TARGETS, model_width)
        self.terrain_projection = nn.Linear(self.terrain_feature_count, model_width)
        self.terrain_ground_embedding = nn.Embedding(
            terrain_block_vocabulary_size, model_width, padding_idx=0
        )
        self.terrain_feet_embedding = nn.Embedding(
            terrain_block_vocabulary_size, model_width, padding_idx=0
        )
        self.terrain_head_embedding = nn.Embedding(
            terrain_block_vocabulary_size, model_width, padding_idx=0
        )
        self.terrain_position_embedding = nn.Embedding(
            GRID_WIDTH * GRID_WIDTH, model_width
        )
        self.equipment_embedding = nn.Embedding(
            equipment_vocabulary_size, model_width, padding_idx=0
        )
        self.equipment_count_projection = nn.Linear(1, model_width)
        self.equipment_position_embedding = nn.Embedding(
            max(1, inventory_slot_count), model_width
        )
        self.episodic_memory_projection = (
            nn.Linear(memory_size, model_width) if memory_size > 0 else None
        )
        self.recent_history_projection = (
            nn.Linear(recent_history_feature_size, model_width)
            if recent_history_feature_size > 0
            else None
        )
        self.recent_history_position_embedding = (
            nn.Embedding(RECENT_SEQUENCE_HISTORY_SIZE, model_width)
            if recent_history_feature_size > 0
            else None
        )
        self.recent_history_attention = (
            nn.MultiheadAttention(model_width, attention_heads, batch_first=True)
            if recent_history_feature_size > 0
            else None
        )
        # A zero gate preserves legacy policy outputs until history is trained.
        self.recent_history_gate = (
            nn.Parameter(torch.zeros(())) if recent_history_feature_size > 0 else None
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_width,
            nhead=attention_heads,
            dim_feedforward=model_width * 4,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.environment_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=encoder_layers,
        )

        self.action_embedding = nn.Embedding(ACTION_TYPE_COUNT + 1, model_width)
        self.move_cell_embedding = nn.Embedding(
            GRID_WIDTH * GRID_WIDTH + 1, model_width, padding_idx=0
        )
        self.target_embedding = nn.Embedding(
            MAX_ENTITY_TARGETS + 1, model_width, padding_idx=0
        )
        self.wait_embedding = nn.Embedding(201, model_width, padding_idx=0)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=model_width,
            nhead=attention_heads,
            dim_feedforward=model_width * 4,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.sequence_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=decoder_layers,
        )

        # These heads share the same decoder representation and are not separate policies.
        self.action_type_head = nn.Linear(model_width, ACTION_TYPE_COUNT)
        self.move_cell_head = nn.Linear(model_width, GRID_WIDTH * GRID_WIDTH)
        self.target_head = nn.Linear(model_width, MAX_ENTITY_TARGETS)
        self.wait_head = nn.Linear(model_width, 200)

    def encode_environment(
        self,
        states: Tensor,
        entity_type_indices: Tensor,
        terrain_block_indices: Tensor,
        equipment_item_indices: Tensor,
        equipment_counts: Tensor,
        episodic_memory: Tensor | None = None,
        recent_history: Tensor | None = None,
        command_ids: Tensor | None = None,
        command_values: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]:
        batch_size = states.shape[0]
        maid_end = self.maid_feature_count
        entity_end = maid_end + MAX_ENTITY_TARGETS * self.entity_feature_count
        terrain_end = entity_end + GRID_WIDTH * GRID_WIDTH * self.terrain_feature_count

        maid_features = states[:, :maid_end]
        entity_features = states[:, maid_end:entity_end].reshape(
            batch_size, MAX_ENTITY_TARGETS, self.entity_feature_count
        )
        terrain_features = states[:, entity_end:terrain_end].reshape(
            batch_size, GRID_WIDTH * GRID_WIDTH, self.terrain_feature_count
        )

        maid_token = self.maid_projection(maid_features).unsqueeze(1)

        entity_positions = torch.arange(
            MAX_ENTITY_TARGETS, device=states.device
        ).unsqueeze(0)
        entity_tokens = (
            self.entity_projection(entity_features)
            + self.entity_type_embedding(entity_type_indices)
            + self.entity_position_embedding(entity_positions)
        )
        entity_padding = entity_features[:, :, 0] <= 0.0

        terrain_positions = torch.arange(
            GRID_WIDTH * GRID_WIDTH, device=states.device
        ).unsqueeze(0)
        terrain_tokens = (
            self.terrain_projection(terrain_features)
            + self.terrain_ground_embedding(terrain_block_indices[:, :, 0])
            + self.terrain_feet_embedding(terrain_block_indices[:, :, 1])
            + self.terrain_head_embedding(terrain_block_indices[:, :, 2])
            + self.terrain_position_embedding(terrain_positions)
        )
        terrain_padding = terrain_features[:, :, 0] <= 0.0

        inventory_slots = equipment_item_indices.shape[1]
        inventory_positions = torch.arange(
            inventory_slots, device=states.device
        ).unsqueeze(0)
        inventory_tokens = (
            self.equipment_embedding(equipment_item_indices)
            + self.equipment_count_projection(
                torch.log1p(equipment_counts).unsqueeze(-1)
            )
            + self.equipment_position_embedding(inventory_positions)
        )
        inventory_padding = (equipment_item_indices == 0) | (equipment_counts <= 0.0)

        memory = torch.cat(
            (maid_token, entity_tokens, terrain_tokens, inventory_tokens),
            dim=1,
        )
        memory_padding = torch.cat(
            (
                torch.zeros(batch_size, 1, dtype=torch.bool, device=states.device),
                entity_padding,
                terrain_padding,
                inventory_padding,
            ),
            dim=1,
        )
        if self.memory_size > 0:
            if episodic_memory is None or episodic_memory.shape != (
                batch_size,
                self.memory_size,
            ):
                raise ValueError(
                    f"episodic_memory must have shape [{batch_size}, {self.memory_size}]"
                )
            memory_token = self.episodic_memory_projection(episodic_memory).unsqueeze(1)
            has_memory = torch.linalg.vector_norm(episodic_memory, dim=1) > 1.0e-8
            memory = torch.cat((memory, memory_token), dim=1)
            memory_padding = torch.cat(
                (memory_padding, ~has_memory.unsqueeze(1)), dim=1
            )
        elif episodic_memory is not None:
            raise ValueError(
                "episodic_memory was provided to a policy without memory conditioning"
            )
        if self.command_conditioning_enabled:
            if command_ids is None or tuple(command_ids.shape) != (
                batch_size, len(COMMAND_CATEGORICAL_SIZES)
            ):
                raise ValueError(
                    f"command_ids must have shape [{batch_size}, {len(COMMAND_CATEGORICAL_SIZES)}]"
                )
            if command_values is None or tuple(command_values.shape) != (
                batch_size, COMMAND_NUMERIC_FEATURE_SIZE
            ):
                raise ValueError(
                    f"command_values must have shape [{batch_size}, {COMMAND_NUMERIC_FEATURE_SIZE}]"
                )
            if torch.any(command_ids < 0) or any(
                torch.any(command_ids[:, index] >= size)
                for index, size in enumerate(COMMAND_CATEGORICAL_SIZES)
            ):
                raise ValueError("command categorical ID is outside its vocabulary")
            if not torch.isfinite(command_values).all():
                raise ValueError("command numeric values must be finite")
            role_token = self.command_embeddings[0](command_ids[:, 0])
            objective_token = self.command_embeddings[1](command_ids[:, 1])
            target_token = (
                self.command_embeddings[2](command_ids[:, 2])
                + self.command_embeddings[3](command_ids[:, 3])
            )
            movement_token = (
                self.command_embeddings[4](command_ids[:, 4])
                + self.command_goal_projection(command_values[:, :2])
            )
            rules_token = (
                self.command_embeddings[5](command_ids[:, 5])
                + self.command_embeddings[6](command_ids[:, 6])
                + self.command_rules_projection(command_values[:, 2:])
            )
            command_tokens = torch.stack(
                (role_token, objective_token, target_token, movement_token, rules_token),
                dim=1,
            )
            command_positions = torch.arange(
                COMMAND_TOKEN_COUNT, device=states.device
            ).unsqueeze(0)
            command_tokens = command_tokens + self.command_position_embedding(command_positions)
            memory = torch.cat((memory, command_tokens), dim=1)
            memory_padding = torch.cat(
                (
                    memory_padding,
                    torch.zeros(
                        batch_size, COMMAND_TOKEN_COUNT,
                        dtype=torch.bool, device=states.device
                    ),
                ),
                dim=1,
            )
        elif command_ids is not None or command_values is not None:
            raise ValueError(
                "command tensors were provided to a policy without command conditioning"
            )

        history_tokens = None
        history_padding = None
        history_available = None
        if self.recent_history_feature_size > 0:
            if recent_history is None:
                recent_history = torch.zeros(
                    batch_size,
                    RECENT_SEQUENCE_HISTORY_SIZE,
                    self.recent_history_feature_size,
                    dtype=states.dtype,
                    device=states.device,
                )
            expected_history_shape = (
                batch_size,
                RECENT_SEQUENCE_HISTORY_SIZE,
                self.recent_history_feature_size,
            )
            if tuple(recent_history.shape) != expected_history_shape:
                raise ValueError(
                    f"recent_history must have shape {expected_history_shape}"
                )
            history_positions = torch.arange(
                RECENT_SEQUENCE_HISTORY_SIZE, device=states.device
            ).unsqueeze(0)
            history_valid = recent_history[:, :, 8] > 0.0
            history_tokens = self.recent_history_projection(
                recent_history
            ) + self.recent_history_position_embedding(history_positions)
            history_tokens = history_tokens * history_valid.unsqueeze(-1).to(
                history_tokens.dtype
            )
            history_available = history_valid.any(dim=1)
            history_padding = ~history_valid
            history_padding[:, 0] = history_padding[:, 0] & history_available
        elif recent_history is not None:
            raise ValueError(
                "recent_history was provided to a policy without recent-history conditioning"
            )
        encoded_memory = self.environment_encoder(
            memory,
            src_key_padding_mask=memory_padding,
        )
        return (
            encoded_memory,
            memory_padding,
            history_tokens,
            history_padding,
            history_available,
        )

    def _apply_command_decoder_context(self, decoder_inputs: Tensor, memory: Tensor) -> Tensor:
        if self.command_decoder_projection is None:
            return decoder_inputs
        command_memory = memory[:, -COMMAND_TOKEN_COUNT:, :]
        command_context = self.command_decoder_projection(command_memory.mean(dim=1))
        return decoder_inputs + command_context.unsqueeze(1)

    def _embed_previous_tokens(
        self,
        action_types: Tensor,
        move_grid_x: Tensor,
        move_grid_z: Tensor,
        target_indices: Tensor,
        wait_ticks: Tensor,
    ) -> Tensor:
        action_ids = action_types.clone()
        move_cell_ids = torch.where(
            action_ids == MOVE_TO_CELL,
            (move_grid_z + GRID_RADIUS) * GRID_WIDTH + (move_grid_x + GRID_RADIUS) + 1,
            0,
        )
        target_ids = torch.where(action_ids == ATTACK_TARGET, target_indices + 1, 0)
        wait_ids = torch.where(action_ids == WAIT, wait_ticks, 0)
        return (
            self.action_embedding(action_ids)
            + self.move_cell_embedding(move_cell_ids)
            + self.target_embedding(target_ids)
            + self.wait_embedding(wait_ids)
        )

    def forward(
        self,
        states: Tensor,
        entity_type_indices: Tensor,
        terrain_block_indices: Tensor,
        equipment_item_indices: Tensor,
        equipment_counts: Tensor,
        action_types: Tensor,
        move_grid_x: Tensor,
        move_grid_z: Tensor,
        target_indices: Tensor,
        wait_ticks: Tensor,
        episodic_memory: Tensor | None = None,
        recent_history: Tensor | None = None,
        command_ids: Tensor | None = None,
        command_values: Tensor | None = None,
    ) -> dict[str, Tensor]:
        (
            memory,
            memory_padding,
            history_tokens,
            history_padding,
            history_available,
        ) = self.encode_environment(
            states,
            entity_type_indices,
            terrain_block_indices,
            equipment_item_indices,
            equipment_counts,
            episodic_memory,
            recent_history,
            command_ids,
            command_values,
        )

        batch_size, sequence_length = action_types.shape
        decoder_actions = torch.full(
            (batch_size, sequence_length),
            BEGIN_SEQUENCE,
            dtype=torch.long,
            device=states.device,
        )
        decoder_actions[:, 1:] = action_types[:, :-1]

        decoder_x = torch.zeros_like(move_grid_x)
        decoder_z = torch.zeros_like(move_grid_z)
        decoder_targets = torch.full_like(target_indices, -1)
        decoder_waits = torch.zeros_like(wait_ticks)
        decoder_x[:, 1:] = move_grid_x[:, :-1]
        decoder_z[:, 1:] = move_grid_z[:, :-1]
        decoder_targets[:, 1:] = target_indices[:, :-1]
        decoder_waits[:, 1:] = wait_ticks[:, :-1]

        decoder_inputs = self._embed_previous_tokens(
            decoder_actions,
            decoder_x,
            decoder_z,
            decoder_targets,
            decoder_waits,
        )
        decoder_inputs = self._apply_command_decoder_context(decoder_inputs, memory)
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=states.device,
            ),
            diagonal=1,
        )
        decoded = self.sequence_decoder(
            decoder_inputs,
            memory,
            tgt_mask=causal_mask,
            memory_key_padding_mask=memory_padding,
        )
        if history_tokens is not None:
            history_attention_output, _ = self.recent_history_attention(
                decoded,
                history_tokens,
                history_tokens,
                key_padding_mask=history_padding,
                need_weights=False,
            )
            history_attention_output = (
                history_attention_output * history_available[:, None, None]
            )
            decoded = decoded + self.recent_history_gate * history_attention_output
        return {
            "action_types": self.action_type_head(decoded),
            "move_cells": self.move_cell_head(decoded),
            "target_indices": self.target_head(decoded),
            "wait_ticks": self.wait_head(decoded),
        }

    @staticmethod
    def sequence_loss(
        outputs: dict[str, Tensor],
        batch: dict[str, Tensor],
        action_class_weights: Tensor | None = None,
    ) -> Tensor:
        valid = batch["action_mask"]
        action_types = batch["action_types"]
        action_loss = _masked_cross_entropy(
            outputs["action_types"],
            action_types,
            valid,
            action_class_weights,
        )
        move_mask = valid & (action_types == MOVE_TO_CELL)
        move_cell_targets = (batch["move_grid_z"] + GRID_RADIUS) * GRID_WIDTH + (
            batch["move_grid_x"] + GRID_RADIUS
        )
        move_cell_loss = _masked_cross_entropy(
            outputs["move_cells"],
            move_cell_targets,
            move_mask,
        )
        attack_mask = valid & (action_types == ATTACK_TARGET)
        attack_loss = _masked_cross_entropy(
            outputs["target_indices"],
            batch["target_indices"],
            attack_mask,
        )
        wait_mask = valid & (action_types == WAIT)
        wait_loss = _masked_cross_entropy(
            outputs["wait_ticks"],
            batch["wait_ticks"] - 1,
            wait_mask,
        )
        return action_loss + move_cell_loss + attack_loss + wait_loss

    @torch.no_grad()
    def generate(
        self,
        states: Tensor,
        entity_type_indices: Tensor,
        terrain_block_indices: Tensor,
        equipment_item_indices: Tensor,
        equipment_counts: Tensor,
        max_steps: int = DEFAULT_GENERATED_ACTION_STEPS,
        stochastic: bool | Tensor = False,
        episodic_memory: Tensor | None = None,
        noise_scale: float | Tensor = 0.0,
        recent_history: Tensor | None = None,
        command_ids: Tensor | None = None,
        command_values: Tensor | None = None,
    ) -> list[dict[str, int | str]] | list[list[dict[str, int | str]]]:
        """Generate one sequence or a batch of sequences using shared decoder passes."""
        self.eval()
        if states.ndim != 2 or states.shape[0] < 1:
            raise ValueError(
                "generate expects states with shape [batch_size, input_size]"
            )
        batch_size = states.shape[0]
        device = states.device
        stochastic_flags = torch.as_tensor(stochastic, dtype=torch.bool, device=device)
        if stochastic_flags.ndim == 0:
            stochastic_flags = stochastic_flags.expand(batch_size)
        if stochastic_flags.shape != (batch_size,):
            raise ValueError("stochastic must be a bool or one bool per observation")
        noise_scales = torch.as_tensor(noise_scale, dtype=states.dtype, device=device)
        if noise_scales.ndim == 0:
            noise_scales = noise_scales.expand(batch_size)
        if (
            noise_scales.shape != (batch_size,)
            or not torch.isfinite(noise_scales).all()
            or torch.any(noise_scales < 0)
        ):
            raise ValueError(
                "noise_scale must contain finite non-negative values per observation"
            )

        entity_start = self.maid_feature_count
        entity_end = entity_start + MAX_ENTITY_TARGETS * self.entity_feature_count
        terrain_end = entity_end + GRID_WIDTH * GRID_WIDTH * self.terrain_feature_count
        entity_features = states[:, entity_start:entity_end].reshape(
            batch_size, MAX_ENTITY_TARGETS, self.entity_feature_count
        )
        terrain_features = states[:, entity_end:terrain_end].reshape(
            batch_size, GRID_WIDTH * GRID_WIDTH, self.terrain_feature_count
        )
        valid_targets = (
            (entity_features[:, :, 0] > 0.0)
            & (entity_features[:, :, 7] > 0.0)
            & (entity_features[:, :, 9] < 0.5)
        )
        valid_move_cells = (terrain_features[:, :, 0] > 0.0) & (
            terrain_features[:, :, 3] > 0.5
        )
        cell_grid_x = (
            torch.arange(GRID_WIDTH, device=device).repeat(GRID_WIDTH) - GRID_RADIUS
        )
        cell_grid_z = (
            torch.arange(GRID_WIDTH, device=device).repeat_interleave(GRID_WIDTH)
            - GRID_RADIUS
        )
        memory, memory_padding, history_tokens, history_padding, history_available = (
            self.encode_environment(
                states,
                entity_type_indices,
                terrain_block_indices,
                equipment_item_indices,
                equipment_counts,
                episodic_memory,
                recent_history,
                command_ids,
                command_values,
            )
        )

        generated: list[list[dict[str, int | str]]] = [[] for _ in range(batch_size)]
        generation_diagnostics: list[list[dict[str, float | int]]] = [
            [] for _ in range(batch_size)
        ]
        ended = torch.zeros(batch_size, dtype=torch.bool, device=device)
        for generation_step in range(min(max_steps, MAX_STEPS - 1)):
            prefixes = [[BEGIN_SEQUENCE] for _ in range(batch_size)]
            x_prefixes, z_prefixes = [[0] for _ in range(batch_size)], [
                [0] for _ in range(batch_size)
            ]
            target_prefixes, wait_prefixes = [[-1] for _ in range(batch_size)], [
                [0] for _ in range(batch_size)
            ]
            allowed_move_cells = torch.zeros_like(valid_move_cells)
            for row in range(batch_size):
                for step in generated[row]:
                    prefixes[row].append(_action_name_to_id(step["actionType"]))
                    x_prefixes[row].append(int(step.get("gridX", 0)))
                    z_prefixes[row].append(int(step.get("gridZ", 0)))
                    target_prefixes[row].append(int(step.get("targetIndex", -1)))
                    wait_prefixes[row].append(int(step.get("durationTicks", 0)))
                if ended[row]:
                    prefixes[row].append(END_SEQUENCE)
                    x_prefixes[row].append(0)
                    z_prefixes[row].append(0)
                    target_prefixes[row].append(-1)
                    wait_prefixes[row].append(0)
                    while len(prefixes[row]) < generation_step + 1:
                        prefixes[row].append(END_SEQUENCE)
                        x_prefixes[row].append(0)
                        z_prefixes[row].append(0)
                        target_prefixes[row].append(-1)
                        wait_prefixes[row].append(0)
                    continue
                previous_move = next(
                    (
                        step
                        for step in reversed(generated[row])
                        if step["actionType"] == "MOVE_TO_CELL"
                    ),
                    None,
                )
                previous_x = 0 if previous_move is None else int(previous_move["gridX"])
                previous_z = 0 if previous_move is None else int(previous_move["gridZ"])
                adjacent = (
                    (torch.abs(cell_grid_x - previous_x) <= 1)
                    & (torch.abs(cell_grid_z - previous_z) <= 1)
                    & ((cell_grid_x != previous_x) | (cell_grid_z != previous_z))
                )
                allowed_move_cells[row] = valid_move_cells[row] & adjacent

            decoder_inputs = self._embed_previous_tokens(
                torch.tensor(prefixes, dtype=torch.long, device=device),
                torch.tensor(x_prefixes, dtype=torch.long, device=device),
                torch.tensor(z_prefixes, dtype=torch.long, device=device),
                torch.tensor(target_prefixes, dtype=torch.long, device=device),
                torch.tensor(wait_prefixes, dtype=torch.long, device=device),
            )
            decoder_inputs = self._apply_command_decoder_context(decoder_inputs, memory)
            length = decoder_inputs.shape[1]
            causal_mask = torch.triu(
                torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1
            )
            decoded = self.sequence_decoder(
                decoder_inputs,
                memory,
                tgt_mask=causal_mask,
                memory_key_padding_mask=memory_padding,
            )
            if history_tokens is not None:
                history_output, _ = self.recent_history_attention(
                    decoded,
                    history_tokens,
                    history_tokens,
                    key_padding_mask=history_padding,
                    need_weights=False,
                )
                decoded = decoded + self.recent_history_gate * (
                    history_output * history_available[:, None, None]
                )
            last = decoded[:, -1]
            action_logits = self.action_type_head(last)
            action_logits[:, ATTACK_TARGET] = action_logits[
                :, ATTACK_TARGET
            ].masked_fill(~valid_targets.any(dim=1), -torch.inf)
            action_logits[:, MOVE_TO_CELL] = action_logits[:, MOVE_TO_CELL].masked_fill(
                ~allowed_move_cells.any(dim=1), -torch.inf
            )
            hostile_action_mask = (
                valid_targets.any(dim=1)
                if generation_step == 0
                else torch.zeros(batch_size, dtype=torch.bool, device=device)
            )
            end_sequence_mask = hostile_action_mask
            wait_sequence_mask = hostile_action_mask
            action_logits[end_sequence_mask, END_SEQUENCE] = -torch.inf
            action_logits[wait_sequence_mask, WAIT] = -torch.inf
            if self.maid_feature_count > SHIELD_RAISED_FEATURE_INDEX:
                action_logits[:, RAISE_SHIELD] = action_logits[
                    :, RAISE_SHIELD
                ].masked_fill(
                    ~(states[:, SHIELD_HOLDING_FEATURE_INDEX] > 0.5), -torch.inf
                )
                action_logits[:, LOWER_SHIELD] = action_logits[
                    :, LOWER_SHIELD
                ].masked_fill(
                    ~(states[:, SHIELD_RAISED_FEATURE_INDEX] > 0.5), -torch.inf
                )
            else:
                action_logits[:, RAISE_SHIELD] = -torch.inf
                action_logits[:, LOWER_SHIELD] = -torch.inf
            action_probabilities = torch.softmax(action_logits, dim=-1)
            action_log_probabilities = torch.log_softmax(action_logits, dim=-1)
            action_entropy = -(
                action_probabilities
                * torch.where(
                    torch.isfinite(action_log_probabilities),
                    action_log_probabilities,
                    torch.zeros_like(action_log_probabilities),
                )
            ).sum(dim=-1)
            action_top_probability = action_probabilities.max(dim=-1).values
            action_ids = _select_action_indices(
                action_logits, stochastic_flags, noise_scales
            )
            selected_action_probability = action_probabilities.gather(
                1, action_ids.unsqueeze(1)
            ).squeeze(1)
            action_ids = torch.where(
                ended, torch.full_like(action_ids, END_SEQUENCE), action_ids
            )
            active = torch.nonzero(~ended, as_tuple=False).flatten()
            for row in active.tolist():
                generation_diagnostics[row].append({
                    "step": generation_step,
                    "actionTypeId": int(action_ids[row].item()),
                    "validTargetCount": int(valid_targets[row].sum().item()),
                    "validMoveCellCount": int(allowed_move_cells[row].sum().item()),
                    "endSequenceMasked": int(end_sequence_mask[row].item()),
                    "waitMasked": int(wait_sequence_mask[row].item()),
                    "actionTypeProbabilities": [
                        float(value) for value in action_probabilities[row].tolist()
                    ],
                    "actionTypeEntropy": float(action_entropy[row].item()),
                    "actionTypeTopProbability": float(action_top_probability[row].item()),
                    "selectedActionTypeProbability": float(
                        selected_action_probability[row].item()
                    ),
                })

            for action_id in (RAISE_SHIELD, LOWER_SHIELD):
                rows = active[action_ids[active] == action_id]
                for row in rows.tolist():
                    generated[row].append(
                        {
                            "actionType": (
                                "RAISE_SHIELD"
                                if action_id == RAISE_SHIELD
                                else "LOWER_SHIELD"
                            ),
                            "gridX": 0,
                            "gridZ": 0,
                            "targetIndex": -1,
                            "durationTicks": 0,
                        }
                    )
            rows = active[action_ids[active] == MOVE_TO_CELL]
            if rows.numel():
                move_logits = self.move_cell_head(last[rows]).masked_fill(
                    ~allowed_move_cells[rows], -torch.inf
                )
                move_probabilities = torch.softmax(move_logits, dim=-1)
                move_log_probabilities = torch.log_softmax(move_logits, dim=-1)
                move_entropy = -(
                    move_probabilities
                    * torch.where(
                        torch.isfinite(move_log_probabilities),
                        move_log_probabilities,
                        torch.zeros_like(move_log_probabilities),
                    )
                ).sum(dim=-1)
                move_top_probability = move_probabilities.max(dim=-1).values
                choices = _select_action_indices(
                    move_logits, stochastic_flags[rows], noise_scales[rows]
                )
                move_selected_probability = move_probabilities.gather(
                    1, choices.unsqueeze(1)
                ).squeeze(1)
                for local_index, (row, cell) in enumerate(zip(rows.tolist(), choices.tolist())):
                    generation_diagnostics[row][-1].update({
                        "conditionalHead": 1,
                        # Preserve the movement-cell distribution so Command Swap
                        # can distinguish true directional conditioning from an
                        # action-type-only probability shift.
                        "conditionalProbabilities": [
                            float(value) for value in move_probabilities[local_index].tolist()
                        ],
                        "conditionalSelectedIndex": int(cell),
                        "conditionalEntropy": float(move_entropy[local_index].item()),
                        "conditionalTopProbability": float(
                            move_top_probability[local_index].item()
                        ),
                        "selectedConditionalProbability": float(
                            move_selected_probability[local_index].item()
                        ),
                    })
                    generated[row].append(
                        {
                            "actionType": "MOVE_TO_CELL",
                            "gridX": cell % GRID_WIDTH - GRID_RADIUS,
                            "gridZ": cell // GRID_WIDTH - GRID_RADIUS,
                            "targetIndex": -1,
                            "durationTicks": 0,
                        }
                    )
            rows = active[action_ids[active] == ATTACK_TARGET]
            if rows.numel():
                target_logits = self.target_head(last[rows]).masked_fill(
                    ~valid_targets[rows], -torch.inf
                )
                target_probabilities = torch.softmax(target_logits, dim=-1)
                target_log_probabilities = torch.log_softmax(target_logits, dim=-1)
                target_entropy = -(
                    target_probabilities
                    * torch.where(
                        torch.isfinite(target_log_probabilities),
                        target_log_probabilities,
                        torch.zeros_like(target_log_probabilities),
                    )
                ).sum(dim=-1)
                target_top_probability = target_probabilities.max(dim=-1).values
                choices = _select_action_indices(
                    target_logits, stochastic_flags[rows], noise_scales[rows]
                )
                target_selected_probability = target_probabilities.gather(
                    1, choices.unsqueeze(1)
                ).squeeze(1)
                for local_index, (row, target) in enumerate(zip(rows.tolist(), choices.tolist())):
                    generation_diagnostics[row][-1].update({
                        "conditionalHead": 2,
                        "conditionalProbabilities": [
                            float(value) for value in target_probabilities[local_index].tolist()
                        ],
                        "conditionalSelectedIndex": int(target),
                        "conditionalEntropy": float(target_entropy[local_index].item()),
                        "conditionalTopProbability": float(
                            target_top_probability[local_index].item()
                        ),
                        "selectedConditionalProbability": float(
                            target_selected_probability[local_index].item()
                        ),
                    })
                    generated[row].append(
                        {
                            "actionType": "ATTACK_TARGET",
                            "gridX": 0,
                            "gridZ": 0,
                            "targetIndex": target,
                            "durationTicks": 0,
                        }
                    )
            rows = active[
                (action_ids[active] != RAISE_SHIELD)
                & (action_ids[active] != LOWER_SHIELD)
                & (action_ids[active] != MOVE_TO_CELL)
                & (action_ids[active] != ATTACK_TARGET)
                & (action_ids[active] != END_SEQUENCE)
            ]
            if rows.numel():
                wait_logits = self.wait_head(last[rows])
                wait_probabilities = torch.softmax(wait_logits, dim=-1)
                wait_log_probabilities = torch.log_softmax(wait_logits, dim=-1)
                wait_entropy = -(
                    wait_probabilities
                    * torch.where(
                        torch.isfinite(wait_log_probabilities),
                        wait_log_probabilities,
                        torch.zeros_like(wait_log_probabilities),
                    )
                ).sum(dim=-1)
                wait_top_probability = wait_probabilities.max(dim=-1).values
                choices = _select_action_indices(
                    wait_logits, stochastic_flags[rows], noise_scales[rows]
                )
                wait_selected_probability = wait_probabilities.gather(
                    1, choices.unsqueeze(1)
                ).squeeze(1)
                for local_index, (row, duration) in enumerate(zip(rows.tolist(), choices.tolist())):
                    generation_diagnostics[row][-1].update({
                        "conditionalHead": 3,
                        "conditionalProbabilities": [
                            float(value) for value in wait_probabilities[local_index].tolist()
                        ],
                        "conditionalSelectedIndex": int(duration),
                        "conditionalEntropy": float(wait_entropy[local_index].item()),
                        "conditionalTopProbability": float(
                            wait_top_probability[local_index].item()
                        ),
                        "selectedConditionalProbability": float(
                            wait_selected_probability[local_index].item()
                        ),
                    })
                    generated[row].append(
                        {
                            "actionType": "WAIT",
                            "gridX": 0,
                            "gridZ": 0,
                            "targetIndex": -1,
                            "durationTicks": duration + 1,
                        }
                    )
            ended |= action_ids == END_SEQUENCE
            if bool(ended.all()):
                break

        for sequence in generated:
            sequence.append(
                {
                    "actionType": "END_SEQUENCE",
                    "gridX": 0,
                    "gridZ": 0,
                    "targetIndex": -1,
                    "durationTicks": 0,
                }
            )
        self.last_generation_diagnostics = generation_diagnostics
        return generated[0] if batch_size == 1 else generated


def _select_action_indices(
    logits: Tensor, stochastic: Tensor, noise_scale: Tensor
) -> Tensor:
    if (
        logits.ndim != 2
        or stochastic.shape != (logits.shape[0],)
        or noise_scale.shape != (logits.shape[0],)
    ):
        raise ValueError(
            "batched action selection expects per-row stochastic and noise settings"
        )
    if torch.any(noise_scale > 0):
        logits = logits + torch.randn_like(logits) * noise_scale[:, None]
    selected = logits.argmax(dim=-1)
    stochastic_rows = torch.nonzero(stochastic, as_tuple=False).flatten()
    if stochastic_rows.numel():
        selected[stochastic_rows] = torch.multinomial(
            torch.softmax(logits[stochastic_rows], dim=-1), 1
        ).squeeze(-1)
    return selected


def _select_action_index(logits: Tensor, stochastic: bool, noise_scale: float) -> int:
    if not math.isfinite(noise_scale) or noise_scale < 0.0:
        raise ValueError("noise_scale must be finite and non-negative")
    flags = torch.full(
        (logits.shape[0],), stochastic, dtype=torch.bool, device=logits.device
    )
    scales = torch.full(
        (logits.shape[0],), noise_scale, dtype=logits.dtype, device=logits.device
    )
    return int(_select_action_indices(logits.reshape(1, -1), flags, scales).item())


def _action_name_to_id(name: str | int) -> int:
    if isinstance(name, int):
        return name
    return {
        "MOVE_TO_CELL": MOVE_TO_CELL,
        "ATTACK_TARGET": ATTACK_TARGET,
        "WAIT": WAIT,
        "END_SEQUENCE": END_SEQUENCE,
        "RAISE_SHIELD": RAISE_SHIELD,
        "LOWER_SHIELD": LOWER_SHIELD,
    }[name]


def _masked_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    mask: Tensor,
    class_weights: Tensor | None = None,
) -> Tensor:
    if not torch.any(mask):
        return logits.sum() * 0.0

    invalid_targets = mask & ((targets < 0) | (targets >= logits.shape[-1]))
    if torch.any(invalid_targets):
        raise ValueError("an unmasked target is outside the logits class range")

    safe_targets = targets.masked_fill(~mask, 0)
    losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        safe_targets.reshape(-1),
        reduction="none",
        weight=class_weights,
    ).reshape_as(mask)
    return losses[mask].mean()


def _move_batch(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {name: value.to(device) for name, value in batch.items()}


def train_epoch(
    model: UnifiedCombatPolicy,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    action_class_weights: Tensor | None = None,
) -> float:
    model.train()
    total_loss = 0.0
    sample_count = 0
    batch_count = len(loader)
    progress_interval = max(1, math.ceil(batch_count / 5))
    epoch_started = time.perf_counter()
    for batch_index, raw_batch in enumerate(loader, start=1):
        batch = _move_batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(
            batch["states"],
            batch["entity_type_indices"],
            batch["terrain_block_indices"],
            batch["equipment_item_indices"],
            batch["equipment_counts"],
            batch["action_types"],
            batch["move_grid_x"],
            batch["move_grid_z"],
            batch["target_indices"],
            batch["wait_ticks"],
            batch.get("episodic_memory"),
            batch.get("recent_history"),
            batch.get("command_ids") if model.command_conditioning_enabled else None,
            batch.get("command_values") if model.command_conditioning_enabled else None,
        )
        loss = model.sequence_loss(outputs, batch, action_class_weights)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += float(loss.item()) * batch["states"].shape[0]
        sample_count += batch["states"].shape[0]

        if (
            batch_index == 1
            or batch_index % progress_interval == 0
            or batch_index == batch_count
        ):
            elapsed_seconds = time.perf_counter() - epoch_started
            running_loss = total_loss / max(1, sample_count)
            print(
                f"batch_progress={batch_index}/{batch_count} "
                f"samples={sample_count}/{len(loader.dataset)} "
                f"train_loss={running_loss:.6f} "
                f"elapsed_seconds={elapsed_seconds:.1f}",
                flush=True,
            )

    return total_loss / max(1, sample_count)


@torch.no_grad()
def evaluate(
    model: UnifiedCombatPolicy,
    loader: DataLoader,
    device: torch.device,
    action_class_weights: Tensor | None = None,
) -> float:
    model.eval()
    total_loss = 0.0
    sample_count = 0
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        outputs = model(
            batch["states"],
            batch["entity_type_indices"],
            batch["terrain_block_indices"],
            batch["equipment_item_indices"],
            batch["equipment_counts"],
            batch["action_types"],
            batch["move_grid_x"],
            batch["move_grid_z"],
            batch["target_indices"],
            batch["wait_ticks"],
            batch.get("episodic_memory"),
            batch.get("recent_history"),
            batch.get("command_ids") if model.command_conditioning_enabled else None,
            batch.get("command_values") if model.command_conditioning_enabled else None,
        )
        loss = model.sequence_loss(outputs, batch, action_class_weights)
        total_loss += float(loss.item()) * batch["states"].shape[0]
        sample_count += batch["states"].shape[0]
    return total_loss / max(1, sample_count)


@torch.no_grad()
def evaluate_command_metrics(
    model: UnifiedCombatPolicy,
    loader: DataLoader,
    device: torch.device,
    action_class_weights: Tensor | None = None,
) -> dict[str, float | int]:
    """Return per-command teacher-forced loss and action-token accuracy."""
    model.eval()
    total_loss = 0.0
    sample_count = 0
    correct_actions = 0
    action_count = 0
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        outputs = model(
            batch["states"],
            batch["entity_type_indices"],
            batch["terrain_block_indices"],
            batch["equipment_item_indices"],
            batch["equipment_counts"],
            batch["action_types"],
            batch["move_grid_x"],
            batch["move_grid_z"],
            batch["target_indices"],
            batch["wait_ticks"],
            batch.get("episodic_memory"),
            batch.get("recent_history"),
            batch.get("command_ids") if model.command_conditioning_enabled else None,
            batch.get("command_values") if model.command_conditioning_enabled else None,
        )
        loss = model.sequence_loss(outputs, batch, action_class_weights)
        batch_size = batch["states"].shape[0]
        total_loss += float(loss.item()) * batch_size
        sample_count += batch_size
        mask = batch["action_mask"]
        correct_actions += int(
            (
                outputs["action_types"].argmax(dim=-1)[mask]
                == batch["action_types"][mask]
            ).sum().item()
        )
        action_count += int(mask.sum().item())
    return {
        "samples": sample_count,
        "loss": total_loss / max(1, sample_count),
        "action_accuracy": correct_actions / max(1, action_count),
        "action_tokens": action_count,
    }


def split_by_combat_episode(
    game_times: np.ndarray,
    validation_ratio: float,
    seed: int,
    episode_gap_ticks: int,
) -> tuple[list[int], list[int], str, int]:
    if game_times.ndim != 1 or game_times.size == 0:
        raise ValueError("game_times must be a non-empty one-dimensional array")
    if episode_gap_ticks < 1:
        raise ValueError("episode_gap_ticks must be positive")

    ordered_times = np.unique(game_times)
    episode_by_time: dict[int, int] = {}
    episode_id = -1
    previous_time: int | None = None
    for game_time in ordered_times.tolist():
        if previous_time is None or game_time - previous_time > episode_gap_ticks:
            episode_id += 1
        episode_by_time[int(game_time)] = episode_id
        previous_time = int(game_time)

    episode_ids = np.asarray(
        [episode_by_time[int(game_time)] for game_time in game_times],
        dtype=np.int64,
    )
    episode_count = episode_id + 1
    if validation_ratio <= 0.0:
        return list(range(game_times.size)), [], "disabled", episode_count

    generator = np.random.default_rng(seed)
    if episode_count >= 2:
        shuffled_episodes = generator.permutation(episode_count)
        validation_count = min(
            max(1, int(round(episode_count * validation_ratio))),
            episode_count - 1,
        )
        validation_episodes = set(shuffled_episodes[:validation_count].tolist())
        validation_mask = np.asarray(
            [episode in validation_episodes for episode in episode_ids],
            dtype=np.bool_,
        )
        mode = "episode"
    elif ordered_times.size >= 2:
        validation_time_count = min(
            max(1, int(round(ordered_times.size * validation_ratio))),
            ordered_times.size - 1,
        )
        validation_start = ordered_times[-validation_time_count]
        validation_mask = game_times >= validation_start
        mode = "chronological_fallback"
    else:
        return (
            list(range(game_times.size)),
            [],
            "unavailable_single_timestamp",
            episode_count,
        )

    training_indices = np.flatnonzero(~validation_mask).tolist()
    validation_indices = np.flatnonzero(validation_mask).tolist()
    if not training_indices or not validation_indices:
        raise RuntimeError("combat-episode split produced an empty partition")
    return training_indices, validation_indices, mode, episode_count


def _build_action_class_weights(
    action_types: np.ndarray,
    action_mask: np.ndarray,
    power: float,
    maximum: float,
    device: torch.device,
) -> tuple[Tensor, np.ndarray]:
    if power < 0.0:
        raise ValueError("action class weight power must be non-negative")
    if maximum < 1.0:
        raise ValueError("maximum action class weight must be at least 1")

    counts = np.bincount(
        action_types[action_mask].astype(np.int64),
        minlength=ACTION_TYPE_COUNT,
    )[:ACTION_TYPE_COUNT]
    weights = np.ones(ACTION_TYPE_COUNT, dtype=np.float32)
    present = counts > 0
    if power > 0.0 and np.any(present):
        weights[present] = np.power(
            counts[present].sum() / counts[present],
            power,
        )
        weights = np.minimum(weights, maximum)
        average_weight = np.average(weights[present], weights=counts[present])
        if average_weight > 0.0:
            weights[present] /= average_weight
    return torch.tensor(weights, dtype=torch.float32, device=device), counts


def train(args: argparse.Namespace) -> None:
    dataset = SequenceDataset(args.dataset)
    if args.command_conditioning and not dataset.has_command_data:
        raise ValueError(
            "--command-conditioning requires at least one non-neutral command; "
            f"records={len(dataset)} non_neutral={dataset.non_neutral_command_count} "
            f"neutral={dataset.neutral_command_count}. Legacy JSONL conversion "
            "creates neutral commands and cannot be used as command supervision."
        )
    if dataset.states.shape[1] <= 0:
        raise ValueError("Dataset has no numeric input features")

    maid_feature_count = sum(
        1 for name in _load_feature_names(args.dataset) if name.startswith("maid.")
    )
    if maid_feature_count <= 0:
        raise ValueError("Feature schema has no maid feature group")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model = UnifiedCombatPolicy(
        input_size=dataset.states.shape[1],
        maid_feature_count=maid_feature_count,
        entity_vocabulary_size=len(dataset.entity_type_vocabulary),
        terrain_block_vocabulary_size=len(dataset.terrain_block_vocabulary),
        equipment_vocabulary_size=len(dataset.equipment_vocabulary),
        inventory_slot_count=dataset.equipment_item_indices.shape[1],
        model_width=args.model_width,
        attention_heads=args.attention_heads,
        encoder_layers=args.encoder_layers,
        decoder_layers=args.decoder_layers,
        recent_history_feature_size=RECENT_SEQUENCE_HISTORY_FEATURE_SIZE,
        command_conditioning_enabled=args.command_conditioning,
    ).to(device)

    training_indices, validation_indices, split_mode, episode_count = (
        split_by_combat_episode(
            dataset.game_times,
            args.validation_ratio,
            args.seed,
            args.episode_gap_ticks,
        )
    )
    action_names = (
        "MOVE_TO_CELL",
        "ATTACK_TARGET",
        "WAIT",
        "END_SEQUENCE",
        "RAISE_SHIELD",
        "LOWER_SHIELD",
    )
    full_action_counts = np.bincount(
        dataset.action_types[dataset.action_mask].astype(np.int64),
        minlength=len(action_names),
    )[: len(action_names)]
    action_class_weights, training_action_counts = _build_action_class_weights(
        dataset.action_types[training_indices],
        dataset.action_mask[training_indices],
        args.action_class_weight_power,
        args.max_action_class_weight,
        device,
    )
    print(
        "dataset_action_distribution "
        + json.dumps(
            {
                name: {
                    "count": int(full_action_counts[index]),
                    "ratio": float(
                        full_action_counts[index]
                        / max(1, int(full_action_counts.sum()))
                    ),
                }
                for index, name in enumerate(action_names)
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if args.command_conditioning:
        command_counts = {
            name: int(len(indices))
            for name, indices in command_family_indices(
                dataset.command_ids, np.asarray(training_indices, dtype=np.int64)
            ).items()
        }
        print(
            "training_command_distribution "
            + json.dumps(command_counts, sort_keys=True),
            flush=True,
        )
    print(
        f"validation_split={split_mode} episodes={episode_count} "
        f"training_samples={len(training_indices)} "
        f"validation_samples={len(validation_indices)} "
        f"training_action_counts={training_action_counts.tolist()} "
        f"action_class_weights={action_class_weights.detach().cpu().tolist()}",
        flush=True,
    )

    training_loader = DataLoader(
        Subset(dataset, training_indices),
        batch_size=args.batch_size,
        shuffle=True,
    )
    validation_loader = (
        DataLoader(
            Subset(dataset, validation_indices),
            batch_size=args.batch_size,
            shuffle=False,
        )
        if validation_indices
        else None
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    best_validation_loss = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    epochs_completed = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reset_peak_device_memory(device)
    training_started = time.perf_counter()
    print(
        f"training_started samples={len(dataset)} "
        f"training_samples={len(training_indices)} "
        f"validation_samples={len(validation_indices)} "
        f"epochs={args.epochs} early_stopping_patience={args.early_stopping_patience} "
        f"batch_size={args.batch_size} batches_per_epoch={len(training_loader)} "
        f"device={device}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        training_loss = train_epoch(
            model,
            training_loader,
            optimizer,
            device,
            action_class_weights,
        )
        validation_loss = (
            evaluate(
                model,
                validation_loader,
                device,
                action_class_weights,
            )
            if validation_loader is not None
            else training_loss
        )
        validation_command_metrics: dict[str, dict[str, float | int] | None] = {}
        if args.command_conditioning and validation_loader is not None:
            for command_name, command_indices in command_family_indices(
                dataset.command_ids, np.asarray(validation_indices, dtype=np.int64)
            ).items():
                if len(command_indices) == 0:
                    validation_command_metrics[command_name] = None
                    continue
                command_loader = DataLoader(
                    Subset(dataset, command_indices.tolist()),
                    batch_size=args.batch_size,
                    shuffle=False,
                )
                validation_command_metrics[command_name] = evaluate_command_metrics(
                    model, command_loader, device, action_class_weights
                )
        epochs_completed = epoch
        epoch_elapsed = time.perf_counter() - epoch_started
        total_elapsed = time.perf_counter() - training_started
        average_epoch_seconds = total_elapsed / epoch
        remaining_epochs = args.epochs - epoch
        eta_seconds = average_epoch_seconds * remaining_epochs
        print(
            f"epoch={epoch}/{args.epochs} train_loss={training_loss:.6f} "
            f"validation_loss={validation_loss:.6f} "
            f"validation_command_metrics={json.dumps(validation_command_metrics, sort_keys=True)} "
            f"device={device} "
            f"epoch_seconds={epoch_elapsed:.1f} "
            f"elapsed_seconds={total_elapsed:.1f} "
            f"eta_seconds={eta_seconds:.1f} "
            f"{format_device_memory_metrics(device)}",
            flush=True,
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_config": {
                    "input_size": dataset.states.shape[1],
                    "maid_feature_count": maid_feature_count,
                    "entity_feature_count": model.entity_feature_count,
                    "terrain_feature_count": model.terrain_feature_count,
                    "entity_vocabulary_size": len(dataset.entity_type_vocabulary),
                    "terrain_block_vocabulary_size": len(
                        dataset.terrain_block_vocabulary
                    ),
                    "equipment_vocabulary_size": len(dataset.equipment_vocabulary),
                    "inventory_slot_count": dataset.equipment_item_indices.shape[1],
                    "model_width": args.model_width,
                    "attention_heads": args.attention_heads,
                    "encoder_layers": args.encoder_layers,
                    "decoder_layers": args.decoder_layers,
                    "recent_history_feature_size": RECENT_SEQUENCE_HISTORY_FEATURE_SIZE,
                    "command_conditioning_enabled": args.command_conditioning,
                },
                "schema_version": dataset.schema_version,
                "categorical_schema_version": dataset.categorical_schema_version,
                "schema_fingerprint": dataset.schema_fingerprint,
                "entity_type_vocabulary": dataset.entity_type_vocabulary,
                "terrain_block_vocabulary": dataset.terrain_block_vocabulary,
                "equipment_vocabulary": dataset.equipment_vocabulary,
                "action_types": [
                    "MOVE_TO_CELL",
                    "ATTACK_TARGET",
                    "WAIT",
                    "END_SEQUENCE",
                ],
                "best_validation_loss": best_validation_loss,
                "validation_command_metrics": validation_command_metrics,
                "best_epoch": best_epoch,
                "action_class_counts": training_action_counts.tolist(),
                "action_class_weights": action_class_weights.detach().cpu().tolist(),
                "validation_split_mode": split_mode,
                "validation_episode_count": episode_count,
                "episode_gap_ticks": args.episode_gap_ticks,
            }
            metadata = build_checkpoint_metadata(
                dataset.schema_version,
                dataset.categorical_schema_version,
                dataset.schema_fingerprint,
                COMMAND_SCHEMA_VERSION if args.command_conditioning else None,
            )
            if metadata is not None:
                checkpoint["metadata"] = metadata
            if args.command_conditioning:
                checkpoint["command_schema_version"] = COMMAND_SCHEMA_VERSION
            torch.save(checkpoint, args.output)
        else:
            epochs_without_improvement += 1

        if (
            validation_loader is not None
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            print(
                f"early_stopping epoch={epoch} best_epoch={best_epoch} "
                f"patience={args.early_stopping_patience} "
                f"best_validation_loss={best_validation_loss:.6f}",
                flush=True,
            )
            break

    total_elapsed = time.perf_counter() - training_started
    print(
        f"saved={args.output} best_epoch={best_epoch} "
        f"best_validation_loss={best_validation_loss:.6f} "
        f"epochs_completed={epochs_completed} elapsed_seconds={total_elapsed:.1f}",
        flush=True,
    )


def _load_feature_names(dataset_path: Path) -> list[str]:
    with np.load(dataset_path, allow_pickle=False) as data:
        return data["feature_names"].astype(str).tolist()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, required=True, help="combat_sequence_dataset.npz"
    )
    parser.add_argument("--output", type=Path, default=Path("unified_combat_policy.pt"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=5,
        help="Stop when validation loss does not improve for this many consecutive epochs",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument(
        "--episode-gap-ticks",
        type=int,
        default=1200,
        help="Game-time gap that separates independent combat episodes",
    )
    parser.add_argument(
        "--action-class-weight-power",
        type=float,
        default=0.5,
        help="Inverse-frequency weighting power; set 0 to disable",
    )
    parser.add_argument(
        "--max-action-class-weight",
        type=float,
        default=5.0,
        help="Maximum pre-normalization weight for a rare action class",
    )
    parser.add_argument("--model-width", type=int, default=192)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--encoder-layers", type=int, default=3)
    parser.add_argument("--decoder-layers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--command-conditioning", action="store_true", help="Train with Command Schema v1 conditioning; requires non-neutral command labels")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    if args.early_stopping_patience < 1:
        raise ValueError("early-stopping-patience must be positive")
    if not 0.0 <= args.validation_ratio < 1.0:
        raise ValueError("validation-ratio must be in [0, 1)")
    if args.episode_gap_ticks < 1:
        raise ValueError("episode-gap-ticks must be positive")
    if args.action_class_weight_power < 0.0:
        raise ValueError("action-class-weight-power must be non-negative")
    if args.max_action_class_weight < 1.0:
        raise ValueError("max-action-class-weight must be at least 1")
    train(args)


if __name__ == "__main__":
    main()
