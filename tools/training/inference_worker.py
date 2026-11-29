#!/usr/bin/env python3
"""Line-oriented JSON inference worker for the unified combat sequence policy.

The worker keeps one trained model resident and accepts one encoded observation
per input line. Standard output is reserved for JSON responses; diagnostics go
to standard error so a Java process can safely use this as a protocol.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from unified_combat_policy import (
    GRID_WIDTH,
    MAX_ENTITY_TARGETS,
    UnifiedCombatPolicy,
)
from episodic_memory import (
    EpisodicMemoryIndex, ObservationQueryEncoder, ObservationQueryTwoHeadEncoder,
)


class InferenceError(ValueError):
    """Raised when an observation is incompatible with the loaded checkpoint."""


class UnifiedPolicyInference:
    def __init__(
        self,
        checkpoint_path: Path,
        device_name: str = "auto",
        episodic_query_checkpoint_path: Path | None = None,
        episodic_memory_path: Path | None = None,
    ) -> None:
        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")

        self.model_config = checkpoint["model_config"]
        self.schema_version = int(checkpoint["schema_version"])
        self.categorical_schema_version = int(checkpoint["categorical_schema_version"])
        self.schema_fingerprint = str(checkpoint["schema_fingerprint"])
        self.entity_vocabulary = self._make_vocabulary(checkpoint["entity_type_vocabulary"])
        self.terrain_vocabulary = self._make_vocabulary(checkpoint["terrain_block_vocabulary"])
        self.equipment_vocabulary = self._make_vocabulary(checkpoint["equipment_vocabulary"])

        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        self.model = UnifiedCombatPolicy(**self.model_config)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.episodic_query_encoder: ObservationQueryEncoder | ObservationQueryTwoHeadEncoder | None = None
        self.episodic_query_mean: np.ndarray | None = None
        self.episodic_query_std: np.ndarray | None = None
        self.episodic_memory: EpisodicMemoryIndex | None = None
        if (episodic_query_checkpoint_path is None) != (episodic_memory_path is None):
            raise InferenceError(
                "episodic query checkpoint and memory bank must be configured together"
            )
        if episodic_query_checkpoint_path is not None and episodic_memory_path is not None:
            self._load_episodic_memory(
                episodic_query_checkpoint_path,
                episodic_memory_path,
            )

    def _load_episodic_memory(
        self,
        query_checkpoint_path: Path,
        memory_path: Path,
    ) -> None:
        query_checkpoint = torch.load(
            query_checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        if int(query_checkpoint.get("format_version", 0)) < 2:
            raise InferenceError("episodic query encoder must use reward-aware format version 2")
        if query_checkpoint.get("schema_fingerprint") != self.schema_fingerprint:
            raise InferenceError("episodic query encoder schema fingerprint mismatch")
        observation_size = int(query_checkpoint["observation_size"])
        if observation_size != int(self.model_config["input_size"]):
            raise InferenceError("episodic query encoder observation size mismatch")
        with np.load(memory_path, allow_pickle=False) as memory:
            memory_fingerprint = str(np.asarray(memory["schema_fingerprint"]).item())
            if memory_fingerprint != self.schema_fingerprint:
                raise InferenceError("episodic memory bank schema fingerprint mismatch")
            vectors = memory["vectors"].astype(np.float32)
            maid_uuids = memory["maid_uuids"].astype(str)
            game_times = memory["game_times"].astype(np.int64)
            rewards = memory["rewards"].astype(np.float32)
            sample_indices = memory["sample_indices"].astype(np.int64)
        training_indices = np.asarray(
            query_checkpoint["training_indices"], dtype=np.int64
        )
        if not np.array_equal(sample_indices, training_indices):
            raise InferenceError("episodic memory bank does not match query encoder training split")
        if vectors.shape != (training_indices.size, int(query_checkpoint["latent_size"])):
            raise InferenceError("episodic memory bank dimensions do not match query encoder")
        query_encoder_class = (
            ObservationQueryTwoHeadEncoder
            if int(query_checkpoint.get("format_version", 0)) >= 4
            else ObservationQueryEncoder
        )
        query_encoder = query_encoder_class(
            observation_size=observation_size,
            latent_size=int(query_checkpoint["latent_size"]),
        ).to(self.device)
        query_encoder.load_state_dict(query_checkpoint["model_state_dict"], strict=True)
        query_encoder.eval()
        self.episodic_query_encoder = query_encoder
        self.episodic_query_mean = np.asarray(
            query_checkpoint["normalization_mean"], dtype=np.float32
        )
        self.episodic_query_std = np.asarray(
            query_checkpoint["normalization_std"], dtype=np.float32
        )
        if (
            self.episodic_query_mean.shape != (observation_size,)
            or self.episodic_query_std.shape != (observation_size,)
            or not np.isfinite(self.episodic_query_mean).all()
            or not np.isfinite(self.episodic_query_std).all()
            or np.any(self.episodic_query_std <= 0.0)
        ):
            raise InferenceError("episodic query encoder normalization metadata is invalid")
        self.episodic_memory = EpisodicMemoryIndex(
            vectors,
            maid_uuids,
            game_times,
            rewards,
        )

    @staticmethod
    def _make_vocabulary(values: list[str]) -> dict[str, int]:
        vocabulary = {value: index for index, value in enumerate(values)}
        if not values or values[0] != "<padding>" or len(vocabulary) != len(values):
            raise InferenceError("checkpoint vocabulary must be unique and start with <padding>")
        return vocabulary

    def predict(self, observation: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(observation, dict):
            raise InferenceError("request must be a JSON object")
        if observation.get("schemaVersion") != self.schema_version:
            raise InferenceError("numeric schema version mismatch")
        if observation.get("categoricalSchemaVersion") != self.categorical_schema_version:
            raise InferenceError("categorical schema version mismatch")
        if observation.get("schemaFingerprint") != self.schema_fingerprint:
            raise InferenceError("schema fingerprint mismatch")

        values = observation.get("values")
        if not isinstance(values, list) or len(values) != self.model_config["input_size"]:
            raise InferenceError("numeric values length does not match checkpoint input_size")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in values
        ):
            raise InferenceError("numeric values must all be finite numbers")

        entity_ids = self._string_list(observation, "entityTypeIds", MAX_ENTITY_TARGETS)
        if len(entity_ids) > MAX_ENTITY_TARGETS:
            raise InferenceError("entityTypeIds exceeds the model target slot count")
        entity_indices = np.zeros(MAX_ENTITY_TARGETS, dtype=np.int64)
        for index, entity_id in enumerate(entity_ids):
            entity_indices[index] = self.entity_vocabulary.get(entity_id, 0)

        terrain_fields = (
            "terrainGroundBlockIds",
            "terrainFeetBlockIds",
            "terrainHeadBlockIds",
        )
        terrain_arrays = [
            self._string_list(observation, field, GRID_WIDTH * GRID_WIDTH)
            for field in terrain_fields
        ]
        if any(len(items) != GRID_WIDTH * GRID_WIDTH for items in terrain_arrays):
            raise InferenceError("each terrain block array must contain exactly 289 identifiers")
        terrain_indices = np.zeros((GRID_WIDTH * GRID_WIDTH, 3), dtype=np.int64)
        for layer_index, block_ids in enumerate(terrain_arrays):
            for cell_index, block_id in enumerate(block_ids):
                terrain_indices[cell_index, layer_index] = self.terrain_vocabulary.get(block_id, 0)

        inventory_slots = observation.get("inventorySlots")
        inventory_ids = observation.get("inventoryItemIds")
        inventory_counts = observation.get("inventoryCounts")
        if not all(isinstance(items, list) for items in (
            inventory_slots, inventory_ids, inventory_counts
        )):
            raise InferenceError("inventory categorical fields must be arrays")
        if not (len(inventory_slots) == len(inventory_ids) == len(inventory_counts)):
            raise InferenceError("inventory categorical arrays must have equal lengths")

        slot_count = int(self.model_config["inventory_slot_count"])
        item_indices = np.zeros(slot_count, dtype=np.int64)
        item_counts = np.zeros(slot_count, dtype=np.float32)
        seen_slots: set[int] = set()
        for slot, item_id, count in zip(inventory_slots, inventory_ids, inventory_counts):
            if isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
                raise InferenceError("inventory slot indices must be non-negative integers")
            if slot >= slot_count:
                raise InferenceError(
                    f"inventory slot {slot} is outside checkpoint slot count {slot_count}"
                )
            if slot in seen_slots:
                raise InferenceError(f"duplicate inventory slot {slot}")
            if not isinstance(item_id, str) or not item_id:
                raise InferenceError("inventory item identifiers must be non-empty strings")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise InferenceError("inventory counts must be non-negative integers")
            seen_slots.add(slot)
            item_indices[slot] = self.equipment_vocabulary.get(item_id, 0)
            item_counts[slot] = float(count)

        states_tensor = torch.tensor(
            np.asarray(values, dtype=np.float32)[None, :],
            dtype=torch.float32,
            device=self.device,
        )
        entity_tensor = torch.from_numpy(entity_indices[None, :]).to(self.device)
        terrain_tensor = torch.from_numpy(terrain_indices[None, :, :]).to(self.device)
        item_tensor = torch.from_numpy(item_indices[None, :]).to(self.device)
        count_tensor = torch.from_numpy(item_counts[None, :]).to(self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        inference_started = time.perf_counter()
        with torch.inference_mode():
            actions = self.model.generate(
                states_tensor,
                entity_tensor,
                terrain_tensor,
                item_tensor,
                count_tensor,
                stochastic=observation.get("stochastic", False) is True,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        retrieved_memories: list[dict[str, Any]] = []
        if (
            self.episodic_query_encoder is not None
            and self.episodic_query_mean is not None
            and self.episodic_query_std is not None
            and self.episodic_memory is not None
        ):
            current_state = np.asarray(values, dtype=np.float32)
            normalized_state = (
                current_state - self.episodic_query_mean
            ) / self.episodic_query_std
            if not np.isfinite(normalized_state).all():
                raise InferenceError("normalized episodic query contains non-finite values")
            query_tensor = torch.from_numpy(normalized_state[None, :]).to(self.device)
            with torch.inference_mode():
                query_vector = self.episodic_query_encoder(query_tensor)[0].cpu().numpy()
            retrieved_memories = [
                {
                    "index": item.index,
                    "similarity": item.similarity,
                    "maidUuid": item.maid_uuid,
                    "gameTime": item.game_time,
                    "reward": item.reward,
                }
                for item in self.episodic_memory.query(query_vector, top_k=5)
            ]
        inference_time_ms = (time.perf_counter() - inference_started) * 1000.0
        return {
            "ok": True,
            "schemaVersion": self.schema_version,
            "schemaFingerprint": self.schema_fingerprint,
            "inferenceTimeMs": inference_time_ms,
            "actions": actions,
            "memories": retrieved_memories,
        }

    @staticmethod
    def _string_list(
        observation: dict[str, Any],
        field: str,
        expected_maximum: int,
    ) -> list[str]:
        values = observation.get(field)
        if not isinstance(values, list) or len(values) > expected_maximum:
            raise InferenceError(f"{field} must be an array with at most {expected_maximum} entries")
        if not all(isinstance(value, str) and value for value in values):
            raise InferenceError(f"{field} must contain non-empty strings")
        return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--episodic-query-checkpoint", type=Path)
    parser.add_argument("--episodic-memory", type=Path)
    args = parser.parse_args()

    try:
        inference = UnifiedPolicyInference(
            args.checkpoint,
            args.device,
            args.episodic_query_checkpoint,
            args.episodic_memory,
        )
    except Exception as exception:
        print(json.dumps({"ok": False, "error": str(exception)}), flush=True)
        return 1

    print(json.dumps({
        "ready": True,
        "schemaVersion": inference.schema_version,
        "schemaFingerprint": inference.schema_fingerprint,
        "device": str(inference.device),
        "episodicMemoryEnabled": inference.episodic_memory is not None,
        "episodicMemoryEntries": (
            int(inference.episodic_memory.vectors.shape[0])
            if inference.episodic_memory is not None else 0
        ),
    }), flush=True)

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            response = inference.predict(request)
        except Exception as exception:
            response = {"ok": False, "error": str(exception)}
        print(json.dumps(response, ensure_ascii=False, separators=(",", ":")), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
