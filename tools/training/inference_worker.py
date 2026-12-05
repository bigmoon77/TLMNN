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

from checkpoint_metadata import CheckpointMetadataError, resolve_checkpoint_version
from checkpoint_upgrade import upgrade_checkpoint_for_recent_history
from unified_combat_policy import (
    GRID_WIDTH,
    MAX_ENTITY_TARGETS,
    UnifiedCombatPolicy,
    RECENT_SEQUENCE_HISTORY_SIZE,
    RECENT_SEQUENCE_HISTORY_FEATURE_SIZE,
)
from memory_conditioning import EpisodicMemoryRuntime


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

        try:
            checkpoint_version = resolve_checkpoint_version(checkpoint)
            checkpoint, self.checkpoint_upgraded = upgrade_checkpoint_for_recent_history(checkpoint)
        except (CheckpointMetadataError, ValueError) as exception:
            raise InferenceError(f"checkpoint compatibility resolution failed: {exception}") from exception

        self.model_config = checkpoint["model_config"]
        self.schema_version = checkpoint_version.feature_schema_version
        self.categorical_schema_version = checkpoint_version.categorical_schema_version
        self.schema_fingerprint = checkpoint_version.schema_fingerprint
        self.model_format_version = checkpoint_version.model_format_version
        self.checkpoint_metadata_source = checkpoint_version.metadata_source
        self.entity_vocabulary = self._make_vocabulary(checkpoint["entity_type_vocabulary"])
        self.terrain_vocabulary = self._make_vocabulary(checkpoint["terrain_block_vocabulary"])
        self.equipment_vocabulary = self._make_vocabulary(checkpoint["equipment_vocabulary"])

        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        self.model = UnifiedCombatPolicy(**self.model_config)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.episodic_memory_runtime: EpisodicMemoryRuntime | None = None
        if (episodic_query_checkpoint_path is None) != (episodic_memory_path is None):
            raise InferenceError(
                "episodic query checkpoint and memory bank must be configured together"
            )
        if episodic_query_checkpoint_path is not None and episodic_memory_path is not None:
            self._load_episodic_memory(
                episodic_query_checkpoint_path,
                episodic_memory_path,
            )
        if (
            int(self.model_config.get("memory_size", 0)) > 0
            and self.episodic_memory_runtime is None
        ):
            raise InferenceError(
                "memory-conditioned policy requires episodic query checkpoint and memory bank"
            )

    def _load_episodic_memory(
        self,
        query_checkpoint_path: Path,
        memory_path: Path,
    ) -> None:
        try:
            self.episodic_memory_runtime = EpisodicMemoryRuntime(
                query_checkpoint_path,
                memory_path,
                self.schema_fingerprint,
                int(self.model_config["input_size"]),
                self.device,
            )
        except (OSError, ValueError, KeyError, RuntimeError) as exception:
            raise InferenceError(f"could not load episodic memory: {exception}") from exception

        expected_memory_size = int(self.model_config.get("memory_size", 0))
        if expected_memory_size > 0 and expected_memory_size != self.episodic_memory_runtime.latent_size:
            raise InferenceError(
                "policy episodic-memory size does not match query encoder latent size"
            )

    @staticmethod
    def _make_vocabulary(values: list[str]) -> dict[str, int]:
        vocabulary = {value: index for index, value in enumerate(values)}
        if not values or values[0] != "<padding>" or len(vocabulary) != len(values):
            raise InferenceError("checkpoint vocabulary must be unique and start with <padding>")
        return vocabulary

    def predict(self, observation: dict[str, Any]) -> dict[str, Any]:
        predict_started = time.perf_counter()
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
        preparation_time_ms = (time.perf_counter() - predict_started) * 1000.0

        memory_started = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        inference_started = time.perf_counter()
        retrieved_memories: list[dict[str, Any]] = []
        memory_context_tensor: torch.Tensor | None = None
        if self.episodic_memory_runtime is not None:
            game_time = observation.get("gameTime")
            if isinstance(game_time, bool) or not isinstance(game_time, int):
                raise InferenceError("gameTime must be an integer when episodic memory is enabled")
            query_vector = self.episodic_memory_runtime.encode(
                np.asarray(values, dtype=np.float32)[None, :]
            )[0]
            memory_context, retrieved_memories = self.episodic_memory_runtime.retrieve(
                query_vector,
                game_time,
                top_k=5,
            )
            if int(self.model_config.get("memory_size", 0)) > 0:
                memory_context_tensor = torch.from_numpy(
                    memory_context[None, :]
                ).to(self.device)

        noise_scale_value = observation.get("noiseScale", 0.0)
        if (
            isinstance(noise_scale_value, bool)
            or not isinstance(noise_scale_value, (int, float))
            or not math.isfinite(float(noise_scale_value))
            or float(noise_scale_value) < 0.0
        ):
            raise InferenceError("noiseScale must be a finite non-negative number")
        noise_scale = float(noise_scale_value)
        raw_history = observation.get("recentSequenceHistory", [])
        if not isinstance(raw_history, list) or len(raw_history) > RECENT_SEQUENCE_HISTORY_SIZE:
            raise InferenceError("recentSequenceHistory must contain at most 30 sequence summaries")
        history_array = np.zeros(
            (RECENT_SEQUENCE_HISTORY_SIZE, RECENT_SEQUENCE_HISTORY_FEATURE_SIZE),
            dtype=np.float32,
        )
        for history_index, summary in enumerate(raw_history):
            if not isinstance(summary, list) or len(summary) != RECENT_SEQUENCE_HISTORY_FEATURE_SIZE:
                raise InferenceError("each recent sequence summary must contain exactly 16 features")
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in summary
            ):
                raise InferenceError("recent sequence history features must be finite numbers")
            history_array[-len(raw_history) + history_index] = np.asarray(summary, dtype=np.float32)
        history_tensor = torch.from_numpy(history_array[None, :, :]).to(self.device)
        memory_retrieval_time_ms = (time.perf_counter() - memory_started) * 1000.0

        policy_started = time.perf_counter()
        with torch.inference_mode():
            actions = self.model.generate(
                states_tensor,
                entity_tensor,
                terrain_tensor,
                item_tensor,
                count_tensor,
                stochastic=observation.get("stochastic", False) is True,
                episodic_memory=memory_context_tensor,
                noise_scale=noise_scale,
                recent_history=history_tensor if int(self.model_config.get("recent_history_feature_size", 0)) > 0 else None,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        policy_generate_time_ms = (time.perf_counter() - policy_started) * 1000.0
        inference_time_ms = (time.perf_counter() - inference_started) * 1000.0
        predict_total_time_ms = (time.perf_counter() - predict_started) * 1000.0
        return {
            "ok": True,
            "schemaVersion": self.schema_version,
            "schemaFingerprint": self.schema_fingerprint,
            "inferenceTimeMs": inference_time_ms,
            "preparationTimeMs": preparation_time_ms,
            "memoryRetrievalTimeMs": memory_retrieval_time_ms,
            "policyGenerateTimeMs": policy_generate_time_ms,
            "predictTotalTimeMs": predict_total_time_ms,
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
        "modelFormatVersion": inference.model_format_version,
        "checkpointMetadataSource": inference.checkpoint_metadata_source,
        "device": str(inference.device),
        "episodicMemoryEnabled": inference.episodic_memory_runtime is not None,
        "episodicMemoryConditioningEnabled": int(inference.model_config.get("memory_size", 0)) > 0,
        "recentSequenceHistoryEnabled": int(inference.model_config.get("recent_history_feature_size", 0)) > 0,
        "recentSequenceHistoryCheckpointUpgraded": inference.checkpoint_upgraded,
        "episodicMemoryEntries": (
            inference.episodic_memory_runtime.entry_count
            if inference.episodic_memory_runtime is not None else 0
        ),
    }), flush=True)

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request_parse_started = time.perf_counter()
            request = json.loads(line)
            request_parse_time_ms = (time.perf_counter() - request_parse_started) * 1000.0
            response = inference.predict(request)
            response["requestParseMs"] = request_parse_time_ms
        except Exception as exception:
            response = {"ok": False, "error": str(exception)}
        print(json.dumps(response, ensure_ascii=False, separators=(",", ":")), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
