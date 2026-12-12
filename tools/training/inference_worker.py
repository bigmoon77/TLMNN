#!/usr/bin/env python3
"""Line-oriented JSON inference worker for the unified combat sequence policy.

The worker keeps one trained model resident and accepts one encoded observation
or a JSON array of observations per input line. Standard output is reserved for JSON responses; diagnostics go
to standard error so a Java process can safely use this as a protocol.
"""

from __future__ import annotations

import argparse
import hashlib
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
from command_schema import (
    COMMAND_SCHEMA_VERSION,
    CommandSchemaError,
    encode_command,
    neutral_command,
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

        try:
            checkpoint_version = resolve_checkpoint_version(checkpoint)
            checkpoint, self.checkpoint_upgraded = (
                upgrade_checkpoint_for_recent_history(checkpoint)
            )
        except (CheckpointMetadataError, ValueError) as exception:
            raise InferenceError(
                f"checkpoint compatibility resolution failed: {exception}"
            ) from exception

        self.model_config = checkpoint["model_config"]
        self.command_conditioning_enabled = bool(
            self.model_config.get("command_conditioning_enabled", False)
        )
        if self.command_conditioning_enabled and checkpoint.get("command_schema_version") != COMMAND_SCHEMA_VERSION:
            raise InferenceError("command-conditioned checkpoint has an unsupported command schema version")
        self.schema_version = checkpoint_version.feature_schema_version
        self.categorical_schema_version = checkpoint_version.categorical_schema_version
        self.schema_fingerprint = checkpoint_version.schema_fingerprint
        self.model_format_version = checkpoint_version.model_format_version
        self.checkpoint_metadata_source = checkpoint_version.metadata_source
        self.entity_vocabulary = self._make_vocabulary(
            checkpoint["entity_type_vocabulary"]
        )
        self.terrain_vocabulary = self._make_vocabulary(
            checkpoint["terrain_block_vocabulary"]
        )
        self.equipment_vocabulary = self._make_vocabulary(
            checkpoint["equipment_vocabulary"]
        )

        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        self.model = UnifiedCombatPolicy(**self.model_config)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.diagnostic_batch_count = 0
        self.episodic_memory_runtime: EpisodicMemoryRuntime | None = None
        if (episodic_query_checkpoint_path is None) != (episodic_memory_path is None):
            raise InferenceError(
                "episodic query checkpoint and memory bank must be configured together"
            )
        if (
            episodic_query_checkpoint_path is not None
            and episodic_memory_path is not None
        ):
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
            raise InferenceError(
                f"could not load episodic memory: {exception}"
            ) from exception

        expected_memory_size = int(self.model_config.get("memory_size", 0))
        if (
            expected_memory_size > 0
            and expected_memory_size != self.episodic_memory_runtime.latent_size
        ):
            raise InferenceError(
                "policy episodic-memory size does not match query encoder latent size"
            )

    @staticmethod
    def _make_vocabulary(values: list[str]) -> dict[str, int]:
        vocabulary = {value: index for index, value in enumerate(values)}
        if not values or values[0] != "<padding>" or len(vocabulary) != len(values):
            raise InferenceError(
                "checkpoint vocabulary must be unique and start with <padding>"
            )
        return vocabulary

    def predict(self, observation: dict[str, Any]) -> dict[str, Any]:
        return self.predict_batch([observation])[0]

    def predict_batch(self, observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        started = time.perf_counter()
        if not isinstance(observations, list) or not observations:
            raise InferenceError("batch request must contain at least one observation")
        states = []
        entities = []
        terrains = []
        items = []
        counts = []
        histories = []
        command_ids = []
        command_values = []
        stochastic = []
        noises = []
        game_times = []
        slots_count = int(self.model_config["inventory_slot_count"])
        for obs in observations:
            if not isinstance(obs, dict):
                raise InferenceError("each batch observation must be a JSON object")
            if obs.get("schemaVersion") != self.schema_version:
                raise InferenceError("numeric schema version mismatch")
            if obs.get("categoricalSchemaVersion") != self.categorical_schema_version:
                raise InferenceError("categorical schema version mismatch")
            if obs.get("schemaFingerprint") != self.schema_fingerprint:
                raise InferenceError("schema fingerprint mismatch")
            values = obs.get("values")
            if (
                not isinstance(values, list)
                or len(values) != self.model_config["input_size"]
            ):
                raise InferenceError(
                    "numeric values length does not match checkpoint input_size"
                )
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
                for v in values
            ):
                raise InferenceError("numeric values must all be finite numbers")
            states.append(np.asarray(values, dtype=np.float32))
            raw_command = obs.get("command", neutral_command())
            try:
                encoded_command, encoded_values = encode_command(raw_command)
            except CommandSchemaError as exception:
                raise InferenceError(f"invalid command: {exception}") from exception
            if not self.command_conditioning_enabled and raw_command != neutral_command():
                raise InferenceError("non-neutral command requires a command-conditioned checkpoint")
            command_ids.append(encoded_command)
            command_values.append(encoded_values)
            entity_ids = self._string_list(obs, "entityTypeIds", MAX_ENTITY_TARGETS)
            if len(entity_ids) > MAX_ENTITY_TARGETS:
                raise InferenceError(
                    "entityTypeIds exceeds the model target slot count"
                )
            entity = np.zeros(MAX_ENTITY_TARGETS, dtype=np.int64)
            for i, v in enumerate(entity_ids):
                entity[i] = self.entity_vocabulary.get(v, 0)
            entities.append(entity)
            terrain_fields = (
                "terrainGroundBlockIds",
                "terrainFeetBlockIds",
                "terrainHeadBlockIds",
            )
            terrain_arrays = [
                self._string_list(obs, f, GRID_WIDTH * GRID_WIDTH)
                for f in terrain_fields
            ]
            if any(len(v) != GRID_WIDTH * GRID_WIDTH for v in terrain_arrays):
                raise InferenceError(
                    "each terrain block array must contain exactly 289 identifiers"
                )
            terrain = np.zeros((GRID_WIDTH * GRID_WIDTH, 3), dtype=np.int64)
            for layer, block_ids in enumerate(terrain_arrays):
                for cell, block_id in enumerate(block_ids):
                    terrain[cell, layer] = self.terrain_vocabulary.get(block_id, 0)
            terrains.append(terrain)
            inv_slots = obs.get("inventorySlots")
            inv_ids = obs.get("inventoryItemIds")
            inv_counts = obs.get("inventoryCounts")
            if not all(isinstance(v, list) for v in (inv_slots, inv_ids, inv_counts)):
                raise InferenceError("inventory categorical fields must be arrays")
            if not (len(inv_slots) == len(inv_ids) == len(inv_counts)):
                raise InferenceError(
                    "inventory categorical arrays must have equal lengths"
                )
            item = np.zeros(slots_count, dtype=np.int64)
            count = np.zeros(slots_count, dtype=np.float32)
            seen = set()
            for slot, item_id, n in zip(inv_slots, inv_ids, inv_counts):
                if isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
                    raise InferenceError(
                        "inventory slot indices must be non-negative integers"
                    )
                if slot >= slots_count:
                    raise InferenceError(
                        f"inventory slot {slot} is outside checkpoint slot count {slots_count}"
                    )
                if slot in seen:
                    raise InferenceError(f"duplicate inventory slot {slot}")
                if not isinstance(item_id, str) or not item_id:
                    raise InferenceError(
                        "inventory item identifiers must be non-empty strings"
                    )
                if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                    raise InferenceError(
                        "inventory counts must be non-negative integers"
                    )
                seen.add(slot)
                item[slot] = self.equipment_vocabulary.get(item_id, 0)
                count[slot] = float(n)
            items.append(item)
            counts.append(count)
            noise = obs.get("noiseScale", 0.0)
            if (
                isinstance(noise, bool)
                or not isinstance(noise, (int, float))
                or not math.isfinite(float(noise))
                or float(noise) < 0
            ):
                raise InferenceError("noiseScale must be a finite non-negative number")
            noises.append(float(noise))
            stochastic.append(obs.get("stochastic", False) is True)
            raw = obs.get("recentSequenceHistory", [])
            if not isinstance(raw, list) or len(raw) > RECENT_SEQUENCE_HISTORY_SIZE:
                raise InferenceError(
                    "recentSequenceHistory must contain at most 30 sequence summaries"
                )
            history = np.zeros(
                (RECENT_SEQUENCE_HISTORY_SIZE, RECENT_SEQUENCE_HISTORY_FEATURE_SIZE),
                dtype=np.float32,
            )
            for i, row in enumerate(raw):
                if (
                    not isinstance(row, list)
                    or len(row) != RECENT_SEQUENCE_HISTORY_FEATURE_SIZE
                ):
                    raise InferenceError(
                        "each recent sequence summary must contain exactly 16 features"
                    )
                if any(
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not math.isfinite(float(v))
                    for v in row
                ):
                    raise InferenceError(
                        "recent sequence history features must be finite numbers"
                    )
                history[-len(raw) + i] = np.asarray(row, dtype=np.float32)
            histories.append(history)
            if self.episodic_memory_runtime is not None:
                game_time = obs.get("gameTime")
                if isinstance(game_time, bool) or not isinstance(game_time, int):
                    raise InferenceError(
                        "gameTime must be an integer when episodic memory is enabled"
                    )
                game_times.append(game_time)

        state_t = torch.from_numpy(np.stack(states)).to(self.device)
        entity_t = torch.from_numpy(np.stack(entities)).to(self.device)
        terrain_t = torch.from_numpy(np.stack(terrains)).to(self.device)
        item_t = torch.from_numpy(np.stack(items)).to(self.device)
        count_t = torch.from_numpy(np.stack(counts)).to(self.device)
        history_t = torch.from_numpy(np.stack(histories)).to(self.device)
        command_ids_t = torch.from_numpy(np.asarray(command_ids, dtype=np.int64)).to(self.device)
        command_values_t = torch.from_numpy(np.asarray(command_values, dtype=np.float32)).to(self.device)
        prep_ms = (time.perf_counter() - started) * 1000.0

        memory_started = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        inference_started = time.perf_counter()
        retrieved = [[] for _ in observations]
        memory_rows = []
        if self.episodic_memory_runtime is not None:
            query_vectors = self.episodic_memory_runtime.encode(np.stack(states))
            for i, q in enumerate(query_vectors):
                context, found = self.episodic_memory_runtime.retrieve(
                    q, game_times[i], top_k=5
                )
                memory_rows.append(context)
                retrieved[i] = found
        memory_t = (
            torch.from_numpy(np.stack(memory_rows)).to(self.device)
            if memory_rows and int(self.model_config.get("memory_size", 0)) > 0
            else None
        )
        memory_ms = (time.perf_counter() - memory_started) * 1000.0
        policy_started = time.perf_counter()
        with torch.inference_mode():
            actions = self.model.generate(
                state_t,
                entity_t,
                terrain_t,
                item_t,
                count_t,
                stochastic=torch.tensor(
                    stochastic, dtype=torch.bool, device=self.device
                ),
                episodic_memory=memory_t,
                noise_scale=torch.tensor(
                    noises, dtype=torch.float32, device=self.device
                ),
                recent_history=(
                    history_t
                    if int(self.model_config.get("recent_history_feature_size", 0)) > 0
                    else None
                ),
                command_ids=command_ids_t if self.command_conditioning_enabled else None,
                command_values=command_values_t if self.command_conditioning_enabled else None,
            )
        if len(observations) == 1 and actions and isinstance(actions[0], dict):
            actions = [actions]
        generation_diagnostics = self.model.last_generation_diagnostics
        self.diagnostic_batch_count += 1
        if self.diagnostic_batch_count % 10 == 0:
            action_counts: dict[str, int] = {}
            diagnostic_steps = [
                step
                for sequence in generation_diagnostics
                for step in sequence
            ]
            for step in diagnostic_steps:
                action_type_id = str(step["actionTypeId"])
                action_counts[action_type_id] = action_counts.get(action_type_id, 0) + 1
            diagnostic_summary = {
                "batch": self.diagnostic_batch_count,
                "batchSize": len(observations),
                "stochastic": stochastic,
                "noiseScale": noises,
                "actionTypeCounts": action_counts,
                "hostileTargetSteps": sum(
                    1 for step in diagnostic_steps if step["validTargetCount"] > 0
                ),
                "endSequenceMaskedSteps": sum(
                    int(step["endSequenceMasked"]) for step in diagnostic_steps
                ),
                "waitMaskedSteps": sum(
                    int(step.get("waitMasked", 0)) for step in diagnostic_steps
                ),
                "meanActionTypeEntropy": (
                    sum(step["actionTypeEntropy"] for step in diagnostic_steps)
                    / len(diagnostic_steps)
                    if diagnostic_steps else 0.0
                ),
                "meanActionTypeTopProbability": (
                    sum(step["actionTypeTopProbability"] for step in diagnostic_steps)
                    / len(diagnostic_steps)
                    if diagnostic_steps else 0.0
                ),
                "meanSelectedActionTypeProbability": (
                    sum(step["selectedActionTypeProbability"] for step in diagnostic_steps)
                    / len(diagnostic_steps)
                    if diagnostic_steps else 0.0
                ),
                "meanConditionalEntropy": (
                    sum(
                        step["conditionalEntropy"]
                        for step in diagnostic_steps
                        if "conditionalEntropy" in step
                    )
                    / sum(1 for step in diagnostic_steps if "conditionalEntropy" in step)
                    if any("conditionalEntropy" in step for step in diagnostic_steps)
                    else 0.0
                ),
                "meanConditionalTopProbability": (
                    sum(
                        step["conditionalTopProbability"]
                        for step in diagnostic_steps
                        if "conditionalTopProbability" in step
                    )
                    / sum(1 for step in diagnostic_steps if "conditionalTopProbability" in step)
                    if any("conditionalTopProbability" in step for step in diagnostic_steps)
                    else 0.0
                ),
            }
            print(
                "policy_action_diagnostics "
                + json.dumps(diagnostic_summary, separators=(",", ":")),
                file=sys.stderr,
                flush=True,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        policy_ms = (time.perf_counter() - policy_started) * 1000.0
        inference_ms = (time.perf_counter() - inference_started) * 1000.0
        total_ms = (time.perf_counter() - started) * 1000.0
        return [
            {
                "ok": True,
                "schemaVersion": self.schema_version,
                "schemaFingerprint": self.schema_fingerprint,
                "inferenceTimeMs": inference_ms,
                "preparationTimeMs": prep_ms,
                "memoryRetrievalTimeMs": memory_ms,
                "policyGenerateTimeMs": policy_ms,
                "predictTotalTimeMs": total_ms,
                "batchSize": len(observations),
                "actions": sequence,
                "generationDiagnostics": generation_diagnostics[i],
                "memories": retrieved[i],
            }
            for i, sequence in enumerate(actions)
        ]

    @staticmethod
    def _string_list(
        observation: dict[str, Any],
        field: str,
        expected_maximum: int,
    ) -> list[str]:
        values = observation.get(field)
        if not isinstance(values, list) or len(values) > expected_maximum:
            raise InferenceError(
                f"{field} must be an array with at most {expected_maximum} entries"
            )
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

    checkpoint_digest = hashlib.sha256()
    with args.checkpoint.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            checkpoint_digest.update(chunk)
    print(
        "policy_checkpoint_loaded "
        + json.dumps(
            {
                "path": str(args.checkpoint.resolve()),
                "sha256": checkpoint_digest.hexdigest(),
                "schemaVersion": inference.schema_version,
                "schemaFingerprint": inference.schema_fingerprint,
                "device": str(inference.device),
            },
            separators=(",", ":"),
        ),
        file=sys.stderr,
        flush=True,
    )
    print(
        json.dumps(
            {
                "ready": True,
                "schemaVersion": inference.schema_version,
                "schemaFingerprint": inference.schema_fingerprint,
                "modelFormatVersion": inference.model_format_version,
                "checkpointMetadataSource": inference.checkpoint_metadata_source,
                "device": str(inference.device),
                "episodicMemoryEnabled": inference.episodic_memory_runtime is not None,
                "episodicMemoryConditioningEnabled": int(
                    inference.model_config.get("memory_size", 0)
                )
                > 0,
                "recentSequenceHistoryEnabled": int(
                    inference.model_config.get("recent_history_feature_size", 0)
                )
                > 0,
                "recentSequenceHistoryCheckpointUpgraded": inference.checkpoint_upgraded,
                "episodicMemoryEntries": (
                    inference.episodic_memory_runtime.entry_count
                    if inference.episodic_memory_runtime is not None
                    else 0
                ),
            }
        ),
        flush=True,
    )

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request_parse_started = time.perf_counter()
            request = json.loads(line)
            request_parse_time_ms = (
                time.perf_counter() - request_parse_started
            ) * 1000.0
            if isinstance(request, list):
                response = inference.predict_batch(request)
                for item in response:
                    item["requestParseMs"] = request_parse_time_ms
            else:
                response = inference.predict(request)
                response["requestParseMs"] = request_parse_time_ms
        except Exception as exception:
            response = {"ok": False, "error": str(exception)}
        print(
            json.dumps(response, ensure_ascii=False, separators=(",", ":")), flush=True
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
