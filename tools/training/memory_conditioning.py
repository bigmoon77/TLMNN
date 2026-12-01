#!/usr/bin/env python3
"""Shared live/offline episodic-memory context construction for combat policies."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from episodic_memory import ObservationQueryEncoder, ObservationQueryTwoHeadEncoder


class EpisodicMemoryRuntime:
    """Loads one query encoder and its matching chronological memory bank."""

    def __init__(
        self,
        query_checkpoint_path: Path,
        memory_path: Path,
        schema_fingerprint: str,
        observation_size: int,
        device: torch.device,
    ) -> None:
        try:
            checkpoint = torch.load(
                query_checkpoint_path,
                map_location=device,
                weights_only=True,
            )
        except TypeError:
            checkpoint = torch.load(query_checkpoint_path, map_location=device)

        if int(checkpoint.get("format_version", 0)) < 2:
            raise ValueError("episodic query checkpoint format must be version 2 or newer")
        if str(checkpoint.get("schema_fingerprint")) != schema_fingerprint:
            raise ValueError("episodic query checkpoint schema fingerprint mismatch")
        if int(checkpoint["observation_size"]) != observation_size:
            raise ValueError("episodic query checkpoint observation size mismatch")

        with np.load(memory_path, allow_pickle=False) as memory:
            memory_fingerprint = str(np.asarray(memory["schema_fingerprint"]).item())
            if memory_fingerprint != schema_fingerprint:
                raise ValueError("episodic memory bank schema fingerprint mismatch")
            self.vectors = np.asarray(memory["vectors"], dtype=np.float32)
            self.maid_uuids = np.asarray(memory["maid_uuids"]).astype(str)
            self.game_times = np.asarray(memory["game_times"], dtype=np.int64)
            self.rewards = np.asarray(memory["rewards"], dtype=np.float32)
            sample_indices = np.asarray(memory["sample_indices"], dtype=np.int64)

        self.training_indices = np.asarray(
            checkpoint["training_indices"], dtype=np.int64
        )
        if not np.array_equal(sample_indices, self.training_indices):
            raise ValueError("episodic memory bank does not match query checkpoint training split")
        latent_size = int(checkpoint["latent_size"])
        if self.vectors.shape != (self.training_indices.size, latent_size):
            raise ValueError("episodic memory bank dimensions do not match query checkpoint")
        if any(
            values.shape != (self.vectors.shape[0],)
            for values in (self.maid_uuids, self.game_times, self.rewards)
        ):
            raise ValueError("episodic memory metadata arrays have incompatible dimensions")
        if not np.isfinite(self.vectors).all() or not np.isfinite(self.rewards).all():
            raise ValueError("episodic memory bank contains non-finite values")

        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.vectors = self.vectors / np.maximum(norms, 1.0e-8)
        encoder_type = (
            ObservationQueryTwoHeadEncoder
            if int(checkpoint.get("format_version", 0)) >= 4
            else ObservationQueryEncoder
        )
        self.encoder = encoder_type(
            observation_size=observation_size,
            latent_size=latent_size,
        ).to(device)
        self.encoder.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.encoder.eval()
        self.device = device
        self.observation_size = observation_size
        self.latent_size = latent_size
        self.mean = np.asarray(checkpoint["normalization_mean"], dtype=np.float32)
        self.std = np.asarray(checkpoint["normalization_std"], dtype=np.float32)
        if (
            self.mean.shape != (observation_size,)
            or self.std.shape != (observation_size,)
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.std).all()
            or np.any(self.std <= 0.0)
        ):
            raise ValueError("episodic query normalization metadata is invalid")

    @property
    def entry_count(self) -> int:
        return int(self.vectors.shape[0])

    def encode(self, states: np.ndarray) -> np.ndarray:
        values = np.asarray(states, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.observation_size:
            raise ValueError("episodic query observations have an incompatible shape")
        normalized = (values - self.mean) / self.std
        if not np.isfinite(normalized).all():
            raise ValueError("normalized episodic query contains non-finite values")
        with torch.inference_mode():
            tensor = torch.from_numpy(normalized).to(self.device)
            return self.encoder(tensor).cpu().numpy().astype(np.float32, copy=False)

    def retrieve(
        self,
        query_vector: np.ndarray,
        game_time: int,
        top_k: int = 5,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        query = np.asarray(query_vector, dtype=np.float32)
        if query.shape != (self.latent_size,):
            raise ValueError("episodic query vector has an incompatible latent size")
        norm = float(np.linalg.norm(query))
        context = np.zeros(self.latent_size, dtype=np.float32)
        if norm <= 1.0e-8 or self.entry_count == 0:
            return context, []

        similarities = self.vectors @ (query / norm)
        # Only use episodes completed before this observation. This prevents
        # future experiences and same-tick concurrent episodes from leaking in.
        similarities = similarities.copy()
        similarities[self.game_times >= int(game_time)] = -np.inf
        available = np.flatnonzero(np.isfinite(similarities))
        if available.size == 0:
            return context, []

        order = available[np.argsort(-similarities[available])[: min(top_k, available.size)]]
        selected_similarities = similarities[order]
        weights = np.exp((selected_similarities - selected_similarities.max()) / 0.1)
        weights /= max(float(weights.sum()), 1.0e-12)
        context = np.sum(self.vectors[order] * weights[:, None], axis=0)
        context_norm = float(np.linalg.norm(context))
        if context_norm > 1.0e-8:
            context = (context / context_norm).astype(np.float32)

        memories = [
            {
                "index": int(index),
                "similarity": float(similarities[index]),
                "maidUuid": str(self.maid_uuids[index]),
                "gameTime": int(self.game_times[index]),
                "reward": float(self.rewards[index]),
            }
            for index in order
        ]
        return context, memories


def compute_memory_features(
    states: np.ndarray,
    game_times: np.ndarray,
    runtime: EpisodicMemoryRuntime,
    batch_size: int = 256,
) -> np.ndarray:
    """Build leak-free historical memory contexts for an offline dataset."""
    values = np.asarray(states, dtype=np.float32)
    times = np.asarray(game_times, dtype=np.int64).reshape(-1)
    if values.ndim != 2 or values.shape[0] != times.size:
        raise ValueError("states and game_times must have matching sample counts")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    query_vectors: list[np.ndarray] = []
    for start in range(0, values.shape[0], batch_size):
        query_vectors.append(runtime.encode(values[start:start + batch_size]))
    encoded = np.concatenate(query_vectors, axis=0)
    features = np.zeros((values.shape[0], runtime.latent_size), dtype=np.float32)
    for index in range(values.shape[0]):
        features[index], _ = runtime.retrieve(encoded[index], int(times[index]))
    return features
