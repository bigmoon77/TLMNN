#!/usr/bin/env python3
"""Small trainable episodic memory for unified combat experience sequences.

This is an auxiliary memory prototype. It never replaces the exact replay dataset
used by reinforcement learning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

MAX_STEPS = 32
ACTION_TYPE_COUNT = 4
ACTION_FEATURES = 9


def build_episode_descriptors(dataset: Any) -> np.ndarray:
    """Build one fixed-width descriptor from each complete combat sequence."""
    states = np.asarray(dataset["states"], dtype=np.float32)
    next_states = np.asarray(dataset["next_states"], dtype=np.float32)
    action_types = np.asarray(dataset["action_types"], dtype=np.int64)
    move_x = np.asarray(dataset["move_grid_x"], dtype=np.float32)
    move_z = np.asarray(dataset["move_grid_z"], dtype=np.float32)
    targets = np.asarray(dataset["target_indices"], dtype=np.float32)
    waits = np.asarray(dataset["wait_ticks"], dtype=np.float32)
    action_mask = np.asarray(dataset["action_mask"], dtype=np.float32)
    rewards = np.asarray(dataset["rewards"], dtype=np.float32).reshape(-1, 1)
    terminals = np.asarray(dataset["terminals"], dtype=np.float32).reshape(-1, 1)

    sample_count = states.shape[0]
    if states.ndim != 2 or next_states.shape != states.shape:
        raise ValueError("states and next_states must be matching [N, input_size] arrays")
    expected_sequence_shape = (sample_count, MAX_STEPS)
    for name, values in (
        ("action_types", action_types),
        ("move_grid_x", move_x),
        ("move_grid_z", move_z),
        ("target_indices", targets),
        ("wait_ticks", waits),
        ("action_mask", action_mask),
    ):
        if values.shape != expected_sequence_shape:
            raise ValueError(f"{name} must have shape {expected_sequence_shape}")
    if rewards.shape[0] != sample_count or terminals.shape[0] != sample_count:
        raise ValueError("reward and terminal arrays must match the sample count")
    if not np.isfinite(states).all() or not np.isfinite(next_states).all():
        raise ValueError("observations contain non-finite values")
    if not np.isfinite(rewards).all():
        raise ValueError("rewards contain non-finite values")
    if np.any(action_types < 0) or np.any(action_types >= ACTION_TYPE_COUNT):
        raise ValueError("action_types contains an unknown token")

    action_one_hot = np.eye(ACTION_TYPE_COUNT, dtype=np.float32)[action_types]
    action_features = np.concatenate(
        (
            action_one_hot,
            (move_x / 8.0)[..., None],
            (move_z / 8.0)[..., None],
            (np.maximum(targets, 0.0) / 31.0)[..., None],
            (waits / 200.0)[..., None],
            action_mask[..., None],
        ),
        axis=-1,
    ).reshape(sample_count, MAX_STEPS * ACTION_FEATURES)
    descriptors = np.concatenate(
        (states, next_states, action_features, np.tanh(rewards), terminals),
        axis=1,
    ).astype(np.float32, copy=False)
    if not np.isfinite(descriptors).all():
        raise ValueError("episode descriptors contain non-finite values")
    return descriptors


class EpisodicMemoryAutoencoder(nn.Module):
    """Compresses a complete state/action/reward transition into a latent vector."""

    def __init__(self, descriptor_size: int, latent_size: int = 64) -> None:
        super().__init__()
        if descriptor_size <= 0 or latent_size <= 0:
            raise ValueError("descriptor_size and latent_size must be positive")
        self.descriptor_size = descriptor_size
        self.latent_size = latent_size
        self.encoder = nn.Sequential(
            nn.Linear(descriptor_size, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, latent_size),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, 128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, descriptor_size),
        )

    def encode(self, descriptors: Tensor) -> Tensor:
        return self.encoder(descriptors)

    def forward(self, descriptors: Tensor) -> tuple[Tensor, Tensor]:
        latent = self.encode(descriptors)
        reconstruction = self.decoder(latent)
        return reconstruction, latent

    @staticmethod
    def reconstruction_loss(reconstruction: Tensor, target: Tensor) -> Tensor:
        if reconstruction.shape != target.shape:
            raise ValueError("reconstruction and target shapes must match")
        return F.mse_loss(reconstruction, target)


@dataclass(frozen=True)
class RetrievedEpisode:
    index: int
    similarity: float
    maid_uuid: str
    game_time: int
    reward: float


class EpisodicMemoryIndex:
    """Cosine-similarity lookup over saved latent episode vectors."""

    def __init__(
        self,
        vectors: np.ndarray,
        maid_uuids: np.ndarray,
        game_times: np.ndarray,
        rewards: np.ndarray,
    ) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("memory vectors must be a 2D array")
        count = vectors.shape[0]
        if any(np.asarray(values).shape != (count,) for values in (maid_uuids, game_times, rewards)):
            raise ValueError("memory metadata arrays must match vector count")
        if not np.isfinite(vectors).all():
            raise ValueError("memory vectors contain non-finite values")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors / np.maximum(norms, 1.0e-8)
        self.maid_uuids = np.asarray(maid_uuids).astype(str)
        self.game_times = np.asarray(game_times, dtype=np.int64)
        self.rewards = np.asarray(rewards, dtype=np.float32)

    def query(
        self,
        vector: np.ndarray,
        top_k: int = 5,
        exclude_indices: set[int] | None = None,
    ) -> list[RetrievedEpisode]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query = np.asarray(vector, dtype=np.float32)
        if query.shape != (self.vectors.shape[1],):
            raise ValueError("query vector has an incompatible latent size")
        norm = float(np.linalg.norm(query))
        if norm <= 1.0e-8 or self.vectors.shape[0] == 0:
            return []
        similarities = self.vectors @ (query / norm)
        if exclude_indices:
            for index in exclude_indices:
                if 0 <= index < similarities.shape[0]:
                    similarities[index] = -np.inf
        available_count = int(np.count_nonzero(np.isfinite(similarities)))
        if available_count == 0:
            return []
        indices = np.argsort(-similarities)[: min(top_k, available_count)]
        return [
            RetrievedEpisode(
                index=int(index),
                similarity=float(similarities[index]),
                maid_uuid=str(self.maid_uuids[index]),
                game_time=int(self.game_times[index]),
                reward=float(self.rewards[index]),
            )
            for index in indices
        ]
