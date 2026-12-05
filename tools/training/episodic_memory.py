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
ACTION_TYPE_COUNT = 6
ACTION_FEATURES = 11


def build_episode_descriptors(
    dataset: Any,
    batch_size: int = 256,
) -> np.ndarray:
    """Build episode descriptors in bounded chunks in resident RAM."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    # NpzFile decompresses a member on every __getitem__ call. Retain one
    # array reference per source member, then slice those arrays per chunk.
    source = {
        name: dataset[name]
        for name in (
            "states", "next_states", "action_types", "move_grid_x",
            "move_grid_z", "target_indices", "wait_ticks", "action_mask",
            "rewards", "terminals",
        )
    }
    states = source["states"]
    next_states = source["next_states"]
    sample_count = states.shape[0]
    if states.ndim != 2 or next_states.shape != states.shape:
        raise ValueError("states and next_states must be matching [N, input_size] arrays")
    expected_sequence_shape = (sample_count, MAX_STEPS)
    sequence_names = (
        "action_types", "move_grid_x", "move_grid_z",
        "target_indices", "wait_ticks", "action_mask",
    )
    for name in sequence_names:
        if source[name].shape != expected_sequence_shape:
            raise ValueError(f"{name} must have shape {expected_sequence_shape}")
    if source["rewards"].shape[0] != sample_count or source["terminals"].shape[0] != sample_count:
        raise ValueError("reward and terminal arrays must match the sample count")

    descriptor_size = states.shape[1] * 2 + MAX_STEPS * ACTION_FEATURES + 2
    descriptors = np.empty((sample_count, descriptor_size), dtype=np.float32)

    for start in range(0, sample_count, batch_size):
        end = min(sample_count, start + batch_size)
        state_batch = np.asarray(states[start:end], dtype=np.float32)
        next_state_batch = np.asarray(next_states[start:end], dtype=np.float32)
        action_types = np.asarray(source["action_types"][start:end], dtype=np.int64)
        move_x = np.asarray(source["move_grid_x"][start:end], dtype=np.float32)
        move_z = np.asarray(source["move_grid_z"][start:end], dtype=np.float32)
        targets = np.asarray(source["target_indices"][start:end], dtype=np.float32)
        waits = np.asarray(source["wait_ticks"][start:end], dtype=np.float32)
        action_mask = np.asarray(source["action_mask"][start:end], dtype=np.float32)
        rewards = np.asarray(source["rewards"][start:end], dtype=np.float32).reshape(-1, 1)
        terminals = np.asarray(source["terminals"][start:end], dtype=np.float32).reshape(-1, 1)

        if not np.isfinite(state_batch).all() or not np.isfinite(next_state_batch).all():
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
        ).reshape(end - start, MAX_STEPS * ACTION_FEATURES)
        descriptors[start:end] = np.concatenate(
            (state_batch, next_state_batch, action_features, np.tanh(rewards), terminals),
            axis=1,
        )

    if not np.isfinite(descriptors).all():
        raise ValueError("episode descriptors contain non-finite values")
    return descriptors

def fit_descriptor_normalizer(
    descriptors: np.ndarray,
    minimum_std: float = 0.05,
    indices: np.ndarray | None = None,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit normalization statistics in bounded RAM batches.

    When indices are supplied, only those rows contribute to the statistics.
    The source matrix remains resident in RAM; no temporary storage is used.
    """
    values = np.asarray(descriptors, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("descriptors must be a non-empty 2D array")
    if minimum_std <= 0.0 or batch_size <= 0:
        raise ValueError("minimum_std and batch_size must be positive")
    selected = None if indices is None else np.asarray(indices, dtype=np.int64)
    sample_count = values.shape[0] if selected is None else selected.size
    if sample_count == 0:
        raise ValueError("normalizer requires at least one selected descriptor")
    if selected is not None and (
        selected.ndim != 1 or np.any(selected < 0) or np.any(selected >= values.shape[0])
    ):
        raise ValueError("normalizer indices are outside the descriptor matrix")

    total = np.zeros(values.shape[1], dtype=np.float64)
    total_squared = np.zeros(values.shape[1], dtype=np.float64)
    for start in range(0, sample_count, batch_size):
        end = min(sample_count, start + batch_size)
        batch = values[start:end] if selected is None else values[selected[start:end]]
        if not np.isfinite(batch).all():
            raise ValueError("descriptors must contain only finite values")
        batch64 = batch.astype(np.float64, copy=False)
        total += batch64.sum(axis=0)
        total_squared += np.square(batch64).sum(axis=0)

    mean64 = total / sample_count
    variance = np.maximum(total_squared / sample_count - np.square(mean64), 0.0)
    mean = mean64.astype(np.float32)
    std = np.sqrt(variance).astype(np.float32)
    return mean, np.maximum(std, minimum_std)


def normalize_descriptors(descriptors: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply the stored feature-wise standardization parameters."""
    values = np.asarray(descriptors, dtype=np.float32)
    mean_values = np.asarray(mean, dtype=np.float32)
    std_values = np.asarray(std, dtype=np.float32)
    if values.ndim != 2 or mean_values.shape != (values.shape[1],) or std_values.shape != mean_values.shape:
        raise ValueError("normalizer dimensions do not match descriptors")
    if not np.isfinite(mean_values).all() or not np.isfinite(std_values).all() or np.any(std_values <= 0.0):
        raise ValueError("normalizer parameters must be finite with positive standard deviations")
    normalized = (values - mean_values[None, :]) / std_values[None, :]
    if not np.isfinite(normalized).all():
        raise ValueError("normalized descriptors contain non-finite values")
    return normalized.astype(np.float32, copy=False)


def denormalize_descriptors(descriptors: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Restore normalized descriptors to their original feature scales."""
    values = np.asarray(descriptors, dtype=np.float32)
    mean_values = np.asarray(mean, dtype=np.float32)
    std_values = np.asarray(std, dtype=np.float32)
    if values.ndim != 2 or mean_values.shape != (values.shape[1],) or std_values.shape != mean_values.shape:
        raise ValueError("normalizer dimensions do not match descriptors")
    return (values * std_values[None, :] + mean_values[None, :]).astype(np.float32, copy=False)


def fit_reward_transform_scale(rewards: np.ndarray, percentile: float = 90.0) -> float:
    """Fit a robust log-reward scale using training rewards only."""
    values = np.asarray(rewards, dtype=np.float32).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("rewards must be a non-empty finite array")
    if not 0.0 < percentile <= 100.0:
        raise ValueError("percentile must be in (0, 100]")
    log_magnitudes = np.log1p(np.abs(values))
    return max(float(np.percentile(log_magnitudes, percentile)), 1.0)


def transform_reward_targets(rewards: np.ndarray, scale: float) -> np.ndarray:
    """Preserve reward ordering while compressing heavy-tailed magnitudes."""
    values = np.asarray(rewards, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("rewards must be finite")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("reward transform scale must be finite and positive")
    transformed = np.sign(values) * np.log1p(np.abs(values)) / float(scale)
    return np.tanh(transformed).astype(np.float32, copy=False)


def vicreg_regularization_loss(latent: Tensor, variance_epsilon: float = 1.0e-4) -> tuple[Tensor, Tensor]:
    """Return VICReg-style variance and covariance penalties for a latent batch."""
    if latent.ndim != 2 or latent.shape[0] < 2 or latent.shape[1] < 1:
        raise ValueError("latent must have shape [batch>=2, latent_size>=1]")
    centered = latent - latent.mean(dim=0)
    std = torch.sqrt(centered.var(dim=0, unbiased=False) + variance_epsilon)
    variance_loss = F.relu(1.0 - std).mean()
    covariance = centered.transpose(0, 1).matmul(centered) / (latent.shape[0] - 1)
    covariance = covariance - torch.diag(torch.diag(covariance))
    covariance_loss = covariance.square().sum() / latent.shape[1]
    return variance_loss, covariance_loss


def semantic_contrastive_loss(
    latent: Tensor,
    state_features: Tensor,
    rewards: Tensor,
    temperature: float = 0.1,
    target_temperature: float = 0.2,
    reward_scale: float = 0.25,
    state_weight: float = 0.5,
) -> Tensor:
    """Align latent neighborhoods with both current-state and reward similarity."""
    if latent.ndim != 2 or latent.shape[0] < 2:
        raise ValueError("latent must have shape [batch>=2, latent_size]")
    if state_features.ndim != 2 or state_features.shape[0] != latent.shape[0]:
        raise ValueError("state_features must match the latent batch")
    reward_values = rewards.reshape(-1)
    if reward_values.shape[0] != latent.shape[0]:
        raise ValueError("rewards must match the latent batch")
    if temperature <= 0.0 or target_temperature <= 0.0 or reward_scale <= 0.0:
        raise ValueError("contrastive temperatures and reward_scale must be positive")
    if not 0.0 <= state_weight <= 1.0:
        raise ValueError("state_weight must be between zero and one")

    latent_normalized = F.normalize(latent, dim=1)
    state_normalized = F.normalize(state_features, dim=1)
    latent_logits = latent_normalized @ latent_normalized.transpose(0, 1)
    latent_logits = latent_logits / temperature

    state_similarity = state_normalized @ state_normalized.transpose(0, 1)
    reward_similarity = torch.exp(
        -torch.abs(reward_values[:, None] - reward_values[None, :]) / reward_scale
    )
    target_similarity = (
        state_weight * ((state_similarity + 1.0) * 0.5)
        + (1.0 - state_weight) * reward_similarity
    )
    target_similarity = target_similarity.detach()
    diagonal = torch.eye(latent.shape[0], dtype=torch.bool, device=latent.device)
    target_similarity = target_similarity.masked_fill(diagonal, -torch.inf)
    target_probabilities = F.softmax(target_similarity / target_temperature, dim=1)
    # Keep masked logits finite: zero target probability multiplied by -inf log-probability
    # would produce NaN in the element-wise cross-entropy.
    latent_logits = latent_logits.masked_fill(diagonal, -1.0e9)
    return -(target_probabilities * F.log_softmax(latent_logits, dim=1)).sum(dim=1).mean()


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
        self.reward_predictor = nn.Sequential(
            nn.Linear(latent_size, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Tanh(),
        )

    def encode(self, descriptors: Tensor) -> Tensor:
        return self.encoder(descriptors)

    def predict_reward(self, latent: Tensor) -> Tensor:
        return self.reward_predictor(latent)

    def forward(self, descriptors: Tensor) -> tuple[Tensor, Tensor]:
        latent = self.encode(descriptors)
        reconstruction = self.decoder(latent)
        return reconstruction, latent

    @staticmethod
    def reconstruction_loss(reconstruction: Tensor, target: Tensor) -> Tensor:
        if reconstruction.shape != target.shape:
            raise ValueError("reconstruction and target shapes must match")
        return F.mse_loss(reconstruction, target)


class ObservationQueryEncoder(nn.Module):
    """Maps a live current observation into the episodic-memory latent space."""

    def __init__(self, observation_size: int, latent_size: int = 64) -> None:
        super().__init__()
        if observation_size <= 0 or latent_size <= 0:
            raise ValueError("observation_size and latent_size must be positive")
        self.observation_size = observation_size
        self.latent_size = latent_size
        self.network = nn.Sequential(
            nn.Linear(observation_size, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, latent_size),
        )
        self.reward_predictor = nn.Sequential(
            nn.Linear(latent_size, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Tanh(),
        )

    def forward(self, observations: Tensor) -> Tensor:
        if observations.ndim != 2 or observations.shape[1] != self.observation_size:
            raise ValueError("observations have an incompatible shape")
        return F.normalize(self.network(observations), p=2, dim=1, eps=1.0e-8)

    def predict_reward(self, latent: Tensor) -> Tensor:
        """Predict the episode reward from a current-observation embedding."""
        return self.reward_predictor(latent)


class ObservationQueryTwoHeadEncoder(nn.Module):
    """Separate state-retrieval and reward-prediction networks."""

    def __init__(self, observation_size: int, latent_size: int = 64) -> None:
        super().__init__()
        if observation_size <= 0 or latent_size <= 0:
            raise ValueError("observation_size and latent_size must be positive")
        self.observation_size = observation_size
        self.latent_size = latent_size
        self.state_network = nn.Sequential(
            nn.Linear(observation_size, 256), nn.GELU(),
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, latent_size),
        )
        self.reward_network = nn.Sequential(
            nn.Linear(observation_size, 128), nn.GELU(),
            nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1), nn.Tanh(),
        )

    def forward(self, observations: Tensor) -> Tensor:
        if observations.ndim != 2 or observations.shape[1] != self.observation_size:
            raise ValueError("observations have an incompatible shape")
        return F.normalize(self.state_network(observations), p=2, dim=1, eps=1.0e-8)

    def predict_reward(self, observations: Tensor) -> Tensor:
        """Predict reward through a network independent from state retrieval."""
        if observations.ndim != 2 or observations.shape[1] != self.observation_size:
            raise ValueError("observations have an incompatible shape")
        return self.reward_network(observations)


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

def split_episodes_by_maid_time(
    maid_uuids: np.ndarray,
    game_times: np.ndarray,
    validation_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out each maid's latest episodes while retaining earlier training history."""
    maid_values = np.asarray(maid_uuids).astype(str).reshape(-1)
    time_values = np.asarray(game_times, dtype=np.int64).reshape(-1)
    if maid_values.shape != time_values.shape or maid_values.size < 2:
        raise ValueError("maid UUID and game-time arrays must match and contain at least two episodes")
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between zero and 0.5")

    training_indices: list[int] = []
    validation_indices: list[int] = []
    for maid_uuid in np.unique(maid_values):
        indices = np.flatnonzero(maid_values == maid_uuid)
        if indices.size < 2:
            training_indices.extend(indices.tolist())
            continue
        chronological = indices[np.lexsort((indices, time_values[indices]))]
        validation_count = min(
            chronological.size - 1,
            max(1, int(np.ceil(chronological.size * validation_fraction))),
        )
        training_indices.extend(chronological[:-validation_count].tolist())
        validation_indices.extend(chronological[-validation_count:].tolist())

    if not validation_indices:
        raise ValueError("the dataset has no maid with at least two episodes for validation")
    if len(training_indices) < 2:
        raise ValueError("the training split must contain at least two episodes")
    return (
        np.asarray(sorted(training_indices), dtype=np.int64),
        np.asarray(sorted(validation_indices), dtype=np.int64),
    )

