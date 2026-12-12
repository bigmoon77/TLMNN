#!/usr/bin/env python3
"""Run deterministic same-observation Command Swap tests on a BC checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from checkpoint_metadata import resolve_checkpoint_version
from command_schema import APPROACH_VALUES, OBJECTIVE_VALUES, encode_command, flank_goal
from unified_combat_policy import (
    SequenceDataset,
    UnifiedCombatPolicy,
    command_family_indices,
    split_by_combat_episode,
)


def build_command_pairs(
    target_slot: int,
    retreat_goal: tuple[int, int] = (-1, 0),
    flank_goals: tuple[tuple[int, int], tuple[int, int]] = ((4, 3), (4, -3)),
) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    if not 0 <= target_slot < 32:
        raise ValueError("target_slot must be in [0, 32)")
    base_target = {
        "command_schema_version": 1,
        "objective": "attack_target",
        "target_kind": "hostile",
        "target_slot": target_slot,
        "goal_dx": 0.0,
        "goal_dz": 0.0,
        "retreat_health_ratio": 0.0,
        "priority": 1.0,
        "duration_ticks": 200,
    }
    attack = dict(base_target, role="assault", approach="direct",
                  engagement="free", allow_melee=True)
    retreat = dict(base_target, role="assault", approach="retreat",
                   goal_dx=float(retreat_goal[0]), goal_dz=float(retreat_goal[1]),
                   engagement="avoid_combat", allow_melee=False)
    free = dict(base_target, role="assault", approach="direct",
                engagement="free", allow_melee=True)
    ranged = dict(base_target, role="guard", approach="hold",
                  engagement="ranged_preferred", allow_melee=False)
    flank_base = {
        "command_schema_version": 1,
        "role": "flanker",
        "objective": "move_to_point",
        "target_kind": "position",
        "target_slot": -1,
        "goal_dx": 4.0,
        "goal_dz": 0.0,
        "engagement": "avoid_combat",
        "allow_melee": False,
        "retreat_health_ratio": 0.0,
        "priority": 0.8,
        "duration_ticks": 200,
    }
    left = dict(flank_base, approach="left_flank",
                goal_dx=float(flank_goals[0][0]), goal_dz=float(flank_goals[0][1]))
    right = dict(flank_base, approach="right_flank",
                 goal_dx=float(flank_goals[1][0]), goal_dz=float(flank_goals[1][1]))
    return {
        "attack_vs_retreat": (attack, retreat),
        "free_vs_ranged_preferred": (free, ranged),
        "left_vs_right_flank": (left, right),
    }


def _first_action(sequence: list[dict[str, Any]]) -> dict[str, Any]:
    for action in sequence:
        if action.get("actionType") != "END_SEQUENCE":
            return action
    return {"actionType": "END_SEQUENCE", "gridX": 0, "gridZ": 0, "targetIndex": -1}


def _same_observation_inputs(dataset: SequenceDataset, index: int, device: torch.device) -> dict[str, torch.Tensor]:
    row = dataset[index]
    names = (
        "states", "entity_type_indices", "terrain_block_indices",
        "equipment_item_indices", "equipment_counts", "recent_history",
    )
    result = {name: row[name].unsqueeze(0).to(device) for name in names}
    return result


def _generate(
    model: UnifiedCombatPolicy,
    inputs: dict[str, torch.Tensor],
    command: dict[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    command_ids, command_values = encode_command(command)
    torch.manual_seed(seed)
    generated = model.generate(
        inputs["states"],
        inputs["entity_type_indices"],
        inputs["terrain_block_indices"],
        inputs["equipment_item_indices"],
        inputs["equipment_counts"],
        max_steps=31,
        stochastic=False,
        recent_history=inputs["recent_history"],
        command_ids=torch.tensor([command_ids], dtype=torch.long, device=inputs["states"].device),
        command_values=torch.tensor([command_values], dtype=torch.float32, device=inputs["states"].device),
    )
    diagnostics = model.last_generation_diagnostics[0]
    return generated, diagnostics


# Keep aligned with HOSTILE_ENTITY_IDS in tools/dataset/generate_command_teacher.py.
HOSTILE_ENTITY_IDS = {
    "zombie", "skeleton", "creeper", "spider", "cave_spider", "enderman",
    "witch", "slime", "phantom", "drowned", "husk", "stray", "silverfish",
    "endermite", "guardian", "elder_guardian", "blaze", "ghast", "magma_cube",
    "piglin_brute", "hoglin", "zoglin", "ravager", "vindicator", "evoker",
    "vex", "warden", "wither", "ender_dragon", "pillager", "illusioner",
    "breeze", "bogged", "shulker", "giant", "wither_skeleton",
}


def _find_target_slot(dataset: SequenceDataset, sample_index: int) -> int:
    row_types = dataset.entity_type_indices[sample_index]
    # The default entity feature layout places allied at offset 9, after present and eight values.
    maid_features = int(dataset.maid_feature_count) if hasattr(dataset, "maid_feature_count") else None
    if maid_features is None:
        # Model feature layout is fixed by the dataset feature schema; this fallback is refined by caller.
        raise ValueError("dataset feature layout is required to resolve a hostile target slot")
    entity_feature_count = int(dataset.entity_feature_count) if hasattr(dataset, "entity_feature_count") else 16
    entity_type_vocabulary = dataset.entity_type_vocabulary
    for slot in range(min(32, len(row_types))):
        entity_type_index = int(row_types[slot])
        if entity_type_index <= 0 or entity_type_index >= len(entity_type_vocabulary):
            continue
        entity_type = str(entity_type_vocabulary[entity_type_index])
        entity_path = entity_type.partition(":")[2]
        if entity_path not in HOSTILE_ENTITY_IDS:
            continue
        allied_index = maid_features + slot * entity_feature_count + 1 + 8
        if allied_index < dataset.states.shape[1] and dataset.states[sample_index, allied_index] < 0.5:
            return slot
    raise ValueError("evaluation observation has no known hostile entity target")


def _derive_test_goals(
    dataset: SequenceDataset,
    sample_index: int,
    target_slot: int,
    maid_feature_count: int,
    entity_feature_count: int,
) -> tuple[tuple[int, int], tuple[tuple[int, int], tuple[int, int]]]:
    base = maid_feature_count + target_slot * entity_feature_count
    target_x = float(dataset.states[sample_index, base + 1]) * 64.0
    target_z = float(dataset.states[sample_index, base + 3]) * 64.0
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    directions.sort(key=lambda item: item[0] * target_x + item[1] * target_z)
    retreat_goal = directions[0]
    # Use the same bounded, side-preserving geometry as the teacher generator.
    left = flank_goal(target_x, target_z, "left")
    right = flank_goal(target_x, target_z, "right")
    return retreat_goal, (left, right)


def _movement_endpoint(sequence: list[dict[str, Any]]) -> tuple[int, int]:
    endpoint = (0, 0)
    for action in sequence:
        if action.get("actionType") == "MOVE_TO_CELL":
            endpoint = (int(action.get("gridX", 0)), int(action.get("gridZ", 0)))
    return endpoint


def _goal_progress(sequence: list[dict[str, Any]], goal: tuple[float, float]) -> float:
    endpoint_x, endpoint_z = _movement_endpoint(sequence)
    start_distance = float(np.hypot(goal[0], goal[1]))
    end_distance = float(np.hypot(goal[0] - endpoint_x, goal[1] - endpoint_z))
    return start_distance - end_distance


def _flank_directional_metrics(
    sequence_a: list[dict[str, Any]],
    sequence_b: list[dict[str, Any]],
    command_a: dict[str, Any],
    command_b: dict[str, Any],
) -> dict[str, float | bool]:
    goal_a = (float(command_a["goal_dx"]), float(command_a["goal_dz"]))
    goal_b = (float(command_b["goal_dx"]), float(command_b["goal_dz"]))
    progress_a_to_a = _goal_progress(sequence_a, goal_a)
    progress_b_to_a = _goal_progress(sequence_b, goal_a)
    progress_a_to_b = _goal_progress(sequence_a, goal_b)
    progress_b_to_b = _goal_progress(sequence_b, goal_b)
    # Positive margin means each command's own sequence advances farther toward
    # its own flank goal than the swapped sequence does.
    directional_margin = (
        (progress_a_to_a - progress_b_to_a)
        + (progress_b_to_b - progress_a_to_b)
    ) * 0.5
    return {
        "goal_progress_a_to_a": progress_a_to_a,
        "goal_progress_b_to_a": progress_b_to_a,
        "goal_progress_a_to_b": progress_a_to_b,
        "goal_progress_b_to_b": progress_b_to_b,
        "directional_margin": directional_margin,
        "directional_following_passed": directional_margin > 0.25,
    }


def _has_flank_teacher_pair(dataset: SequenceDataset, sample_indices: list[int]) -> bool:
    commands = np.asarray(dataset.command_ids, dtype=np.int64)[np.asarray(sample_indices, dtype=np.int64)]
    objective_id = OBJECTIVE_VALUES.index("move_to_point")
    left_id = APPROACH_VALUES.index("left_flank")
    right_id = APPROACH_VALUES.index("right_flank")
    is_move = commands[:, 1] == objective_id
    approaches = commands[:, 4]
    return bool(np.any(is_move & (approaches == left_id)) and np.any(
        is_move & (approaches == right_id)
    ))


def _has_ranged_weapon_and_ammo(dataset: SequenceDataset, sample_index: int) -> bool:
    feature_indices = {name: index for index, name in enumerate(dataset.feature_names)}
    required = ("maid.holding_ranged_weapon", "maid.ranged_ammo_count")
    missing = [name for name in required if name not in feature_indices]
    if missing:
        raise ValueError(
            "Command Swap Test dataset lacks ranged-equipment evidence: "
            + ", ".join(missing)
        )
    values = dataset.states[sample_index]
    return (
        float(values[feature_indices["maid.holding_ranged_weapon"]]) >= 0.5
        and float(values[feature_indices["maid.ranged_ammo_count"]]) > 0.0
    )


def run_swap_test(
    checkpoint_path: Path,
    dataset_path: Path,
    sample_index: int | None = None,
    seed: int = 42,
    device_name: str = "auto",
    validation_only: bool = False,
    validation_ratio: float = 0.33,
    episode_gap_ticks: int = 1200,
    max_samples: int = 32,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must contain a dictionary")
    resolve_checkpoint_version(checkpoint)
    model_config = dict(checkpoint.get("model_config", {}))
    if not bool(model_config.get("command_conditioning_enabled", False)):
        raise ValueError("Command Swap Test requires a command-conditioned BC checkpoint")
    if checkpoint.get("command_schema_version") != 1:
        raise ValueError("checkpoint must declare command_schema_version=1")
    if int(model_config.get("memory_size", 0)) > 0:
        raise ValueError("Command Swap Test currently requires a checkpoint without episodic-memory conditioning")

    dataset = SequenceDataset(dataset_path)
    if sample_index is not None and not 0 <= sample_index < len(dataset):
        raise ValueError(f"sample-index must be in [0, {len(dataset)})")
    maid_feature_count = int(model_config["maid_feature_count"])
    entity_feature_count = int(model_config.get("entity_feature_count", 16))
    dataset.maid_feature_count = maid_feature_count
    dataset.entity_feature_count = entity_feature_count

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model = UnifiedCombatPolicy(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    if validation_only:
        training_indices, validation_indices, _, _ = split_by_combat_episode(
            dataset.game_times, validation_ratio, seed, episode_gap_ticks
        )
        ranged_teacher_training_samples = len(
            command_family_indices(dataset.command_ids, training_indices)[
                "hold_ranged_preferred"
            ]
        )
        candidates = [sample_index] if sample_index is not None else validation_indices
        if sample_index is not None and sample_index not in validation_indices:
            raise ValueError("sample-index is not in the held-out validation split")
    else:
        ranged_teacher_training_samples = len(
            command_family_indices(dataset.command_ids)["hold_ranged_preferred"]
        )
        candidates = [sample_index] if sample_index is not None else list(range(len(dataset)))

    # Each source observation creates several Command variants at the same gameTime.
    # Evaluate one representative row per gameTime so variants never inflate the sample count.
    grouped_candidates: dict[int, list[int]] = {}
    for candidate in candidates:
        index = int(candidate)
        grouped_candidates.setdefault(int(dataset.game_times[index]), []).append(index)
    candidate_groups = list(grouped_candidates.values())
    # Spread evaluation points across the complete held-out interval instead of
    # taking only its earliest observations.
    if max_samples > 0 and len(candidate_groups) > max_samples:
        positions = np.linspace(0, len(candidate_groups) - 1, max_samples, dtype=np.int64)
        candidate_groups = [candidate_groups[int(position)] for position in positions]

    selected_samples: list[tuple[int, int]] = []
    skipped_without_target = 0
    skipped_without_flank_teacher_pair = 0
    for candidate_group in candidate_groups:
        if not _has_flank_teacher_pair(dataset, candidate_group):
            skipped_without_flank_teacher_pair += 1
            continue
        selected = None
        for candidate in candidate_group:
            try:
                selected = (candidate, _find_target_slot(dataset, candidate))
                break
            except ValueError:
                continue
        if selected is None:
            skipped_without_target += 1
            continue
        selected_samples.append(selected)
    if not selected_samples:
        raise ValueError("no evaluation observations contain a non-allied target slot")

    sample_results: list[dict[str, Any]] = []
    pair_aggregates: dict[str, dict[str, Any]] = {
        name: {
            "samples": 0,
            "first_action_changed": 0,
            "sequence_changed": 0,
            "probability_distribution_changed": 0,
            "conditional_distribution_changed": 0,
            "ineligible_samples": 0,
            "directional_following_passed": 0,
            "directional_margins": [],
            "ineligible_reasons": {},
            "probability_max_abs_diffs": [],
            "conditional_probability_max_abs_diffs": [],
        }
        for name in (
            "attack_vs_retreat",
            "free_vs_ranged_preferred",
            "left_vs_right_flank",
        )
    }

    for chosen_index, target_slot in selected_samples:
        inputs = _same_observation_inputs(dataset, chosen_index, device)
        retreat_goal, flank_goals = _derive_test_goals(
            dataset, chosen_index, target_slot, maid_feature_count, entity_feature_count
        )
        pairs = build_command_pairs(target_slot, retreat_goal, flank_goals)
        sample_pair_results: dict[str, Any] = {}
        for pair_name, (command_a, command_b) in pairs.items():
            aggregate = pair_aggregates[pair_name]
            if pair_name == "free_vs_ranged_preferred" and (
                ranged_teacher_training_samples == 0
                or not _has_ranged_weapon_and_ammo(dataset, chosen_index)
            ):
                # A ranged command is out-of-distribution until real ranged teacher
                # examples exist in the training split and the observation has gear.
                reason = (
                    "no_ranged_preferred_teacher_examples"
                    if ranged_teacher_training_samples == 0
                    else "skipped_ineligible_equipment"
                )
                aggregate["ineligible_samples"] += 1
                aggregate["ineligible_reasons"][reason] = (
                    aggregate["ineligible_reasons"].get(reason, 0) + 1
                )
                sample_pair_results[pair_name] = {
                    "status": reason,
                    "eligible": False,
                    "command_a": command_a,
                    "command_b": command_b,
                }
                continue
            sequence_a, diagnostics_a = _generate(model, inputs, command_a, seed)
            sequence_b, diagnostics_b = _generate(model, inputs, command_b, seed)
            first_a = _first_action(sequence_a)
            first_b = _first_action(sequence_b)
            probabilities_a = diagnostics_a[0]["actionTypeProbabilities"]
            probabilities_b = diagnostics_b[0]["actionTypeProbabilities"]
            probability_diffs_by_step = []
            conditional_probability_diffs_by_step = []
            for step_index in range(min(len(diagnostics_a), len(diagnostics_b))):
                step_probabilities_a = diagnostics_a[step_index]["actionTypeProbabilities"]
                step_probabilities_b = diagnostics_b[step_index]["actionTypeProbabilities"]
                probability_diffs_by_step.append(max(
                    abs(float(first) - float(second))
                    for first, second in zip(step_probabilities_a, step_probabilities_b)
                ))
                conditional_a = diagnostics_a[step_index]
                conditional_b = diagnostics_b[step_index]
                if (
                    conditional_a.get("conditionalHead") == conditional_b.get("conditionalHead")
                    and "conditionalProbabilities" in conditional_a
                    and "conditionalProbabilities" in conditional_b
                ):
                    conditional_probability_diffs_by_step.append(max(
                        abs(float(first) - float(second))
                        for first, second in zip(
                            conditional_a["conditionalProbabilities"],
                            conditional_b["conditionalProbabilities"],
                        )
                    ))
            first_step_probability_max_abs_diff = (
                probability_diffs_by_step[0] if probability_diffs_by_step else 0.0
            )
            probability_max_abs_diff = max(probability_diffs_by_step, default=0.0)
            conditional_probability_max_abs_diff = max(
                conditional_probability_diffs_by_step, default=0.0
            )
            sequence_changed = sequence_a != sequence_b
            probability_changed = probability_max_abs_diff >= 1.0e-2
            conditional_probability_changed = (
                conditional_probability_max_abs_diff >= 1.0e-2
            )
            flank_directional_metrics = (
                _flank_directional_metrics(sequence_a, sequence_b, command_a, command_b)
                if pair_name == "left_vs_right_flank"
                else None
            )
            sample_pair_results[pair_name] = {
                "command_a": command_a,
                "command_b": command_b,
                "first_action_a": first_a,
                "first_action_b": first_b,
                "first_action_changed": first_a != first_b,
                "sequence_changed": sequence_changed,
                "action_type_probabilities_a": probabilities_a,
                "action_type_probabilities_b": probabilities_b,
                "first_step_probability_max_abs_diff": first_step_probability_max_abs_diff,
                "probability_max_abs_diff": probability_max_abs_diff,
                "probability_diffs_by_step": probability_diffs_by_step,
                "probability_distribution_changed": probability_changed,
                "conditional_probability_max_abs_diff": conditional_probability_max_abs_diff,
                "conditional_probability_diffs_by_step": conditional_probability_diffs_by_step,
                "conditional_probability_distribution_changed": conditional_probability_changed,
                "flank_directional_metrics": flank_directional_metrics,
                "sequence_a": sequence_a,
                "sequence_b": sequence_b,
            }
            aggregate["samples"] += 1
            aggregate["first_action_changed"] += int(first_a != first_b)
            aggregate["sequence_changed"] += int(sequence_changed)
            aggregate["probability_distribution_changed"] += int(probability_changed)
            aggregate["conditional_distribution_changed"] += int(
                conditional_probability_changed
            )
            aggregate["probability_max_abs_diffs"].append(probability_max_abs_diff)
            aggregate["conditional_probability_max_abs_diffs"].append(
                conditional_probability_max_abs_diff
            )
            if flank_directional_metrics is not None:
                aggregate["directional_following_passed"] += int(
                    flank_directional_metrics["directional_following_passed"]
                )
                aggregate["directional_margins"].append(
                    float(flank_directional_metrics["directional_margin"])
                )

        sample_results.append({
            "sample_index": chosen_index,
            "game_time": int(dataset.game_times[chosen_index]),
            "target_slot": target_slot,
            "pairs": sample_pair_results,
        })

    pair_summaries: dict[str, dict[str, Any]] = {}
    for pair_name, aggregate in pair_aggregates.items():
        sample_total = int(aggregate["samples"])
        diffs = aggregate["probability_max_abs_diffs"]
        conditional_diffs = aggregate["conditional_probability_max_abs_diffs"]
        directional_margins = aggregate["directional_margins"]
        pair_summaries[pair_name] = {
            "status": (
                "evaluated"
                if sample_total
                else (
                    "not_evaluable_no_ranged_teacher_examples"
                    if aggregate["ineligible_reasons"].get(
                        "no_ranged_preferred_teacher_examples", 0
                    )
                    else "not_evaluable_no_eligible_equipment"
                )
            ),
            "samples": sample_total,
            "ineligible_samples": int(aggregate["ineligible_samples"]),
            "ineligible_reasons": aggregate["ineligible_reasons"],
            "first_action_changed": int(aggregate["first_action_changed"]),
            "sequence_changed": int(aggregate["sequence_changed"]),
            "probability_distribution_changed": int(
                aggregate["probability_distribution_changed"]
            ),
            "conditional_probability_distribution_changed": int(
                aggregate["conditional_distribution_changed"]
            ),
            "sequence_change_rate": (
                float(aggregate["sequence_changed"]) / sample_total if sample_total else None
            ),
            "distribution_change_rate": (
                float(aggregate["probability_distribution_changed"]) / sample_total
                if sample_total else None
            ),
            "conditional_distribution_change_rate": (
                float(aggregate["conditional_distribution_changed"]) / sample_total
                if sample_total else None
            ),
            "mean_probability_max_abs_diff": (
                float(sum(diffs) / len(diffs)) if diffs else None
            ),
            "max_probability_max_abs_diff": max(diffs, default=0.0),
            "mean_conditional_probability_max_abs_diff": (
                float(sum(conditional_diffs) / len(conditional_diffs))
                if conditional_diffs else None
            ),
            "max_conditional_probability_max_abs_diff": max(
                conditional_diffs, default=0.0
            ),
            "directional_following_passed": int(aggregate["directional_following_passed"]),
            "directional_following_rate": (
                float(aggregate["directional_following_passed"]) / sample_total
                if pair_name == "left_vs_right_flank" and sample_total else None
            ),
            "mean_directional_margin": (
                float(sum(directional_margins) / len(directional_margins))
                if directional_margins else None
            ),
            "min_directional_margin": (
                min(directional_margins) if directional_margins else None
            ),
        }

    total_pairs = sum(item["samples"] for item in pair_summaries.values())
    changed_sequences = sum(item["sequence_changed"] for item in pair_summaries.values())
    changed_distributions = sum(
        item["probability_distribution_changed"] for item in pair_summaries.values()
    )
    supported_pair_names = [
        name for name, item in pair_summaries.items() if item["samples"] > 0
    ]
    sequence_change_threshold = 0.95
    distribution_change_threshold = 0.95
    flank_directional_threshold = 0.90
    flank_summary = pair_summaries["left_vs_right_flank"]
    ranged_summary = pair_summaries["free_vs_ranged_preferred"]
    return {
        "format_version": 1,
        "test": "deterministic_command_swap",
        "checkpoint": str(checkpoint_path.resolve()),
        "dataset": str(dataset_path.resolve()),
        "sample_index": sample_results[0]["sample_index"],
        "sample_indices": [item["sample_index"] for item in sample_results],
        "evaluation_split": "validation" if validation_only else "all",
        "samples_tested": len(sample_results),
        "samples_skipped_without_target": skipped_without_target,
        "samples_skipped_without_flank_teacher_pair": skipped_without_flank_teacher_pair,
        "ranged_teacher_training_samples": ranged_teacher_training_samples,
        "target_slot": sample_results[0]["target_slot"],
        "seed": seed,
        "device": str(device),
        "pairs": pair_summaries,
        "sample_results": sample_results,
        "summary": {
            "samples_tested": len(sample_results),
            "pairs_tested": total_pairs,
            "pairs_with_changed_first_action": sum(
                item["first_action_changed"] for item in pair_summaries.values()
            ),
            "pairs_with_changed_sequence": changed_sequences,
            "pairs_with_changed_action_distribution": changed_distributions,
            "sequence_change_rate_by_pair": {
                name: item["sequence_change_rate"] for name, item in pair_summaries.items()
            },
            "distribution_change_rate_by_pair": {
                name: item["distribution_change_rate"] for name, item in pair_summaries.items()
            },
            "supported_pairs": supported_pair_names,
            "acceptance_thresholds": {
                "sequence_change_rate_min": sequence_change_threshold,
                "distribution_change_rate_min": distribution_change_threshold,
                "flank_directional_following_rate_min": flank_directional_threshold,
            },
            "flank_directional_following_passed": (
                flank_summary["samples"] > 0
                and flank_summary["directional_following_rate"] >= flank_directional_threshold
            ),
            "behavioral_acceptance_passed": (
                bool(supported_pair_names)
                and all(
                    pair_summaries[name]["sequence_change_rate"] >= sequence_change_threshold
                    for name in supported_pair_names
                )
                and flank_summary["samples"] > 0
                and flank_summary["directional_following_rate"] >= flank_directional_threshold
            ),
            "material_distribution_sensitivity_passed": (
                bool(supported_pair_names)
                and all(
                    pair_summaries[name]["distribution_change_rate"] is not None
                    and pair_summaries[name]["distribution_change_rate"] >= distribution_change_threshold
                    for name in supported_pair_names
                )
            ),
            "flank_conditional_head_sensitivity_passed": (
                flank_summary["samples"] > 0
                and flank_summary["conditional_distribution_change_rate"] is not None
                and flank_summary["conditional_distribution_change_rate"] >= distribution_change_threshold
            ),
            "ranged_preferred_teacher_coverage_passed": ranged_summary["samples"] > 0,
        },
        "limitations": [
            "This is a deterministic offline policy sensitivity test, not a closed-loop Minecraft outcome test.",
            "Each gameTime contributes at most one observation so generated Command variants do not inflate the sample count.",
            "The evaluator can compare action changes; it cannot prove melee suppression from action type alone because ATTACK_TARGET is equipment-routed by the game executor.",
            "Ranged-preferred sensitivity is out-of-distribution when the BC dataset contains no ranged-equipped teacher examples.",
            "Run live-world validation before treating the acceptance gate as passed.",
        ],
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="held-out command-capable observation dataset")
    parser.add_argument("--sample-index", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--validation-only", action="store_true", help="Select only indices from the episode-held-out validation split")
    parser.add_argument("--validation-ratio", type=float, default=0.33)
    parser.add_argument("--episode-gap-ticks", type=int, default=1200)
    parser.add_argument("--max-samples", type=int, default=32, help="Maximum unique gameTime observations; 0 means all")
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    report = run_swap_test(
        args.checkpoint, args.dataset, args.sample_index, args.seed, args.device,
        args.validation_only, args.validation_ratio, args.episode_gap_ticks,
        args.max_samples,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is None:
        print(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"saved_report={args.output}")


if __name__ == "__main__":
    main()
