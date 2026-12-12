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
from command_schema import encode_command
from unified_combat_policy import (
    SequenceDataset,
    UnifiedCombatPolicy,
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
        max_steps=8,
        stochastic=False,
        recent_history=inputs["recent_history"],
        command_ids=torch.tensor([command_ids], dtype=torch.long, device=inputs["states"].device),
        command_values=torch.tensor([command_values], dtype=torch.float32, device=inputs["states"].device),
    )
    diagnostics = model.last_generation_diagnostics[0]
    return generated, diagnostics


def _find_target_slot(dataset: SequenceDataset, sample_index: int) -> int:
    row_types = dataset.entity_type_indices[sample_index]
    # The default entity feature layout places allied at offset 9, after present and eight values.
    maid_features = int(dataset.maid_feature_count) if hasattr(dataset, "maid_feature_count") else None
    if maid_features is None:
        # Model feature layout is fixed by the dataset feature schema; this fallback is refined by caller.
        raise ValueError("dataset feature layout is required to resolve a hostile target slot")
    entity_feature_count = int(dataset.entity_feature_count) if hasattr(dataset, "entity_feature_count") else 16
    for slot in range(min(32, len(row_types))):
        if row_types[slot] <= 0:
            continue
        allied_index = maid_features + slot * entity_feature_count + 1 + 8
        if allied_index < dataset.states.shape[1] and dataset.states[sample_index, allied_index] < 0.5:
            return slot
    raise ValueError("evaluation observation has no non-allied entity target")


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
    length = max(0.5, (target_x * target_x + target_z * target_z) ** 0.5)
    left = (
        max(-8, min(8, round(target_x - target_z / length * 3.0))),
        max(-8, min(8, round(target_z + target_x / length * 3.0))),
    )
    right = (
        max(-8, min(8, round(target_x + target_z / length * 3.0))),
        max(-8, min(8, round(target_z - target_x / length * 3.0))),
    )
    return retreat_goal, (left, right)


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
        _, validation_indices, _, _ = split_by_combat_episode(
            dataset.game_times, validation_ratio, seed, episode_gap_ticks
        )
        candidates = [sample_index] if sample_index is not None else validation_indices
        if sample_index is not None and sample_index not in validation_indices:
            raise ValueError("sample-index is not in the held-out validation split")
    else:
        candidates = [sample_index] if sample_index is not None else list(range(len(dataset)))

    # Each source observation creates several Command variants at the same gameTime.
    # Evaluate one representative row per gameTime so variants never inflate the sample count.
    grouped_candidates: dict[int, list[int]] = {}
    for candidate in candidates:
        index = int(candidate)
        grouped_candidates.setdefault(int(dataset.game_times[index]), []).append(index)
    candidate_groups = list(grouped_candidates.values())
    if max_samples > 0:
        candidate_groups = candidate_groups[:max_samples]

    selected_samples: list[tuple[int, int]] = []
    skipped_without_target = 0
    for candidate_group in candidate_groups:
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
            "probability_max_abs_diffs": [],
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
            sequence_a, diagnostics_a = _generate(model, inputs, command_a, seed)
            sequence_b, diagnostics_b = _generate(model, inputs, command_b, seed)
            first_a = _first_action(sequence_a)
            first_b = _first_action(sequence_b)
            probabilities_a = diagnostics_a[0]["actionTypeProbabilities"]
            probabilities_b = diagnostics_b[0]["actionTypeProbabilities"]
            probability_diffs_by_step = []
            for step_index in range(min(len(diagnostics_a), len(diagnostics_b))):
                step_probabilities_a = diagnostics_a[step_index]["actionTypeProbabilities"]
                step_probabilities_b = diagnostics_b[step_index]["actionTypeProbabilities"]
                probability_diffs_by_step.append(max(
                    abs(float(first) - float(second))
                    for first, second in zip(step_probabilities_a, step_probabilities_b)
                ))
            first_step_probability_max_abs_diff = (
                probability_diffs_by_step[0] if probability_diffs_by_step else 0.0
            )
            probability_max_abs_diff = max(probability_diffs_by_step, default=0.0)
            sequence_changed = sequence_a != sequence_b
            probability_changed = probability_max_abs_diff >= 1.0e-2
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
                "sequence_a": sequence_a,
                "sequence_b": sequence_b,
            }
            aggregate = pair_aggregates[pair_name]
            aggregate["samples"] += 1
            aggregate["first_action_changed"] += int(first_a != first_b)
            aggregate["sequence_changed"] += int(sequence_changed)
            aggregate["probability_distribution_changed"] += int(probability_changed)
            aggregate["probability_max_abs_diffs"].append(probability_max_abs_diff)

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
        pair_summaries[pair_name] = {
            "samples": sample_total,
            "first_action_changed": int(aggregate["first_action_changed"]),
            "sequence_changed": int(aggregate["sequence_changed"]),
            "probability_distribution_changed": int(
                aggregate["probability_distribution_changed"]
            ),
            "sequence_change_rate": (
                float(aggregate["sequence_changed"]) / sample_total if sample_total else 0.0
            ),
            "distribution_change_rate": (
                float(aggregate["probability_distribution_changed"]) / sample_total
                if sample_total else 0.0
            ),
            "mean_probability_max_abs_diff": (
                float(sum(diffs) / len(diffs)) if diffs else 0.0
            ),
            "max_probability_max_abs_diff": max(diffs, default=0.0),
        }

    total_pairs = sum(item["samples"] for item in pair_summaries.values())
    changed_sequences = sum(item["sequence_changed"] for item in pair_summaries.values())
    changed_distributions = sum(
        item["probability_distribution_changed"] for item in pair_summaries.values()
    )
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
            "behavioral_acceptance_passed": all(
                item["sequence_change_rate"] == 1.0 for item in pair_summaries.values()
            ),
            "material_distribution_sensitivity_passed": all(
                item["distribution_change_rate"] == 1.0 for item in pair_summaries.values()
            ),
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
