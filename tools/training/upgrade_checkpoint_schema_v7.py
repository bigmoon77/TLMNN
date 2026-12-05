#!/usr/bin/env python3
"""Migrate a v6 unified combat checkpoint to the v7 coordination schema."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch

from checkpoint_schema_upgrade import upgrade_checkpoint_to_schema_v7
from unified_combat_policy import UnifiedCombatPolicy


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_verified_checkpoint(checkpoint: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        torch.save(checkpoint, temporary_path)
        verified = load_checkpoint(temporary_path)
        model = UnifiedCombatPolicy(**verified["model_config"])
        model.load_state_dict(verified["model_state_dict"], strict=True)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def upgrade_file(checkpoint_path: Path, schema_path: Path, output_path: Path) -> None:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not schema_path.is_file():
        raise FileNotFoundError(schema_path)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_path}")

    import json

    schema_metadata = json.loads(schema_path.read_text(encoding="utf-8"))
    checkpoint = load_checkpoint(checkpoint_path)
    upgraded = upgrade_checkpoint_to_schema_v7(checkpoint, schema_metadata)
    save_verified_checkpoint(upgraded, output_path)

    print(f"source_checkpoint={checkpoint_path}", flush=True)
    print(f"upgraded_checkpoint={output_path}", flush=True)
    print(f"backup_required=false source_preserved=true", flush=True)
    print(
        "schema_version=7 "
        f"input_size={upgraded['model_config']['input_size']} "
        f"entity_features={upgraded['model_config']['entity_feature_count']} "
        f"history_entries={upgraded['recent_sequence_working_memory']['history_size']} "
        "requires_reinforce_finetuning=true",
        flush=True,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Output checkpoint path (defaults to the source filename with _v7)",
    )
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    output_path = args.output
    if output_path is None:
        output_path = args.checkpoint.with_name(
            args.checkpoint.stem.rsplit("_v", 1)[0] + "_v7" + args.checkpoint.suffix
        )
    upgrade_file(args.checkpoint, args.schema, output_path)


if __name__ == "__main__":
    main()
