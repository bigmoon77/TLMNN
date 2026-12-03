#!/usr/bin/env python3
"""Upgrade a legacy combat checkpoint with a zero-gated recent-history path."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any

import torch

from checkpoint_metadata import resolve_checkpoint_version
from checkpoint_upgrade import upgrade_checkpoint_for_recent_history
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


def upgrade_file(checkpoint_path: Path, output_path: Path | None, in_place: bool) -> None:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if in_place and output_path is not None:
        raise ValueError("--output cannot be combined with --in-place")
    if not in_place and output_path is None:
        raise ValueError("--output is required unless --in-place is specified")

    checkpoint = load_checkpoint(checkpoint_path)
    resolve_checkpoint_version(checkpoint)
    upgraded, changed = upgrade_checkpoint_for_recent_history(checkpoint)
    if not changed:
        print("checkpoint_already_supports_recent_history=true", flush=True)
        return

    if in_place:
        backup_path = checkpoint_path.with_suffix(
            checkpoint_path.suffix + ".pre_recent_history.bak"
        )
        if backup_path.exists():
            raise FileExistsError(f"refusing to overwrite existing backup: {backup_path}")
        temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
        try:
            save_verified_checkpoint(upgraded, temporary_path)
            shutil.copy2(checkpoint_path, backup_path)
            os.replace(temporary_path, checkpoint_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        destination = checkpoint_path
        print(f"backup={backup_path}", flush=True)
    else:
        if output_path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {output_path}")
        save_verified_checkpoint(upgraded, output_path)
        destination = output_path

    print(
        f"upgraded_checkpoint={destination} "
        f"history_entries=10 history_features=16 "
        f"gate={float(upgraded['model_state_dict']['recent_history_gate'])} "
        f"requires_reinforce_finetuning=true",
        flush=True,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--in-place", action="store_true")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    upgrade_file(args.checkpoint, args.output, args.in_place)


if __name__ == "__main__":
    main()
