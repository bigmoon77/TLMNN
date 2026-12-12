"""Create a deterministic, time-spread subset of real combat observations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def sample_observations(
    input_path: Path,
    output_path: Path,
    every: int = 40,
    offset: int = 20,
    max_records: int = 0,
) -> dict[str, Any]:
    if every < 1:
        raise ValueError("every must be positive")
    if not 0 <= offset < every:
        raise ValueError("offset must be within [0, every)")
    if max_records < 0:
        raise ValueError("max_records must be non-negative")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("sample output must not overwrite the source JSONL")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines_read = 0
    selected = 0
    first_game_time = None
    last_game_time = None
    with input_path.open("r", encoding="utf-8") as reader, output_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as writer:
        for line_number, line in enumerate(reader):
            lines_read += 1
            if line_number % every != offset or not line.strip():
                continue
            record = json.loads(line)
            game_time = int(record["experience"]["gameTime"])
            writer.write(line.rstrip("\r\n") + "\n")
            selected += 1
            if first_game_time is None:
                first_game_time = game_time
            last_game_time = game_time
            if max_records > 0 and selected >= max_records:
                break

    return {
        "input": str(input_path),
        "output": str(output_path),
        "lines_read": lines_read,
        "selected_records": selected,
        "sampling_interval": every,
        "sampling_offset": offset,
        "first_game_time": first_game_time,
        "last_game_time": last_game_time,
        "output_bytes": output_path.stat().st_size,
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--every", type=int, default=40)
    parser.add_argument("--offset", type=int, default=20)
    parser.add_argument("--max-records", type=int, default=0)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    print(json.dumps(
        sample_observations(
            args.input, args.output, args.every, args.offset, args.max_records
        ),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
