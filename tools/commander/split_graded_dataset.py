"""Split an RL commander trajectory into graded dataset files.

The RL collection pass writes one trajectory decision row per arena decision
with ``scope``, ``episode``, ``tick`` and ``rewardComponents`` fields, while
``commander_episodes.jsonl`` stores the episode grade (S/A/B/C), terminal
reward components and reward v0 total. This tool joins those two files by
``(arena, episode)`` and writes one trajectory slice plus NN2 and Transformer
BC datasets per non-empty grade.

Usage:
  py tools/commander/split_graded_dataset.py \
      --trajectory run/commander_trajectory_rl.jsonl \
      --episodes run/commander_episodes.jsonl \
      --out-dir run/rl_graded
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

try:
    from export_dataset import (
        export_dataset, FEATURE_SCHEMA_V5, FEATURE_SCHEMA_V6,
    )
    from export_transformer_dataset import export_transformer_dataset, save_dataset
except ImportError:  # pragma: no cover
    from tools.commander.export_dataset import (
        export_dataset, FEATURE_SCHEMA_V5, FEATURE_SCHEMA_V6,
    )
    from tools.commander.export_transformer_dataset import (
        export_transformer_dataset, save_dataset,
    )

GRADES = ("S", "A", "B", "C")


def load_episode_grades(episodes_path: Path, since_tick: int | None = None):
    grades = {}
    episode_rows = []
    with episodes_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if since_tick is not None and int(row.get("tick", 0)) < since_tick:
                continue
            key = (row.get("arena"), row.get("episode"))
            grade = row.get("grade")
            if grade in GRADES:
                grades[key] = grade
            episode_rows.append(row)
    return grades, episode_rows


def split_trajectory(trajectory_path: Path, episodes_path: Path, out_dir: Path,
                     schema: str = FEATURE_SCHEMA_V6):
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    min_tick = None
    with trajectory_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            records.append(record)
            tick = record.get("tick")
            if isinstance(tick, (int, float)):
                min_tick = int(tick) if min_tick is None else min(min_tick, int(tick))
    grades, episode_rows = load_episode_grades(
        episodes_path, None if min_tick is None else min_tick - 100)
    grade_map = grades
    # Fallback for trajectories without an episode tag: match by scope and
    # tick inside the episode's [start, end] window.
    windows = defaultdict(list)
    for row in episode_rows:
        grade = row.get("grade")
        if grade not in GRADES:
            continue
        end = int(row.get("tick", 0))
        start = int(row.get("startTick", end - int(row.get("durationTicks", 0))))
        windows[(row.get("arena"), grade)].append((start, end))

    by_grade = defaultdict(list)
    ungraded = 0
    for record in records:
        key = (record.get("scope"), record.get("episode"))
        grade = grade_map.get(key)
        if grade is None:
            tick = int(record.get("tick", 0))
            scope = record.get("scope")
            for candidate in GRADES:
                if any(start <= tick <= end for start, end in windows.get((scope, candidate), [])):
                    grade = candidate
                    break
        if grade is None:
            ungraded += 1
            continue
        by_grade[grade].append(record)

    summary = {
        "trajectory": str(trajectory_path),
        "episodes": str(episodes_path),
        "total_decisions": len(records),
        "graded_decisions": {g: len(by_grade.get(g, [])) for g in GRADES},
        "ungraded_decisions": ungraded,
        "files": {},
    }
    for grade in GRADES:
        rows = by_grade.get(grade, [])
        if not rows:
            continue
        traj_out = out_dir / f"commander_trajectory_grade_{grade}.jsonl"
        with traj_out.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        nn2_out = out_dir / f"commander_nn2_grade_{grade}.json"
        nn2_dataset = export_dataset(traj_out, schema)
        nn2_out.write_text(json.dumps(nn2_dataset, ensure_ascii=False), encoding="utf-8")
        tf_out = out_dir / f"commander_transformer_grade_{grade}.npz"
        tf_dataset = export_transformer_dataset(traj_out)
        save_dataset(tf_dataset, tf_out)
        summary["files"][grade] = {
            "trajectory": str(traj_out),
            "decisions": len(rows),
            "nn2_samples": len(nn2_dataset["samples"]),
            "nn2_roles": nn2_dataset["role_distribution"],
            "transformer_samples": int(tf_dataset["meta"]["samples"]),
            "nn2_dataset": str(nn2_out),
            "transformer_dataset": str(tf_out),
        }

    completed = [row for row in episode_rows if row.get("grade") in GRADES]
    reward_summary = {}
    for grade in GRADES:
        rows = [row for row in completed if row.get("grade") == grade]
        if not rows:
            reward_summary[grade] = {"episodes": 0}
            continue
        rewards = [float(row.get("reward", 0.0)) for row in rows]
        components = defaultdict(list)
        for row in rows:
            comp = row.get("rewardComponents") or {}
            for key, value in comp.items():
                if isinstance(value, (int, float)) and key != "version":
                    components[key].append(float(value))
        reward_summary[grade] = {
            "episodes": len(rows),
            "wins": sum(1 for row in rows if row.get("result") == "win"),
            "losses": sum(1 for row in rows if row.get("result") == "loss"),
            "reward_mean": sum(rewards) / len(rewards),
            "reward_min": min(rewards),
            "reward_max": max(rewards),
            "components_mean": {
                k: sum(v) / len(v) for k, v in sorted(components.items())
            },
        }
    summary["episode_rewards"] = reward_summary
    (out_dir / "graded_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Split RL trajectory into graded datasets")
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--episodes", default="run/commander_episodes.jsonl")
    parser.add_argument("--out-dir", default="run/rl_graded")
    parser.add_argument("--schema", choices=[FEATURE_SCHEMA_V5, FEATURE_SCHEMA_V6],
                        default=FEATURE_SCHEMA_V6)
    args = parser.parse_args()
    summary = split_trajectory(Path(args.trajectory), Path(args.episodes),
                               Path(args.out_dir), args.schema)
    print("graded_decisions=" + json.dumps(summary["graded_decisions"]))
    print(f"ungraded_decisions={summary['ungraded_decisions']}")
    print("files=" + json.dumps({
        grade: info["nn2_samples"] for grade, info in summary["files"].items()
    }))
    print(f"wrote {Path(args.out_dir) / 'graded_summary.json'}")


if __name__ == "__main__":
    main()
