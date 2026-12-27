"""Fixed-input Python/Java numeric parity test for Transformer commander v1.

Builds (or reuses) a fixed JSON fixture, runs Python forward with the trained
weights, invokes the Java model through Gradle's runTransformerParity task, and
compares role/enemy/candidate logits and value outputs.

Usage:
  py tools/commander/check_transformer_parity.py \
      --weights run/commander_transformer_weights.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformer_commander_model import (  # noqa: E402
    TransformerCommanderModel, TOKEN_COUNT, CONTENT_DIM, POS_DIM, TOKEN_TYPES,
    MAX_MAIDS, MAX_ENEMIES, MAX_CANDIDATES, MAID_START, ENEMY_START,
    CANDIDATE_START,
)


def make_fixture(seed: int = 12345) -> dict:
    rng = np.random.default_rng(seed)
    content = rng.random((TOKEN_COUNT, CONTENT_DIM)).astype(np.float32)
    pos = (rng.random((TOKEN_COUNT, POS_DIM)) * 2.0 - 1.0).astype(np.float32)
    mask = np.ones(TOKEN_COUNT, dtype=bool)
    # Pad realistic slots: 3 maids valid, 5 enemies valid (3 padded), all 16
    # spatial tokens valid, 40 candidate cells valid (8 padded).
    mask[ENEMY_START + 5:ENEMY_START + MAX_ENEMIES] = False
    content[ENEMY_START + 5:ENEMY_START + MAX_ENEMIES, :] = 0.0
    pos[ENEMY_START + 5:ENEMY_START + MAX_ENEMIES, :] = 0.0
    mask[CANDIDATE_START + 40:CANDIDATE_START + MAX_CANDIDATES] = False
    content[CANDIDATE_START + 40:CANDIDATE_START + MAX_CANDIDATES, :] = 0.0
    pos[CANDIDATE_START + 40:CANDIDATE_START + MAX_CANDIDATES, :] = 0.0
    return {
        "seed": seed,
        "content": content.tolist(),
        "pos": pos.tolist(),
        "types": TOKEN_TYPES.tolist(),
        "mask": mask.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Python/Java Transformer commander parity test")
    parser.add_argument("--weights", default="run/commander_transformer_weights.json")
    parser.add_argument("--fixture", default="tools/commander/transformer_parity_fixture.json")
    parser.add_argument("--java-output", default="run/transformer_parity_java.json")
    parser.add_argument("--tol", type=float, default=2e-3,
                        help="maximum absolute difference tolerance")
    parser.add_argument("--regenerate-fixture", action="store_true")
    args = parser.parse_args()

    fixture_path = Path(args.fixture)
    if args.regenerate_fixture or not fixture_path.exists():
        fixture_path.parent.mkdir(parents=True, exist_ok=True)
        fixture_path.write_text(json.dumps(make_fixture()), encoding="utf-8")
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    content = np.asarray(fixture["content"], dtype=np.float32)[None, :, :]
    pos = np.asarray(fixture["pos"], dtype=np.float32)[None, :, :]
    types = np.asarray(fixture["types"], dtype=np.int64)
    mask = np.asarray(fixture["mask"], dtype=bool)[None, :]
    model = TransformerCommanderModel.load_weights(args.weights, dtype=np.float64)
    out = model.forward(content, pos, types, mask)
    python_out = {
        "role_logits": out["role_logits"][0].tolist(),
        "enemy_logits": out["enemy_logits"][0].tolist(),
        "candidate_logits": out["candidate_logits"][0].tolist(),
        "value": float(out["value"][0]),
    }
    java_output = Path(args.java_output)
    java_output.parent.mkdir(parents=True, exist_ok=True)
    gradle = "gradlew.bat" if os.name == "nt" else "./gradlew"
    cmd = [
        gradle, "runTransformerParity", "--console=plain",
        f"-PparityArgs={Path(args.weights).as_posix()} {fixture_path.as_posix()} {java_output.as_posix()}",
    ]
    env = dict(os.environ)
    if os.name == "nt" and "JAVA_HOME" not in env and Path("C:/code/jdk17").exists():
        env["JAVA_HOME"] = "C:/code/jdk17"
    subprocess.run(cmd, check=True, env=env, cwd=Path(__file__).resolve().parents[2])
    java_out = json.loads(java_output.read_text(encoding="utf-8"))
    max_diff = 0.0
    for key in ("role_logits", "enemy_logits", "candidate_logits"):
        py_arr = np.asarray(python_out[key], dtype=np.float64)
        java_arr = np.asarray(java_out[key], dtype=np.float64)
        diff = float(np.max(np.abs(py_arr - java_arr)))
        max_diff = max(max_diff, diff)
        print(f"{key} max_abs_diff={diff:.8g} shape={py_arr.shape}")
    value_diff = abs(python_out["value"] - float(java_out["value"]))
    max_diff = max(max_diff, value_diff)
    print(f"value max_abs_diff={value_diff:.8g}")
    print(f"max_abs_diff={max_diff:.8g} tolerance={args.tol}")
    if max_diff > args.tol:
        raise SystemExit(f"PARITY FAILED: {max_diff} > {args.tol}")
    print("PARITY OK")


if __name__ == "__main__":
    main()
