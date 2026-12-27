"""Fixed-fixture parity check for the Python Transformer sidecar.

Starts tf_sidecar.py on an ephemeral localhost port, sends the fixed parity
fixture (twice in one batch to exercise batching), and compares the sidecar
outputs against both the direct Python reference and the Java model output
through Gradle's runTransformerParity task.

Usage:
  py tools/commander/check_sidecar_parity.py --weights run/commander_transformer_weights.json
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformer_commander_model import (  # noqa: E402
    TransformerCommanderModel,
)


def send_message(sock: socket.socket, payload: dict) -> dict:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack(">I", len(body)) + body)
    header = b""
    while len(header) < 4:
        chunk = sock.recv(4 - len(header))
        if not chunk:
            raise RuntimeError("sidecar closed connection before response")
        header += chunk
    (length,) = struct.unpack(">I", header)
    data = b""
    while len(data) < length:
        chunk = sock.recv(length - len(data))
        if not chunk:
            raise RuntimeError("sidecar closed connection during response")
        data += chunk
    return json.loads(data.decode("utf-8"))


def wait_ready(ready_file: Path, process: subprocess.Popen, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if ready_file.exists():
            text = ready_file.read_text(encoding="utf-8").strip()
            if text:
                return json.loads(text)
        if process.poll() is not None:
            raise RuntimeError(f"sidecar exited early with code {process.returncode}")
        time.sleep(0.05)
    raise RuntimeError("timed out waiting for sidecar readiness")


def main():
    parser = argparse.ArgumentParser(description="Python sidecar numeric parity test")
    parser.add_argument("--weights", default="run/commander_transformer_weights.json")
    parser.add_argument("--fixture", default="tools/commander/transformer_parity_fixture.json")
    parser.add_argument("--java-output", default="run/transformer_sidecar_parity_java.json")
    parser.add_argument("--tol", type=float, default=2e-3)
    parser.add_argument("--skip-java", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    fixture_path = Path(args.fixture)
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    observation = {
        "content": fixture["content"],
        "pos": fixture["pos"],
        "types": fixture["types"],
        "mask": fixture["mask"],
    }
    python_model = TransformerCommanderModel.load_weights(args.weights, dtype=np.float64)
    content = np.asarray(fixture["content"], dtype=np.float32)[None, :, :]
    pos = np.asarray(fixture["pos"], dtype=np.float32)[None, :, :]
    types = np.asarray(fixture["types"], dtype=np.int64)
    mask = np.asarray(fixture["mask"], dtype=bool)[None, :]
    reference = python_model.forward(content, pos, types, mask)
    python_ref = {
        "role_logits": reference["role_logits"][0],
        "enemy_logits": reference["enemy_logits"][0],
        "candidate_logits": reference["candidate_logits"][0],
        "value": float(reference["value"][0]),
    }

    ready_file = Path("run") / f"tf_sidecar_ready_{os.getpid()}.json"
    ready_file.parent.mkdir(parents=True, exist_ok=True)
    ready_file.unlink(missing_ok=True)
    log_path = Path("run") / f"tf_sidecar_parity_{os.getpid()}.log"
    command = [
        sys.executable, str(Path(__file__).resolve().parent / "tf_sidecar.py"),
        "--weights", str(Path(args.weights).resolve()),
        "--host", "127.0.0.1", "--port", "0", "--dtype", "float32",
        "--ready-file", str(ready_file),
    ]
    process = None
    sidecar_out = None
    try:
        with log_path.open("wb") as log_file:
            process = subprocess.Popen(command, cwd=repo, stdout=log_file, stderr=subprocess.STDOUT)
            ready = wait_ready(ready_file, process)
            with socket.create_connection(("127.0.0.1", int(ready["port"])), timeout=10.0) as sock:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                response = send_message(
                    sock, {"id": 123, "observations": [observation, observation]})
        if "error" in response:
            raise RuntimeError(f"sidecar error: {response['error']}")
        results = response["results"]
        if len(results) != 2:
            raise RuntimeError(f"expected 2 batch results, got {len(results)}")
        sidecar_out = {
            "role_logits": np.asarray(results[0]["role_logits"], dtype=np.float64),
            "enemy_logits": np.asarray(results[0]["enemy_logits"], dtype=np.float64),
            "candidate_logits": np.asarray(results[0]["candidate_logits"], dtype=np.float64),
            "value": float(results[0]["value"]),
        }
        batch_diff = 0.0
        for key in ("role_logits", "enemy_logits", "candidate_logits"):
            batch_diff = max(batch_diff, float(np.max(np.abs(
                np.asarray(results[0][key]) - np.asarray(results[1][key])))))
        batch_diff = max(batch_diff, abs(float(results[0]["value"]) - float(results[1]["value"])))
        print(f"batch_consistency max_abs_diff={batch_diff:.8g}")
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        ready_file.unlink(missing_ok=True)

    max_py = 0.0
    for key in ("role_logits", "enemy_logits", "candidate_logits"):
        diff = float(np.max(np.abs(sidecar_out[key] - python_ref[key])))
        max_py = max(max_py, diff)
        print(f"sidecar_vs_python {key} max_abs_diff={diff:.8g}")
    value_diff = abs(sidecar_out["value"] - python_ref["value"])
    max_py = max(max_py, value_diff)
    print(f"sidecar_vs_python value max_abs_diff={value_diff:.8g}")
    print(f"sidecar_vs_python max_abs_diff={max_py:.8g}")

    max_java = 0.0
    if not args.skip_java:
        java_output = Path(args.java_output)
        java_output.parent.mkdir(parents=True, exist_ok=True)
        gradle = "gradlew.bat" if os.name == "nt" else "./gradlew"
        cmd = [
            gradle, "runTransformerParity", "--offline", "--console=plain",
            f"-PparityArgs={Path(args.weights).as_posix()} "
            f"{fixture_path.as_posix()} {java_output.as_posix()}",
        ]
        env = dict(os.environ)
        if os.name == "nt" and "JAVA_HOME" not in env and Path("C:/code/jdk17").exists():
            env["JAVA_HOME"] = "C:/code/jdk17"
        subprocess.run(cmd, check=True, env=env, cwd=repo)
        java_out = json.loads(java_output.read_text(encoding="utf-8"))
        for key in ("role_logits", "enemy_logits", "candidate_logits"):
            diff = float(np.max(np.abs(sidecar_out[key] - np.asarray(java_out[key]))))
            max_java = max(max_java, diff)
            print(f"sidecar_vs_java {key} max_abs_diff={diff:.8g}")
        value_diff = abs(sidecar_out["value"] - float(java_out["value"]))
        max_java = max(max_java, value_diff)
        print(f"sidecar_vs_java value max_abs_diff={value_diff:.8g}")
        print(f"sidecar_vs_java max_abs_diff={max_java:.8g}")

    worst = max(max_py, max_java)
    print(f"max_abs_diff={worst:.8g} tolerance={args.tol}")
    if worst > args.tol:
        raise SystemExit(f"SIDECAR PARITY FAILED: {worst} > {args.tol}")
    print("SIDECAR PARITY OK")


if __name__ == "__main__":
    main()
