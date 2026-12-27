"""Persistent Python inference sidecar for the Transformer commander v1.

Loads ``commander_transformer_weights.json`` once and serves the same NumPy
forward pass as ``transformer_commander_model.py`` over a localhost TCP socket.
Framing is a 4-byte big-endian unsigned payload length followed by a UTF-8 JSON
message:

  request  {"id": <int>, "observations": [
              {"content": [76][96], "pos": [76][6],
               "types": [76] (optional), "mask": [76]}, ...]}
  response {"id": <int>, "batch_size": N, "prep_ms": ..., "compute_ms": ...,
            "results": [{"role_logits": [3][R], "enemy_logits": [3][9],
                         "candidate_logits": [3][48], "value": scalar,
                         "role": [3], "enemy": [3], "candidate": [3]}, ...]}
           or {"id": <int>, "error": "..."}

One request may carry multiple arena observations; they are stacked and run in
shared NumPy model passes. The socket only carries numeric tensors: it never
accesses Minecraft world state or chooses commands.

Manual start:
  py tools/commander/tf_sidecar.py --weights run/commander_transformer_weights.json --port 47113
"""
from __future__ import annotations

import argparse
import json
import socket
import socketserver
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformer_commander_model import (  # noqa: E402
    TransformerCommanderModel, TOKEN_COUNT, CONTENT_DIM, POS_DIM,
    MAX_MAIDS, MAX_ENEMIES, MAX_CANDIDATES, TOKEN_TYPES,
)

DEFAULT_PORT = 47113
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
HEADER_BYTES = 4


def _recv_exact(conn: socket.socket, length: int) -> bytes | None:
    chunks = []
    remaining = length
    while remaining > 0:
        chunk = conn.recv(min(remaining, 65536))
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _send_message(conn: socket.socket, payload: dict) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    conn.sendall(struct.pack(">I", len(body)) + body)


def _load_model(weights_path: Path, dtype_name: str) -> TransformerCommanderModel:
    data = json.loads(Path(weights_path).read_text(encoding="utf-8"))
    schema = data.get("schema")
    if schema != "commander_transformer_v1":
        raise ValueError(f"unsupported transformer schema: {schema!r}")
    dtype = np.float32 if dtype_name == "float32" else np.float64
    return TransformerCommanderModel.from_weights_dict(data, dtype=dtype)


def _prepare_batch(payload: dict, max_batch: int):
    if not isinstance(payload, dict):
        raise ValueError("request must be a JSON object")
    request_id = payload.get("id")
    observations = payload.get("observations")
    if not isinstance(observations, list) or not observations:
        raise ValueError("request must contain a non-empty observations array")
    if len(observations) > max_batch:
        raise ValueError(f"batch size {len(observations)} exceeds maximum {max_batch}")
    count = len(observations)
    content = np.empty((count, TOKEN_COUNT, CONTENT_DIM), dtype=np.float32)
    pos = np.empty((count, TOKEN_COUNT, POS_DIM), dtype=np.float32)
    mask = np.empty((count, TOKEN_COUNT), dtype=bool)
    types = np.empty((count, TOKEN_COUNT), dtype=np.int64)
    for index, observation in enumerate(observations):
        if not isinstance(observation, dict):
            raise ValueError(f"observation {index} must be an object")
        content_row = np.asarray(observation.get("content"), dtype=np.float32)
        if content_row.shape != (TOKEN_COUNT, CONTENT_DIM):
            raise ValueError(
                f"observation {index} content shape {content_row.shape} "
                f"!= {(TOKEN_COUNT, CONTENT_DIM)}")
        pos_row = np.asarray(observation.get("pos"), dtype=np.float32)
        if pos_row.shape != (TOKEN_COUNT, POS_DIM):
            raise ValueError(
                f"observation {index} pos shape {pos_row.shape} "
                f"!= {(TOKEN_COUNT, POS_DIM)}")
        mask_row = np.asarray(observation.get("mask"), dtype=bool)
        if mask_row.shape != (TOKEN_COUNT,):
            raise ValueError(
                f"observation {index} mask shape {mask_row.shape} != {(TOKEN_COUNT,)}")
        raw_types = observation.get("types")
        if raw_types is None:
            types_row = TOKEN_TYPES
        else:
            types_row = np.asarray(raw_types, dtype=np.int64)
            if types_row.shape != (TOKEN_COUNT,):
                raise ValueError(
                    f"observation {index} types shape {types_row.shape} != {(TOKEN_COUNT,)}")
        if not np.isfinite(content_row).all() or not np.isfinite(pos_row).all():
            raise ValueError(f"observation {index} contains non-finite values")
        content[index] = content_row
        pos[index] = pos_row
        mask[index] = mask_row
        types[index] = types_row
    return request_id, content, pos, types, mask


def run_inference(model: TransformerCommanderModel, payload: dict,
                  lock: threading.Lock, max_batch: int = 256) -> dict:
    prep_start = time.perf_counter()
    request_id, content, pos, types, mask = _prepare_batch(payload, max_batch)
    prep_ms = (time.perf_counter() - prep_start) * 1000.0
    compute_start = time.perf_counter()
    with lock:
        outputs = model.forward(content, pos, types, mask)
    compute_ms = (time.perf_counter() - compute_start) * 1000.0
    total_ms = (time.perf_counter() - prep_start) * 1000.0
    role_logits = outputs["role_logits"]
    enemy_logits = outputs["enemy_logits"]
    candidate_logits = outputs["candidate_logits"]
    values = outputs["value"]
    results = []
    batch = int(content.shape[0])
    for index in range(batch):
        role = role_logits[index]
        enemy = enemy_logits[index]
        candidate = candidate_logits[index]
        results.append({
            "role_logits": role.tolist(),
            "enemy_logits": enemy.tolist(),
            "candidate_logits": candidate.tolist(),
            "value": float(values[index]),
            "role": [int(v) for v in role.argmax(axis=-1).tolist()],
            "enemy": [int(v) for v in enemy.argmax(axis=-1).tolist()],
            "candidate": [int(v) for v in candidate.argmax(axis=-1).tolist()],
        })
    return {
        "id": request_id,
        "batch_size": batch,
        "prep_ms": prep_ms,
        "compute_ms": compute_ms,
        "total_ms": total_ms,
        "results": results,
    }


class SidecarServer(socketserver.ThreadingTCPServer):
    # On Windows SO_REUSEADDR allows two listeners on the same port, so keep
    # exclusive binding there to make duplicate sidecar starts fail loudly.
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, address, model: TransformerCommanderModel,
                 max_batch: int = 256, verbose: bool = False):
        super().__init__(address, SidecarHandler)
        self.model = model
        self.model_lock = threading.Lock()
        self.max_batch = max_batch
        self.verbose = verbose


class SidecarHandler(socketserver.BaseRequestHandler):
    def handle(self):
        conn: socket.socket = self.request
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        server: SidecarServer = self.server
        while True:
            header = _recv_exact(conn, HEADER_BYTES)
            if header is None:
                return
            (length,) = struct.unpack(">I", header)
            if length == 0 or length > MAX_PAYLOAD_BYTES:
                _send_message(conn, {"error": f"invalid payload length {length}"})
                return
            body = _recv_exact(conn, length)
            if body is None:
                return
            request_id = None
            try:
                payload = json.loads(body.decode("utf-8"))
                if isinstance(payload, dict):
                    request_id = payload.get("id")
                response = run_inference(server.model, payload,
                                         server.model_lock, server.max_batch)
                if server.verbose:
                    print(
                        f"request id={response.get('id')} batch={response['batch_size']} "
                        f"prep_ms={response['prep_ms']:.3f} "
                        f"compute_ms={response['compute_ms']:.3f}",
                        flush=True)
                _send_message(conn, response)
            except Exception as exc:  # keep the connection framing intact
                try:
                    _send_message(conn, {"id": request_id, "error": str(exc)})
                except OSError:
                    return


def build_server(host: str, port: int, model: TransformerCommanderModel,
                 max_batch: int = 256, verbose: bool = False) -> SidecarServer:
    return SidecarServer((host, port), model, max_batch=max_batch, verbose=verbose)


def main():
    parser = argparse.ArgumentParser(description="Transformer commander Python inference sidecar")
    default_weights = Path(__file__).resolve().parent / "commander_transformer_weights.json"
    parser.add_argument("--weights", default=str(default_weights))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--max-batch", type=int, default=256)
    parser.add_argument("--ready-file", default=None,
                        help="optional path to write {host, port, pid} once listening")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    weights_path = Path(args.weights).resolve()
    load_start = time.perf_counter()
    model = _load_model(weights_path, args.dtype)
    load_ms = (time.perf_counter() - load_start) * 1000.0
    server = build_server(args.host, args.port, model,
                          max_batch=args.max_batch, verbose=args.verbose)
    actual_port = int(server.server_address[1])
    ready = {
        "host": server.server_address[0],
        "port": actual_port,
        "pid": __import__("os").getpid(),
        "weights": str(weights_path),
        "load_ms": round(load_ms, 3),
    }
    if args.ready_file:
        Path(args.ready_file).write_text(json.dumps(ready), encoding="utf-8")
    print(f"READY {json.dumps(ready)}", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
