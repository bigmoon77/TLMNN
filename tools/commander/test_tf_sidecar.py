"""Unit tests for the Transformer commander TCP sidecar."""
from __future__ import annotations

import json
import socket
import struct
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformer_commander_model import (  # noqa: E402
    TransformerCommanderModel, TOKEN_COUNT, CONTENT_DIM, POS_DIM, TOKEN_TYPES,
    MAX_MAIDS, MAX_ENEMIES, MAX_CANDIDATES, ROLES,
)
import tf_sidecar  # noqa: E402


def send_raw(sock: socket.socket, payload: dict):
    body = json.dumps(payload).encode("utf-8")
    sock.sendall(struct.pack(">I", len(body)) + body)
    header = b""
    while len(header) < 4:
        chunk = sock.recv(4 - len(header))
        if not chunk:
            raise RuntimeError("connection closed")
        header += chunk
    (length,) = struct.unpack(">I", header)
    data = b""
    while len(data) < length:
        chunk = sock.recv(length - len(data))
        if not chunk:
            raise RuntimeError("connection closed")
        data += chunk
    return json.loads(data.decode("utf-8"))


def random_observation(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    content = rng.random((TOKEN_COUNT, CONTENT_DIM)).astype(np.float32)
    pos = (rng.random((TOKEN_COUNT, POS_DIM)) * 2.0 - 1.0).astype(np.float32)
    mask = np.ones(TOKEN_COUNT, dtype=bool)
    return {
        "content": content.tolist(),
        "pos": pos.tolist(),
        "types": TOKEN_TYPES.tolist(),
        "mask": mask.tolist(),
    }


class TfSidecarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = TransformerCommanderModel(
            d_model=16, layers=1, heads=2, ffn=32,
            role_count=len(ROLES), seed=7, dtype=np.float32)
        cls.server = tf_sidecar.build_server("127.0.0.1", 0, cls.model)
        cls.port = int(cls.server.server_address[1])
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def connect(self):
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock

    def test_batch_matches_direct_forward(self):
        obs1 = random_observation(1)
        obs2 = random_observation(2)
        with self.connect() as sock:
            response = send_raw(sock, {"id": 42, "observations": [obs1, obs2]})
        self.assertEqual(response["id"], 42)
        self.assertEqual(response["batch_size"], 2)
        self.assertEqual(len(response["results"]), 2)
        self.assertGreaterEqual(response["compute_ms"], 0.0)
        content = np.stack([np.asarray(o["content"], np.float32) for o in (obs1, obs2)])
        pos = np.stack([np.asarray(o["pos"], np.float32) for o in (obs1, obs2)])
        mask = np.ones((2, TOKEN_COUNT), dtype=bool)
        direct = self.model.forward(content, pos, TOKEN_TYPES, mask)
        for index, result in enumerate(response["results"]):
            np.testing.assert_allclose(
                result["role_logits"], direct["role_logits"][index], atol=1e-5)
            np.testing.assert_allclose(
                result["enemy_logits"], direct["enemy_logits"][index], atol=1e-5)
            np.testing.assert_allclose(
                result["candidate_logits"], direct["candidate_logits"][index], atol=1e-5)
            self.assertAlmostEqual(result["value"], float(direct["value"][index]), places=5)
            self.assertEqual(len(result["role"]), MAX_MAIDS)
            self.assertEqual(len(result["enemy"]), MAX_MAIDS)
            self.assertEqual(len(result["candidate"]), MAX_MAIDS)
            self.assertEqual(len(result["enemy_logits"]), MAX_MAIDS)
            self.assertEqual(len(result["enemy_logits"][0]), MAX_ENEMIES + 1)
            self.assertEqual(len(result["candidate_logits"]), MAX_MAIDS)
            self.assertEqual(len(result["candidate_logits"][0]), MAX_CANDIDATES)

    def test_invalid_request_keeps_connection_usable(self):
        obs = random_observation(3)
        bad = dict(obs)
        bad["content"] = obs["content"][:-1]
        with self.connect() as sock:
            error = send_raw(sock, {"id": 7, "observations": [bad]})
            self.assertIn("error", error)
            self.assertEqual(error["id"], 7)
            ok = send_raw(sock, {"id": 8, "observations": [obs]})
            self.assertEqual(ok["id"], 8)
            self.assertEqual(len(ok["results"]), 1)

    def test_empty_observations_rejected(self):
        with self.connect() as sock:
            error = send_raw(sock, {"id": 9, "observations": []})
        self.assertIn("error", error)


if __name__ == "__main__":
    unittest.main()
