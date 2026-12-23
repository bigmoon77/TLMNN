"""Step 0: fixed-condition re-scoring of saved commander policies.

Runs all 33 non-boss ResurrectTF arena-row enemies with the tier-1 loadout
(m16a1 + m1911, greedy, 40-tick decisions) and stops each policy only after
every enemy arena has completed the shared per-arena quota (not a wall-clock
cut).  Reuses the existing arena row / episode / stats path; does not train.
"""
from __future__ import annotations

import argparse
import json
import shutil
import socket
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r"C:\code\TLMNN-commander")
RUN = ROOT / "run"
WORK = Path(r"C:\AIWorkspace")
EPISODES = RUN / "commander_episodes.jsonl"
STATS = RUN / "commander_stats.json"
SERVERCONFIG = RUN / "world" / "serverconfig" / "maidmind-server.toml"

DRIVER_LOG = WORK / "step0_driver.log"
CMDS_LOG = WORK / "step0_commands.log"
PHASES_OUT = WORK / "step0_phases.json"
SERVER_LOG = WORK / "step0_server.log"
CONFIG_BACKUP = WORK / "step0_maidmind-server.toml.backup"

sys.path.insert(0, str(ROOT / "tools" / "commander"))
from curriculum import ALL_ENEMY_KINDS  # noqa: E402

POLICIES = [
    ("baseline", "commander_weights2_v5_no_lethal_128_nohist_ppo_init.json"),
    ("r1", "rewardv1_r1.json"),
    ("r2", "rewardv1_r2.json"),
    ("r3", "rewardv1_r3.json"),
    ("r4", "rewardv1_r4.json"),
    ("rule", None),
]

START_Z = 120000
Z_STRIDE = 2000
LOADOUT = "tier1"
TANK_TYPES = [
    "resurrecttf:t_s_ftank",
    "resurrecttf:t_s_fkinzhal",
    "resurrecttf:tank1",
    "resurrecttf:tank2",
]


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def log(text: str, path: Path | None = None):
    line = f"[{now_str()}] {text}"
    with (path or DRIVER_LOG).open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def send_packet(sock, rid, typ, payload):
    data = struct.pack("<ii", rid, typ) + payload.encode() + b"\x00\x00"
    sock.sendall(struct.pack("<i", len(data)) + data)
    raw = b""
    while len(raw) < 4:
        chunk = sock.recv(4 - len(raw))
        if not chunk:
            raise ConnectionError("rcon closed")
        raw += chunk
    ln = struct.unpack("<i", raw)[0]
    buf = b""
    while len(buf) < ln:
        chunk = sock.recv(ln - len(buf))
        if not chunk:
            raise ConnectionError("rcon closed")
        buf += chunk
    return buf[8:-2].decode(errors="replace")


def rcon(cmd: str) -> str:
    before = now_str()
    last_err = None
    for _ in range(3):
        try:
            with socket.create_connection(("127.0.0.1", 25575), timeout=30) as s:
                send_packet(s, 1, 3, "maidmind-phase0")
                resp = send_packet(s, 2, 2, cmd)
            break
        except OSError as exc:
            last_err = exc
            time.sleep(2)
    else:
        raise ConnectionError(f"rcon failed: {last_err}")
    after = now_str()
    with CMDS_LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{before} -> {after}] {cmd}\n{resp}\n\n")
    log(f"RCON {cmd} -> {resp.strip()[:200]}")
    return resp


class EpisodeTail:
    """Incremental line counter over the append-only episode log."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.line_no = 0
        self.partial = b""
        self.counts = {}

    def reset_to_eof(self):
        self.offset = self.path.stat().st_size
        self.line_no = self._count_lines()
        self.partial = b""
        self.counts = {}

    def _count_lines(self) -> int:
        with self.path.open("rb") as f:
            return sum(1 for line in f if line.strip())

    def poll(self):
        with self.path.open("rb") as f:
            f.seek(self.offset)
            data = f.read()
        self.offset += len(data)
        if not data:
            return
        data = self.partial + data
        lines = data.split(b"\n")
        self.partial = lines.pop()
        for raw in lines:
            if not raw.strip():
                continue
            row = json.loads(raw.decode("utf-8"))
            enemy = str(row.get("enemyType", "?"))
            self.counts[enemy] = self.counts.get(enemy, 0) + 1
            self.line_no += 1

    def total(self) -> int:
        return sum(self.counts.values())


def enable_stall_breaker():
    text = SERVERCONFIG.read_text(encoding="utf-8")
    if "commander_stall_breaker_enabled = true" in text:
        log("commander_stall_breaker_enabled already true")
        return
    if "commander_stall_breaker_enabled = false" not in text:
        raise SystemExit("expected commander_stall_breaker_enabled=false in server config")
    if not CONFIG_BACKUP.exists():
        shutil.copyfile(SERVERCONFIG, CONFIG_BACKUP)
        log(f"backed up {SERVERCONFIG} -> {CONFIG_BACKUP}")
    SERVERCONFIG.write_text(
        text.replace("commander_stall_breaker_enabled = false",
                     "commander_stall_breaker_enabled = true"),
        encoding="utf-8")
    log("enabled commander_stall_breaker_enabled=true for step0 evaluation")


def restore_stall_breaker():
    if CONFIG_BACKUP.exists():
        shutil.copyfile(CONFIG_BACKUP, SERVERCONFIG)
        CONFIG_BACKUP.unlink()
        log("restored original maidmind-server.toml (stall breaker false)")


def wait_rcon(timeout=240):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", 25575), timeout=3):
                log("RCON reachable")
                return
        except OSError:
            time.sleep(2)
    raise SystemExit("RCON not reachable within timeout")


def count_file_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


def snapshot_stats(name: str):
    before = RUN / f"step0_{name}_before_stats.json"
    after = RUN / f"step0_{name}_after_stats.json"
    shutil.copyfile(STATS, before)
    return before.name, after.name


def run_policy(name, weights, index, quota, max_seconds):
    z = START_Z + index * Z_STRIDE
    rcon("maidmind commander arena stop")
    time.sleep(3)
    tail = EpisodeTail(EPISODES)
    tail.reset_to_eof()
    ep_before = tail.line_no
    before_stats, after_stats = snapshot_stats(name)
    start_time = now_str()
    log(f"PHASE {name} start weights={weights} z={z} quota={quota} "
        f"ep_before={ep_before} max_seconds={max_seconds}")
    rcon(f"execute positioned 0 -60 {z} run maidmind commander arena row {LOADOUT}")
    time.sleep(3)
    if weights is None:
        rcon("maidmind commander auto on")
    else:
        rcon(f"maidmind commander auto nn2 40 {weights}")
    enable_time = now_str()
    t0 = time.time()
    last_log = 0.0
    reached_at = None
    while True:
        time.sleep(5)
        tail.poll()
        elapsed = time.time() - t0
        counts = tail.counts
        per = [counts.get(enemy, 0) for enemy in ALL_ENEMY_KINDS]
        minimum = min(per)
        if minimum >= quota:
            reached_at = now_str()
            log(f"PHASE {name} QUOTA reached elapsed={elapsed:.1f}s total={tail.total()}")
            break
        if elapsed >= max_seconds:
            log(f"PHASE {name} TIME CAP elapsed={elapsed:.1f}s min={minimum}")
            break
        if elapsed - last_log >= 30:
            last_log = elapsed
            slow = sorted(((counts.get(enemy, 0), enemy.split(":")[-1])
                           for enemy in ALL_ENEMY_KINDS))[:6]
            log(f"PHASE {name} progress elapsed={elapsed:.0f}s total={tail.total()} "
                f"min={minimum} slow={slow}")
    tail.poll()
    stop_time = now_str()
    rcon("maidmind commander arena stop")
    time.sleep(3)
    tail.poll()
    shutil.copyfile(STATS, RUN / after_stats)
    ep_after = tail.line_no
    elapsed = time.time() - t0
    counts = dict(tail.counts)
    meta = {
        "name": name,
        "weights": weights,
        "z": z,
        "quota": quota,
        "start": start_time,
        "enable": enable_time,
        "stop": stop_time,
        "quota_reached_at": reached_at,
        "elapsed_seconds": elapsed,
        "ep_before": ep_before,
        "ep_after": ep_after,
        "before_stats": before_stats,
        "after_stats": after_stats,
        "counts": {enemy: counts.get(enemy, 0) for enemy in ALL_ENEMY_KINDS},
        "total": sum(counts.values()),
        "min_count": min(counts.get(enemy, 0) for enemy in ALL_ENEMY_KINDS),
    }
    log(f"PHASE {name} done eps={ep_before}->{ep_after} total={meta['total']} "
        f"min={meta['min_count']} elapsed={elapsed:.1f}s reached={reached_at is not None}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quota", type=int, default=15)
    ap.add_argument("--max-seconds", type=float, default=2400.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--no-stop", action="store_true")
    args = ap.parse_args()
    DRIVER_LOG.write_text("", encoding="utf-8")
    CMDS_LOG.write_text("", encoding="utf-8")
    log(f"STEP0 start quota={args.quota} max_seconds={args.max_seconds} "
        f"policies={[p[0] for p in POLICIES]}")
    enable_stall_breaker()
    wait_rcon()
    time.sleep(5)
    phases = []
    phases_path = PHASES_OUT
    if args.only and phases_path.exists():
        phases = json.loads(phases_path.read_text(encoding="utf-8"))
    try:
        for i, (name, weights) in enumerate(POLICIES):
            if args.only and name not in args.only.split(","):
                continue
            meta = run_policy(name, weights, i, args.quota, args.max_seconds)
            phases = [p for p in phases if p.get("name") != name] + [meta]
            phases_path.write_text(json.dumps(phases, indent=2), encoding="utf-8")
        if args.no_stop:
            log("STEP0 smoke done (--no-stop: server left running)")
            return
        log("STEP0 all phases done; saving and stopping server")
        rcon("save-all")
        time.sleep(2)
        rcon("stop")
        log("STEP0 server stop sent")
    finally:
        if not args.no_stop:
            # Server may still be shutting down; restore config after stop has been read.
            time.sleep(5)
            restore_stall_breaker()
    log("STEP0 orchestrator finished")


if __name__ == "__main__":
    main()
