import json
import tempfile
import unittest
from pathlib import Path

from split_graded_dataset import split_trajectory


def _record(scope="arena-1", episode=1, tick=1000, role="engage-ranged"):
    return {
        "schemaVersion": 2,
        "scope": scope,
        "episode": episode,
        "tick": tick,
        "centroid": [0.0, -60.0, 0.0],
        "enemies": 1,
        "target": "enemy-1",
        "enemyFeatures": [{
            "uuid": "enemy-1", "type": "resurrecttf:tm11", "ranged": True,
            "maxHealth": 40.0, "health": 40.0, "speed": 0.3,
            "distSquadCentroid": 8.0, "meleeDamage": 2.0, "attackDamage": 2.0,
            "weaponClassDamage": {"normal": 6.0, "beam": -1, "explosive": -1},
        }],
        "maids": [{
            "uuid": "maid-1", "pos": [1.0, -60.0, 2.0], "health": 10.0,
            "maxHealth": 20.0, "role": role, "order": "ATTACK",
            "dest": [17.0, -60.0, 2.0], "status": "EXECUTING",
            "mask": {"melee": True, "ranged": True, "defend": True,
                     "heal": False, "guard": True, "move": True, "hold": True},
            "nn2Features": [0.5] * 85,
            "nn2RiskFeatures": [0.0] * 8,
            "candidates": [{"cell": [1.0, 2.0], "reachable": True,
                            "rangedExposure": 0.25, "meleeThreat": 16.0,
                            "distEnemy": 8.0, "escapeExists": True,
                            "escapeTime": 0.0, "escapeExposure": 0.0,
                            "allyLineDistance": 16.0, "approachRisk": 0.0,
                            "lethalRisk": False}],
        }],
        "rewardComponents": {"version": "v0", "total": 0.0},
    }


class GradedDatasetTests(unittest.TestCase):
    def test_split_by_grade_and_reward_summary(self):
        records = [
            _record(scope="a", episode=1, tick=1000),
            _record(scope="a", episode=2, tick=2000),
            _record(scope="b", episode=1, tick=3000),
        ]
        episodes = [
            {"arena": "a", "episode": 1, "tick": 1050, "startTick": 900,
             "durationTicks": 150, "grade": "S", "result": "win", "reward": 12.5,
             "rewardComponents": {"outcome": 10.0, "time": -0.75, "total": 12.5}},
            {"arena": "a", "episode": 2, "tick": 2050, "startTick": 1900,
             "durationTicks": 150, "grade": "B", "result": "loss", "reward": -4.0,
             "rewardComponents": {"outcome": -10.0, "time": -0.75, "total": -4.0}},
            {"arena": "b", "episode": 1, "tick": 3050, "startTick": 2900,
             "durationTicks": 150, "grade": "C", "result": "loss", "reward": -11.0,
             "rewardComponents": {"outcome": -10.0, "time": -0.75, "total": -11.0}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "traj.jsonl"
            eps = root / "episodes.jsonl"
            traj.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            eps.write_text("\n".join(json.dumps(e) for e in episodes) + "\n", encoding="utf-8")
            summary = split_trajectory(traj, eps, root / "graded")
            self.assertEqual(summary["graded_decisions"], {"S": 1, "A": 0, "B": 1, "C": 1})
            self.assertEqual(summary["ungraded_decisions"], 0)
            self.assertTrue((root / "graded" / "commander_nn2_grade_S.json").exists())
            self.assertTrue((root / "graded" / "commander_transformer_grade_B.npz").exists())
            self.assertAlmostEqual(summary["episode_rewards"]["S"]["reward_mean"], 12.5)


if __name__ == "__main__":
    unittest.main()
