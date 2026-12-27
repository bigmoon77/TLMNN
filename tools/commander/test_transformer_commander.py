"""Unit tests for Transformer commander v1 exporter and NumPy model."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformer_commander_model import (  # noqa: E402
    TransformerCommanderModel, TOKEN_COUNT, TOKEN_TYPES, MAX_MAIDS,
    MAX_ENEMIES, MAX_CANDIDATES, ROLES, COMMANDER_INDEX, MAID_START,
    ENEMY_START, SPATIAL_START, CANDIDATE_START, MAID_START,
)
from export_transformer_dataset import (  # noqa: E402
    build_tokens, build_labels, export_transformer_dataset,
)


def sample_record():
    maids = []
    for i in range(3):
        maids.append({
            "uuid": f"00000000-0000-0000-0000-00000000000{i}",
            "pos": [10.0 + i, -60.0, 20.0],
            "health": 20.0,
            "maxHealth": 26.0,
            "role": "engage-ranged" if i < 2 else "rally",
            "dest": [16.0, -60.0, 24.0] if i < 2 else None,
            "mask": {"melee": True, "ranged": True, "heal": True, "defend": True,
                     "guard": True, "move": True, "hold": True},
            "nn2Features": [0.5] * 85,
        })
    enemies = [{
        "uuid": "enemy-0", "type": "resurrecttf:tm05", "ranged": True,
        "maxHealth": 25.0, "health": 20.0, "speed": 0.32,
        "distSquadCentroid": 12.0, "pos": [40.0, -60.0, 30.0],
        "weaponClassDamage": {"normal": 12.0, "beam": -1, "explosive": -1},
        "attackDamage": 200.0, "meleeDamage": 200.0,
        "observedMeanDamage": 120.0, "observedMaxDamage": 200.0,
        "observedDamageHits": 3,
    }]
    regions = []
    for r in range(16):
        regions.append({"pos": [r * 2.0, -60.0, 0.0],
                        "features": [0.5, 0.25, 0.1, 0.4, 0.125, 0.333, 75.0]})
    candidates = []
    for k in range(4):
        candidates.append({
            "cell": [16.0 + k, -60.0, 24.0], "reachable": True,
            "exposure": 0.5, "rangedExposure": 0.25, "meleeThreat": -1.0,
            "distEnemy": 20.0, "escapeExists": True, "escapeTime": 20.0,
            "escapeExposure": 2.0, "exits": 3, "allyLineDistance": 5.0,
            "alliesAtRisk": 0, "losToTarget": k == 0,
            "approachRisk": 50.0, "lethalRisk": k == 0,
        })
    return {
        "centroid": [11.0, -60.0, 20.0], "target": "enemy-0",
        "enemies": 1, "maids": maids, "enemyFeatures": enemies,
        "spatialRegions": regions, "transformerCandidates": candidates,
    }


class TransformerCommanderTest(unittest.TestCase):
    def test_tokens_and_labels(self):
        record = sample_record()
        content, pos, mask = build_tokens(record)
        self.assertEqual(content.shape, (TOKEN_COUNT, 96))
        self.assertEqual(pos.shape, (TOKEN_COUNT, 6))
        self.assertTrue(mask[COMMANDER_INDEX])
        self.assertTrue(mask[MAID_START:MAID_START + MAX_MAIDS].all())
        self.assertTrue(mask[ENEMY_START])
        self.assertFalse(mask[ENEMY_START + 1:ENEMY_START + MAX_ENEMIES].any())
        self.assertTrue(mask[SPATIAL_START:SPATIAL_START + 16].all())
        self.assertTrue(mask[CANDIDATE_START:CANDIDATE_START + 4].all())
        self.assertFalse(mask[CANDIDATE_START + 4:CANDIDATE_START + MAX_CANDIDATES].any())
        # Enemy melee-damage, spatial max-risk, and candidate risk/lethal columns.
        self.assertAlmostEqual(float(content[ENEMY_START, 10]), 1.0)
        self.assertAlmostEqual(float(content[ENEMY_START, 11]), 1.0)
        self.assertAlmostEqual(float(content[ENEMY_START, 12]), 0.6)
        self.assertAlmostEqual(float(content[ENEMY_START, 13]), 1.0)
        self.assertAlmostEqual(float(content[SPATIAL_START, 8]), 75.0 / 200.0)
        self.assertAlmostEqual(float(content[CANDIDATE_START, 83]), 0.25)
        self.assertEqual(float(content[CANDIDATE_START, 84]), 1.0)
        self.assertEqual(float(content[CANDIDATE_START + 1, 84]), 0.0)
        role, enemy, candidate = build_labels(record, far_distance=6.0)
        self.assertEqual(role.tolist(), [ROLES.index("engage-ranged"),
                                          ROLES.index("engage-ranged"),
                                          ROLES.index("rally")])
        self.assertEqual(enemy.tolist(), [0, 0, 0])
        # Destination (16,24) matches candidate 0; rally HOLD at maid pos is
        # within 6 blocks of a candidate cell too.
        self.assertEqual(candidate[0], 0)
        self.assertEqual(candidate[1], 0)
        far = sample_record()
        for maid in far["maids"]:
            maid["dest"] = [100.0, -60.0, 100.0]
        _, _, far_candidate = build_labels(far, far_distance=6.0)
        self.assertEqual(far_candidate.tolist(), [-1, -1, -1])

    def test_forward_shapes_and_determinism(self):
        rng = np.random.default_rng(0)
        model = TransformerCommanderModel(d_model=16, layers=1, heads=2, ffn=32,
                                          role_count=len(ROLES), seed=1, dtype=np.float32)
        content = rng.random((2, TOKEN_COUNT, 96)).astype(np.float32)
        pos = rng.random((2, TOKEN_COUNT, 6)).astype(np.float32)
        mask = np.ones((2, TOKEN_COUNT), dtype=bool)
        out1 = model.forward(content, pos, TOKEN_TYPES, mask)
        out2 = model.forward(content, pos, TOKEN_TYPES, mask)
        self.assertEqual(out1["role_logits"].shape, (2, MAX_MAIDS, len(ROLES)))
        self.assertEqual(out1["enemy_logits"].shape, (2, MAX_MAIDS, MAX_ENEMIES + 1))
        self.assertEqual(out1["candidate_logits"].shape, (2, MAX_MAIDS, MAX_CANDIDATES))
        self.assertEqual(out1["value"].shape, (2,))
        np.testing.assert_allclose(out1["role_logits"], out2["role_logits"])

    def test_lethal_melee_exclusion(self):
        import json
        import tempfile
        from pathlib import Path

        safe = sample_record()
        safe["enemyFeatures"][0]["type"] = "resurrecttf:tm05"
        safe["enemyFeatures"][0]["meleeDamage"] = 25.0
        safe["enemyFeatures"][0]["attackDamage"] = 25.0
        lethal = sample_record()
        lethal["enemyFeatures"][0]["type"] = "resurrecttf:tank1"
        with tempfile.TemporaryDirectory() as tmp:
            traj = Path(tmp) / "traj.jsonl"
            traj.write_text("\n".join(json.dumps(r) for r in (safe, lethal)) + "\n",
                            encoding="utf-8")
            dataset = export_transformer_dataset(traj, exclude_min_melee_damage=100.0)
        self.assertEqual(dataset["meta"]["source_decisions"], 2)
        self.assertEqual(dataset["meta"]["excluded_lethal_rows"], 1)
        self.assertEqual(dataset["meta"]["samples"], 1)

    def test_loss_grad_smoke(self):
        rng = np.random.default_rng(1)
        model = TransformerCommanderModel(d_model=8, layers=1, heads=2, ffn=16,
                                          role_count=len(ROLES), seed=2, dtype=np.float64)
        content = rng.random((2, TOKEN_COUNT, 96))
        pos = rng.random((2, TOKEN_COUNT, 6))
        mask = np.ones((2, TOKEN_COUNT), dtype=bool)
        role = rng.integers(0, len(ROLES), (2, MAX_MAIDS))
        enemy = rng.integers(0, 2, (2, MAX_MAIDS))
        cand = rng.integers(0, MAX_CANDIDATES, (2, MAX_MAIDS))
        loss, grads, _, _ = model.loss_and_grad(content, pos, TOKEN_TYPES, mask,
                                                 role, enemy, cand)
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.all(np.isfinite(g)) for g in grads.values()))
        self.assertTrue(any(float(np.abs(g).sum()) > 0.0 for g in grads.values()))


if __name__ == "__main__":
    unittest.main()
