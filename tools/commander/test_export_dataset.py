import math
import unittest

from export_dataset import (
    FEATURE_COUNT, FEATURE_NAMES, FEATURE_SCHEMA_V3, FEATURE_SCHEMA_V4,
    FEATURE_SCHEMA_V5, FEATURE_SCHEMA_V6, OUTCOME_FEATURE_COUNT,
    OUTCOME_FEATURE_NAMES, RISK_FEATURE_COUNT, RISK_FEATURE_NAMES,
    V4_FEATURE_COUNT, V4_FEATURE_NAMES, V5_FEATURE_COUNT, V5_FEATURE_NAMES,
    V6_FEATURE_COUNT, V6_FEATURE_NAMES, build_features, build_outcome_features,
    build_risk_features, export_dataset, is_lethal_melee_record,
)


def _sample_record(role="engage", dest=None):
    return {
        "schemaVersion": 2,
        "centroid": [0.0, -60.0, 0.0],
        "enemies": 1,
        "target": "enemy-1",
        "enemyFeatures": [{
            "uuid": "enemy-1",
            "type": "resurrecttf:tm11",
            "ranged": True,
            "maxHealth": 40.0,
            "health": 40.0,
            "speed": 0.3,
            "distSquadCentroid": 8.0,
            "weaponClassDamage": {"normal": 6.0, "beam": 12.0, "explosive": -1},
        }],
        "maids": [{
            "uuid": "maid-1",
            "pos": [1.0, -60.0, 2.0],
            "health": 10.0,
            "maxHealth": 20.0,
            "role": role,
            "order": "ATTACK" if role.startswith("engage") else "MOVE",
            "dest": dest,
            "mask": {"melee": True, "ranged": True, "defend": True,
                     "heal": False, "guard": True, "move": True, "hold": True},
            "armorValue": 15.0,
            "armorToughness": 10.0,
            "weaponCategory": "beam",
            "damageClass": "beam",
            "shieldHeld": True,
            "bandageCount": 8,
            "foodCount": 4,
            "beamAmmoCount": 64,
            "normalAmmoCount": 128,
            "statusEffects": {"poison": {"present": True, "durationTicks": 300}},
            "onGround": True,
            "blocking": True,
            "orderRole": "engage-ranged",
            "orderRemainingTicks": 80,
            "timeSinceDamage": 100,
            "targetedByEnemyCount": 2,
            "nearestEnemyHeightDiff": 8.0 / 64.0,
            "targetHeightDiff": -8.0 / 64.0,
            "targetRelX": 16.0 / 64.0,
            "targetRelZ": -16.0 / 64.0,
            "targetDist": 8.0,
            "candidates": [{
                "cell": [1.0, 2.0], "reachable": True, "rangedExposure": 0.25,
                "meleeThreat": 16.0, "distEnemy": 8.0, "escapeExists": True,
                "escapeTime": 0.0, "escapeExposure": 0.0, "allyLineDistance": 16.0,
            }],
        }],
    }


class ExportDatasetTests(unittest.TestCase):
    def test_feature_layout_and_values(self):
        self.assertEqual(FEATURE_COUNT, 85)
        self.assertEqual(len(FEATURE_NAMES), FEATURE_COUNT)
        record = _sample_record(dest=[17.0, -60.0, 2.0])
        features = build_features(record, record["maids"][0])
        self.assertEqual(len(features), FEATURE_COUNT)
        self.assertAlmostEqual(features[0], 0.5)
        self.assertEqual(features[1:6], [1.0, 1.0, 1.0, 0.0, 1.0])
        self.assertAlmostEqual(features[6], 0.25)
        self.assertAlmostEqual(features[7], 0.5)
        self.assertAlmostEqual(features[8], 0.25)
        self.assertAlmostEqual(features[9], 1.0)
        self.assertAlmostEqual(features[10], 0.5)
        self.assertAlmostEqual(features[11], 1.0 / 8.0)
        self.assertAlmostEqual(features[12], 0.25)
        self.assertEqual(features[13], 1.0)
        self.assertAlmostEqual(features[14], 6.0 / 24.0)
        self.assertAlmostEqual(features[15], 12.0 / 24.0)
        self.assertAlmostEqual(features[22], 10.0 / 40.0)
        self.assertAlmostEqual(features[23], 0.5)
        self.assertAlmostEqual(features[24], 0.5)
        self.assertEqual(features[25:31], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(features[31:35], [0.0, 1.0, 0.0, 0.0])
        self.assertEqual(features[35], 1.0)
        self.assertAlmostEqual(features[36], 0.5)
        self.assertAlmostEqual(features[37], 0.25)
        self.assertAlmostEqual(features[38], 0.5)
        self.assertAlmostEqual(features[39], 1.0)
        self.assertEqual(features[42], 1.0)
        self.assertAlmostEqual(features[43], 0.5)
        self.assertEqual(features[58], 1.0)
        self.assertEqual(features[62], 1.0)
        self.assertEqual(features[63:70], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(features[70], 0.4)
        self.assertAlmostEqual(features[71], 0.5)
        self.assertAlmostEqual(features[72], 1.0)
        self.assertAlmostEqual(features[73], 0.0)
        self.assertAlmostEqual(features[74], 1.0 / 8.0)
        self.assertAlmostEqual(features[75], 1.0)
        self.assertAlmostEqual(features[76], 0.25)
        self.assertAlmostEqual(features[77], 0.625)
        self.assertAlmostEqual(features[78], 0.375)
        self.assertAlmostEqual(features[79], 0.75)
        self.assertAlmostEqual(features[80], 0.25)
        self.assertAlmostEqual(features[81], 0.25)
        self.assertAlmostEqual(features[82], 0.0)
        self.assertAlmostEqual(features[83], 0.5)
        self.assertAlmostEqual(features[84], 1.0)
        for value in features:
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_export_destination_offsets_and_role_distribution(self):
        import json
        import tempfile
        from pathlib import Path

        records = [
            _sample_record(role="engage-ranged", dest=[17.0, -60.0, 2.0]),
            _sample_record(role="rally", dest=None),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            traj = Path(tmp) / "traj.jsonl"
            traj.write_text("\n".join(json.dumps(r) for r in records) + "\n",
                            encoding="utf-8")
            dataset = export_dataset(traj)
        self.assertEqual(dataset["roles"], ["engage-ranged", "rally"])
        self.assertEqual(dataset["role_distribution"],
                         {"engage-ranged": 1, "rally": 1})
        ranged = dataset["samples"][0]
        self.assertEqual(ranged["role"], "engage-ranged")
        self.assertAlmostEqual(ranged["dest_offset"][0], 1.0)
        self.assertAlmostEqual(ranged["dest_offset"][1], 0.0)
        self.assertTrue(ranged["use_destination"])
        rally = dataset["samples"][1]
        self.assertEqual(rally["dest_offset"], [0.0, 0.0])
        self.assertTrue(rally["use_destination"])

    def test_squad_slot_features_and_v2_migration(self):
        import json
        import tempfile
        from pathlib import Path

        record = _sample_record(role="rally", dest=[1.0, -60.0, 2.0])
        base = record["maids"][0]
        record["maids"] = [
            dict(base, uuid="maid-b", pos=[1.0, -60.0, 2.0]),
            dict(base, uuid="maid-a", pos=[1.0, -60.0, 2.0]),
            dict(base, uuid="maid-c", pos=[1.0, -60.0, 2.0]),
        ]
        # maid-b is slot 1 of 3 in UUID order: angle = 2*pi/3.
        features = build_features(record, record["maids"][0])
        self.assertAlmostEqual(features[82], 1.0 / 3.0)
        self.assertAlmostEqual(features[83], 0.5 + 0.5 * math.sin(2 * math.pi / 3))
        self.assertAlmostEqual(features[84], 0.5 + 0.5 * math.cos(2 * math.pi / 3))
        # A legacy v2 row carries 82 precomputed values; exporter appends slot block.
        legacy = json.loads(json.dumps(record))
        for maid in legacy["maids"]:
            maid["nn2Features"] = [0.25] * 82
        with tempfile.TemporaryDirectory() as tmp:
            traj = Path(tmp) / "traj.jsonl"
            traj.write_text(json.dumps(legacy) + "\n", encoding="utf-8")
            dataset = export_dataset(traj, FEATURE_SCHEMA_V4)
        self.assertEqual(dataset["feature_count"], V4_FEATURE_COUNT)
        self.assertEqual(dataset["schema"], FEATURE_SCHEMA_V4)
        self.assertEqual(len(dataset["samples"][0]["features"]), V4_FEATURE_COUNT)
        self.assertAlmostEqual(dataset["samples"][0]["features"][82], 1.0 / 3.0)
        # v3 export remains available for legacy weights.
        with tempfile.TemporaryDirectory() as tmp:
            traj = Path(tmp) / "traj.jsonl"
            traj.write_text(json.dumps(legacy) + "\n", encoding="utf-8")
            v3_dataset = export_dataset(traj, FEATURE_SCHEMA_V3)
        self.assertEqual(v3_dataset["feature_count"], 85)
        self.assertEqual(v3_dataset["schema"], FEATURE_SCHEMA_V3)

    def test_v4_history_reconstruction_in_decision_order(self):
        import json
        import tempfile
        from pathlib import Path

        first = _sample_record(role="rally", dest=[17.0, -60.0, 2.0])
        first["tick"] = 1000
        first["enemies"] = 2
        first["maids"][0]["history"] = {
            "damageDealtSinceLastDecision": 99.0,
            "damageTakenSinceLastDecision": 99.0,
        }
        second = _sample_record(role="engage-ranged", dest=[-15.0, -60.0, 18.0])
        second["tick"] = 1040
        second["enemies"] = 1
        second["maids"][0]["health"] = 8.0
        second["maids"][0]["history"] = {
            "damageDealtSinceLastDecision": 12.0,
            "damageTakenSinceLastDecision": 6.0,
        }
        records = [first, second]
        with tempfile.TemporaryDirectory() as tmp:
            traj = Path(tmp) / "traj.jsonl"
            traj.write_text("\n".join(json.dumps(r) for r in records) + "\n",
                            encoding="utf-8")
            dataset = export_dataset(traj, FEATURE_SCHEMA_V4)
        self.assertEqual(dataset["schema"], FEATURE_SCHEMA_V4)
        self.assertEqual(dataset["feature_count"], 101)
        self.assertEqual(len(V4_FEATURE_NAMES), 101)
        first_features = dataset["samples"][0]["features"]
        second_features = dataset["samples"][1]["features"]
        # First decision: neutral history block despite recorded pre-history damage.
        self.assertEqual(first_features[85:93], [0.0] * 8)
        self.assertAlmostEqual(first_features[93], 1.0)
        self.assertAlmostEqual(first_features[94], 0.5)
        self.assertAlmostEqual(first_features[95], 0.5)
        self.assertAlmostEqual(first_features[96], 0.5)
        self.assertAlmostEqual(first_features[97], 0.0)
        self.assertAlmostEqual(first_features[98], 0.0)
        self.assertAlmostEqual(first_features[99], 0.5)
        self.assertAlmostEqual(first_features[100], 1.0)
        # Second decision: previous role rally, 40 ticks since role start,
        # previous destination (+16x, 0z) mapped to 1.0/0.5, hp -2/20 -> 0.45,
        # damage 12/6 /24 -> 0.5/0.25, enemy 2->1 delta -> 0.4375, prev target dist 0.25.
        self.assertEqual(second_features[85:93],
                         [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(second_features[93], 0.2)
        self.assertAlmostEqual(second_features[94], 1.0)
        self.assertAlmostEqual(second_features[95], 0.5)
        self.assertAlmostEqual(second_features[96], 0.45)
        self.assertAlmostEqual(second_features[97], 0.5)
        self.assertAlmostEqual(second_features[98], 0.25)
        self.assertAlmostEqual(second_features[99], 0.5 - 0.5 / 8.0)
        self.assertAlmostEqual(second_features[100], 0.25)

    def test_v5_risk_features_and_export(self):
        import json
        import tempfile
        from pathlib import Path

        self.assertEqual(RISK_FEATURE_COUNT, 8)
        self.assertEqual(V5_FEATURE_COUNT, 109)
        self.assertEqual(V5_FEATURE_NAMES[101:], RISK_FEATURE_NAMES)
        record = _sample_record(role="engage-ranged", dest=[17.0, -60.0, 2.0])
        record["enemyFeatures"][0].update({
            "attackDamage": 200.0, "meleeDamage": 200.0,
            "observedMeanDamage": 120.0, "observedMaxDamage": 200.0,
            "observedDamageHits": 3,
        })
        record["maids"][0]["candidates"][0].update({
            "approachRisk": 50.0, "lethalRisk": True,
        })
        risk = build_risk_features(record, record["maids"][0])
        self.assertEqual(len(risk), 8)
        self.assertAlmostEqual(risk[0], 1.0)
        self.assertAlmostEqual(risk[1], 1.0)
        self.assertAlmostEqual(risk[2], 0.6)
        self.assertAlmostEqual(risk[3], 1.0)
        self.assertAlmostEqual(risk[4], 0.25)
        self.assertEqual(risk[5], 1.0)
        self.assertAlmostEqual(risk[6], 0.25)
        self.assertEqual(risk[7], 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            traj = Path(tmp) / "traj.jsonl"
            traj.write_text(json.dumps(record) + "\n", encoding="utf-8")
            dataset = export_dataset(traj, FEATURE_SCHEMA_V5)
        self.assertEqual(dataset["schema"], FEATURE_SCHEMA_V5)
        self.assertEqual(dataset["feature_count"], 109)
        features = dataset["samples"][0]["features"]
        self.assertEqual(len(features), 109)
        for expected, actual in zip(risk, features[101:109]):
            self.assertAlmostEqual(expected, actual)

    def test_v6_outcome_context_features_and_export(self):
        import json
        import tempfile
        from pathlib import Path

        self.assertEqual(OUTCOME_FEATURE_COUNT, 4)
        self.assertEqual(V6_FEATURE_COUNT, 113)
        self.assertEqual(V6_FEATURE_NAMES[109:], OUTCOME_FEATURE_NAMES)
        record = _sample_record(role="engage-ranged", dest=[17.0, -60.0, 2.0])
        maid = record["maids"][0]
        maid["nn2OutcomeFeatures"] = [1.0, 2.0 / 3.0, 0.75, 0.25]
        outcome = build_outcome_features(record, maid)
        self.assertEqual(outcome, [1.0, 2.0 / 3.0, 0.75, 0.25])
        with tempfile.TemporaryDirectory() as tmp:
            traj = Path(tmp) / "traj.jsonl"
            traj.write_text(json.dumps(record) + "\n", encoding="utf-8")
            dataset = export_dataset(traj)
        self.assertEqual(dataset["schema"], FEATURE_SCHEMA_V6)
        self.assertEqual(dataset["feature_count"], 113)
        features = dataset["samples"][0]["features"]
        self.assertEqual(len(features), 113)
        for expected, actual in zip(outcome, features[109:113]):
            self.assertAlmostEqual(expected, actual)
        # Rows with only raw outcomeContext convert with the same normalization.
        raw = _sample_record(role="rally", dest=None)
        raw["maids"][0]["outcomeContext"] = {
            "lastEpisodeResult": "loss", "lastEpisodeMaidDeaths": 3,
            "recentMaxDamageTakenPerHit": 100.0, "episodesVsEnemyType": 8,
        }
        self.assertEqual(build_outcome_features(raw, raw["maids"][0]),
                         [0.0, 1.0, 0.5, 0.25])
        # Legacy rows without outcome fields use neutral defaults.
        legacy = _sample_record(role="rally", dest=None)
        self.assertEqual(build_outcome_features(legacy, legacy["maids"][0]),
                         [0.5, 0.0, 0.0, 0.0])

    def test_lethal_melee_exclusion(self):
        import json
        import tempfile
        from pathlib import Path

        safe = _sample_record(role="engage-ranged", dest=[17.0, -60.0, 2.0])
        safe["enemyFeatures"][0]["meleeDamage"] = 25.0
        lethal = _sample_record(role="engage-ranged", dest=[17.0, -60.0, 2.0])
        lethal["enemyFeatures"][0]["type"] = "resurrecttf:t_s_ftank"
        lethal["enemyFeatures"][0]["meleeDamage"] = 200.0
        damage_only = _sample_record(role="rally", dest=None)
        damage_only["enemyFeatures"][0]["meleeDamage"] = 120.0
        self.assertFalse(is_lethal_melee_record(safe, 100.0))
        self.assertTrue(is_lethal_melee_record(lethal, 100.0))
        self.assertTrue(is_lethal_melee_record(damage_only, 100.0))
        self.assertFalse(is_lethal_melee_record(lethal, 0.0))
        with tempfile.TemporaryDirectory() as tmp:
            traj = Path(tmp) / "traj.jsonl"
            traj.write_text("\n".join(json.dumps(r) for r in (safe, lethal, damage_only)) + "\n",
                            encoding="utf-8")
            dataset = export_dataset(traj, exclude_min_melee_damage=100.0)
        self.assertEqual(dataset["source_decisions"], 3)
        self.assertEqual(dataset["excluded_lethal_rows"], 2)
        self.assertEqual(len(dataset["samples"]), 1)
        self.assertEqual(dataset["samples"][0]["role"], "engage-ranged")


if __name__ == "__main__":
    unittest.main()
