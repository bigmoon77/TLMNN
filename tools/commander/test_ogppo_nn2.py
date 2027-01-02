import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train_nn2 import CommanderMlp2
from train_ppo_nn2 import ValueNet, gaussian_logprob, mask_log_softmax
from train_ogppo_nn2 import (
    assign_state_clusters, attach_option_head, collect_ogppo_data,
    fit_state_clusters, make_stratified_batches, option_behavior,
    option_coverage, option_forward, ppo_update_ogppo,
)


def _actor():
    return CommanderMlp2(117, [8, 8], 4, seed=3)


def _write_ogppo_fixture(root: Path):
    roles = ["engage", "engage-ranged", "retreat", "rally"]
    actor = CommanderMlp2(117, [8, 8], 4, seed=3)
    checkpoint = {
        "schema": "commander_nn2_v7",
        "roles": roles,
        "feature_names": [f"f{i}" for i in range(117)],
        "input_dim": 117,
        "hidden": 8,
        "hidden_layers": [8, 8],
        "adaptive_cell_refinement": True,
    }
    for i, (W, b) in enumerate(zip(actor.weights, actor.biases), start=1):
        checkpoint[f"W{i}"] = W.tolist()
        checkpoint[f"b{i}"] = b.tolist()
    checkpoint["Wr"] = actor.Wr.tolist()
    checkpoint["br"] = actor.br.tolist()
    checkpoint["Wd"] = actor.Wd.tolist()
    checkpoint["bd"] = actor.bd.tolist()
    actor = attach_option_head(actor, checkpoint, num_options=4, rank=2, seed=5)
    checkpoint["ogppo"] = {
        "num_options": 4,
        "rank": 2,
        "option_weights": actor.ogppo["option_weights"].tolist(),
        "option_bias": actor.ogppo["option_bias"].tolist(),
        "option_gate": float(actor.ogppo["option_gate"][0]),
        "role_u": actor.ogppo["role_u"].tolist(),
        "role_v": actor.ogppo["role_v"].tolist(),
        "dest_u": actor.ogppo["dest_u"].tolist(),
        "dest_v": actor.ogppo["dest_v"].tolist(),
        "option_epsilon": 0.2,
        "option_temperature": 1.0,
    }
    ckpt_path = root / "actor.json"
    ckpt_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    return ckpt_path, checkpoint, roles, actor


class OgppoUnitTests(unittest.TestCase):
    def test_zero_gate_matches_base_checkpoint_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, checkpoint, roles, actor = _write_ogppo_fixture(Path(tmp))
            rng = np.random.default_rng(11)
            x = rng.random((12, 117))
            _, base_logits, base_dest = actor.forward(x)
            for option in range(4):
                fwd = option_forward(
                    actor, x, options=np.full(len(x), option, dtype=np.int64))
                np.testing.assert_array_equal(fwd["role_logits"], base_logits)
                np.testing.assert_array_equal(
                    fwd["dest_flat"], base_dest.reshape(len(x), -1))
            # Re-loading preserves the zero gate and exact numerical parity.
            reloaded, data = __import__("train_ppo_nn2").load_actor(
                Path(tmp) / "actor.json")
            attach_option_head(reloaded, data)
            _, r_base, r_dest = reloaded.forward(x)
            fwd = option_forward(
                reloaded, x, options=np.zeros(len(x), dtype=np.int64))
            np.testing.assert_array_equal(fwd["role_logits"], r_base)
            np.testing.assert_array_equal(fwd["dest_flat"], r_dest.reshape(len(x), -1))
            self.assertEqual(float(reloaded.ogppo["option_gate"][0]), 0.0)

    def test_collect_full_behavior_probability_fields_and_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, checkpoint, roles, actor = _write_ogppo_fixture(root)
            rng = np.random.default_rng(7)
            features = rng.random(117)
            features[0] = 0.8
            features[12] = 0.3
            fwd = option_forward(actor, features.reshape(1, 117),
                                 options=np.asarray([2], dtype=np.int64))
            opt_q, opt_lp, _, _, _ = option_behavior(
                fwd["opt_logits"], np.asarray([2]), np.asarray([0.2]),
                np.asarray([1.0]))
            mask = np.asarray([[True, True, True, True]])
            _, role_logp = mask_log_softmax(
                fwd["role_logits"], mask, 1.0)
            role_idx = 1
            role_lp = float(role_logp[0, role_idx])
            dest_mean = np.clip(
                fwd["dest_flat"].reshape(1, 4, 2), -4.0, 4.0)[0, role_idx]
            offset = dest_mean + np.asarray([0.02, -0.02])
            dest_lp = float(gaussian_logprob(
                offset.reshape(1, 2), dest_mean.reshape(1, 2), 0.15)[0])
            rows = []
            for decision in range(4):
                rows.append({
                    "scope": "arena-1", "episode": 1,
                    "decision": decision, "tick": 1000 + decision * 40,
                    "enemies": 1, "target": "enemy",
                    "explorationEpsilon": 0.0,
                    "explorationTemperature": 1.0,
                    "explorationOptionEpsilon": 0.2,
                    "optionTemperature": 1.0,
                    "rewardV1Components": {"total": 0.1 * (decision + 1)},
                    "maids": [{
                        "uuid": "maid-0", "role": roles[role_idx],
                        "order": "MOVE", "dest": [offset[0] * 16.0, -60.0,
                                                  offset[1] * 16.0],
                        "status": "EXECUTING",
                        "option": 2, "optionLogprob": float(opt_lp[0]),
                        "roleLogprob": role_lp,
                        "destOffset": offset.tolist(),
                        "destLogprob": dest_lp,
                        "explorationTemperature": 1.0,
                        "allowedRoles": roles,
                        "mask": {"melee": True, "ranged": True, "defend": True,
                                 "heal": True, "guard": True, "move": True,
                                 "hold": True},
                        "inputFeatures": features.tolist(),
                        "nn2Features": features[:85].tolist(),
                        "nn2RiskFeatures": features[101:109].tolist(),
                        "history": {"features": features[85:101].tolist()},
                    }],
                })
            traj = root / "traj.jsonl"
            traj.write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                            encoding="utf-8")
            eps = root / "episodes.jsonl"
            eps.write_text(json.dumps({
                "arena": "arena-1", "episode": 1, "result": "win",
                "rewardV1": 10.0,
            }) + "\n", encoding="utf-8")
            samples, _, data = collect_ogppo_data(
                traj, eps, actor, roles, None, None, None, None, 1.0, 0.15)
            self.assertEqual(len(samples), 4)
            self.assertTrue(all(s["has_option"] for s in samples))
            self.assertTrue(all(s["option"] == 2 for s in samples))
            self.assertTrue(all(
                abs(s["old_option_logprob"] - float(opt_lp[0])) < 1e-9
                for s in samples))
            self.assertEqual(data["with_option_logprob"], 4)
            # Interval rewards 0.1+...+0.4 = 1.0; terminal remainder 9.0.
            self.assertAlmostEqual(samples[-1]["reward"], 0.4 + 9.0)
            clusters = np.asarray([0, 0, 1, 1], dtype=np.int64)
            for s, c in zip(samples, clusters):
                s["cluster"] = int(c)
            value_net = ValueNet(117, [8, 8], seed=1)
            _, adv, ret = __import__("train_ppo_nn2").compute_gae(
                samples, value_net, 0.99, 0.95)

            class Args:
                epochs = 2
                batch = 4
                lr = 0.02
                value_lr = 1e-4
                value_steps = 1
                clip = 0.15
                gamma = 0.99
                gae_lambda = 0.95
                dest_weight = 1.0
                dest_sigma = 0.15
                temperature = 1.0
                grad_clip = 5.0
                normalize_advantages = True
                seed = 3
                kl_coef = 0.0
                kl_dest_weight = 1.0
                kl_option_weight = 1.0
                entropy_coef = 0.05
                load_balance_coef = 0.1
                stall_engage_bonus = 0.0

            before_gate = float(actor.ogppo["option_gate"][0])
            summary = {"roles": roles}
            ppo_update_ogppo(actor, value_net, samples,
                             np.full(4, 1.0), np.ones(4), Args(), summary,
                             reference=copy.deepcopy(actor))
            self.assertTrue(np.all(np.isfinite(actor.Wr)))
            self.assertTrue(np.all(np.isfinite(actor.ogppo["role_v"])))
            update = summary["update"]
            self.assertTrue(update["full_behavior_logprob"])
            self.assertNotEqual(float(actor.ogppo["option_gate"][0]), before_gate)
            self.assertIn("option_coverage", update)
            self.assertEqual(update["option_coverage"]["by_cluster"]["0"]["trials"], 2)

    def test_state_clusters_and_stratified_batches_and_coverage(self):
        rng = np.random.default_rng(2)
        features = rng.random((60, 117))
        model = fit_state_clusters(features, k=4, seed=0)
        clusters = assign_state_clusters(features, model)
        batches = make_stratified_batches(clusters, 10, np.random.default_rng(1))
        gathered = np.concatenate(batches)
        self.assertEqual(len(gathered), 60)
        self.assertEqual(sorted(gathered.tolist()), list(range(60)))
        self.assertTrue(all(len(b) <= 10 for b in batches))
        options = rng.integers(0, 4, size=60)
        q = np.full((60, 4), 0.25)
        coverage = option_coverage(features, q, options, clusters)
        self.assertEqual(sum(v["trials"] for v in coverage["by_cluster"].values()), 60)
        self.assertEqual(coverage["overall"]["0"]["trials"], 60)
        self.assertIn("mutual_information_option_cluster", coverage)


if __name__ == "__main__":
    unittest.main()
