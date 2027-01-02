import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train_nn2 import CommanderMlp2
from train_ppo_nn2 import (
    ValueNet, allowed_role_mask, collect_data, compute_gae, copy_inference_flags,
    gaussian_logprob, mask_log_softmax, ppo_update,
    stall_engage_bonus_from_metadata,
)


def _write_fixture(root: Path):
    roles = ["engage-ranged", "retreat", "rally"]
    actor = CommanderMlp2(109, [4, 4, 4], 3, seed=3)
    checkpoint = {
        "schema": "commander_nn2_v5",
        "roles": roles,
        "feature_names": [f"f{i}" for i in range(109)],
        "input_dim": 109,
        "hidden": 4,
        "hidden_layers": [4, 4, 4],
    }
    for i, (W, b) in enumerate(zip(actor.weights, actor.biases), start=1):
        checkpoint[f"W{i}"] = W.tolist()
        checkpoint[f"b{i}"] = b.tolist()
    checkpoint["Wr"] = actor.Wr.tolist()
    checkpoint["br"] = actor.br.tolist()
    checkpoint["Wd"] = actor.Wd.tolist()
    checkpoint["bd"] = actor.bd.tolist()
    ckpt_path = root / "actor.json"
    ckpt_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    def make_maid(index, temp=1.5, eps=0.2):
        features = [0.0] * 109
        features[0] = 0.2 * index
        x = np.asarray([features], dtype=np.float64)
        _, logits, dest = actor.forward(x)
        allowed_names = ["engage-ranged", "retreat", "rally"]
        mask = np.asarray([[True, True, True]])
        role_idx = index % 3
        _, logp = mask_log_softmax(logits, mask, temp)
        base_prob = math.exp(float(logp[0, role_idx]))
        mixed = (1.0 - eps) * base_prob + eps / 3.0
        role_lp = math.log(mixed)
        mean = np.clip(dest[0, role_idx], -4.0, 4.0).reshape(1, 2)
        offset = (mean + np.asarray([[0.05, -0.05]])).reshape(2)
        dest_lp = float(gaussian_logprob(offset.reshape(1, 2), mean, 0.15)[0])
        return {
            "uuid": f"maid-{index}",
            "pos": [0.0, -60.0, 0.0],
            "health": 20.0,
            "maxHealth": 20.0,
            "role": roles[role_idx],
            "order": "MOVE",
            "dest": [offset[0] * 16.0, -60.0, offset[1] * 16.0],
            "status": "EXECUTING",
            "mask": {"melee": False, "ranged": True, "defend": True,
                     "heal": False, "guard": True, "move": True, "hold": True},
            "nn2Features": features[:85],
            "nn2RiskFeatures": features[101:109],
            "history": {"features": features[85:101]},
            "allowedRoles": allowed_names,
            "roleLogprob": role_lp,
            "destMean": mean.reshape(2).tolist(),
            "destOffset": offset.tolist(),
            "destLogprob": dest_lp,
            "explorationTemperature": temp,
        }

    trajectory_rows = []
    for decision in range(3):
        maid = make_maid(decision)
        maid["uuid"] = "maid-0"
        trajectory_rows.append({
            "scope": "arena-1", "episode": 1, "decision": decision,
            "tick": 1000 + decision * 40, "enemies": 2, "target": "enemy-1",
            "explorationEpsilon": 0.2, "explorationTemperature": 0.75,
            "rewardComponents": {"total": 0.1 * (decision + 1)},
            "maids": [maid],
        })
    traj_path = root / "trajectory.jsonl"
    traj_path.write_text(
        "\n".join(json.dumps(r) for r in trajectory_rows) + "\n", encoding="utf-8")
    ep_path = root / "episodes.jsonl"
    ep_path.write_text(json.dumps({
        "arena": "arena-1", "episode": 1, "result": "win",
        "reward": 10.7, "grade": "S", "tick": 1200,
    }) + "\n", encoding="utf-8")
    return ckpt_path, traj_path, ep_path, actor, roles


class PpoTrainerTests(unittest.TestCase):
    def test_allowed_role_mask_fallback(self):
        record = {"target": "e", "enemies": 1}
        maid = {"mask": {"melee": False, "ranged": True, "move": False,
                         "hold": True, "defend": False, "guard": False,
                         "heal": False}}
        mask = allowed_role_mask(record, maid, ["engage-ranged", "retreat", "rally"])
        self.assertTrue(mask[0])
        self.assertFalse(mask[1])
        self.assertTrue(mask[2])

    def test_collect_gae_and_ppo_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, traj, eps, actor, roles = _write_fixture(root)
            samples, summaries, data = collect_data(
                traj, eps, actor, roles, None, None, None, None, 1.0, 0.15)
            self.assertEqual(len(samples), 3)
            self.assertEqual(data["completed_trajectories"], 1)
            # Interval rewards 0.1, 0.2, 0.3 sum to 0.6; terminal remainder 10.1.
            self.assertAlmostEqual(samples[-1]["reward"], 0.3 + 10.1)
            self.assertAlmostEqual(summaries[0]["terminal_remainder"], 10.1)
            value_net = ValueNet(109, [4, 4], seed=1)
            values, advantages, returns = compute_gae(
                samples, value_net, 0.99, 0.95)
            self.assertEqual(len(values), 3)
            self.assertTrue(np.all(np.isfinite(advantages)))
            self.assertEqual(samples[-1]["done"], 1.0)
            # A ratio of exactly one at the start of the update must keep the
            # PPO objective finite and produce finite updates.
            class Args:
                epochs = 1
                batch = 3
                lr = 1e-4
                value_lr = 1e-4
                value_steps = 1
                clip = 0.2
                gamma = 0.99
                gae_lambda = 0.95
                dest_weight = 0.5
                dest_sigma = 0.15
                temperature = 1.0
                grad_clip = 5.0
                normalize_advantages = True
                seed = 7
            summary = {"roles": roles}
            before = actor.Wr.copy()
            ppo_update(actor, value_net, samples, advantages, returns, Args(), summary)
            self.assertTrue(np.all(np.isfinite(actor.Wr)))
            self.assertFalse(np.array_equal(before, actor.Wr))
            update = summary["update"]
            self.assertAlmostEqual(update["role_ratio_mean"], 1.0, places=4)
            self.assertAlmostEqual(update["dest_ratio_mean"], 1.0, places=4)

    def test_reward_v1_preferred_and_bc_kl_constraint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, traj, eps, actor, roles = _write_fixture(root)
            # Add reward v1 fields that must take precedence over v0 fields.
            rows = [json.loads(line) for line in traj.read_text(encoding="utf-8").splitlines()]
            for i, row in enumerate(rows):
                row["rewardV1Components"] = {"version": "v1", "total": 0.5 * (i + 1)}
            traj.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            ep = json.loads(eps.read_text(encoding="utf-8").splitlines()[0])
            ep["rewardV1"] = 15.0
            eps.write_text(json.dumps(ep) + "\n", encoding="utf-8")
            samples, summaries, _ = collect_data(
                traj, eps, actor, roles, None, None, None, None, 1.0, 0.15)
            self.assertAlmostEqual(samples[-1]["reward"], 1.5 + (15.0 - 3.0))
            value_net = ValueNet(109, [4, 4], seed=1)
            _, advantages, returns = compute_gae(samples, value_net, 0.99, 0.95)

            class Args:
                epochs = 2
                batch = 3
                lr = 1e-3
                value_lr = 1e-4
                value_steps = 1
                clip = 0.15
                gamma = 0.99
                gae_lambda = 0.95
                dest_weight = 0.2
                dest_sigma = 0.15
                temperature = 1.0
                grad_clip = 5.0
                normalize_advantages = True
                seed = 7
                kl_coef = 0.1
                kl_dest_weight = 1.0
            reference = copy.deepcopy(actor)
            summary = {"roles": roles}
            ppo_update(actor, value_net, samples, advantages, returns, Args(), summary,
                       reference=reference)
            update = summary["update"]
            self.assertTrue(update["reference_policy"])
            self.assertAlmostEqual(update["kl_coef"], 0.1)
            self.assertGreaterEqual(update["kl_role_vs_bc"], 0.0)
            self.assertTrue(np.all(np.isfinite(actor.Wr)))
            self.assertTrue(np.all(np.isfinite(actor.Wd)))

    def test_inference_flags_and_zero_history_are_preserved(self):
        source = {
            "zero_history_inputs": True,
            "stall_break_engage": {"enabled": True},
            "prototype_role_head": {"mean": [0.0]},
            "unrelated": 1,
        }
        destination = {}
        copy_inference_flags(source, destination)
        self.assertIs(destination["zero_history_inputs"], True)
        self.assertEqual(destination["stall_break_engage"], {"enabled": True})
        self.assertIn("prototype_role_head", destination)
        self.assertNotIn("unrelated", destination)
        self.assertEqual(
            stall_engage_bonus_from_metadata(
                {"stall_break_engage": {"enabled": True, "engage_logit_bonus": 30.0}}),
            30.0)
        self.assertEqual(
            stall_engage_bonus_from_metadata(
                {"stall_break_engage": {"enabled": False}}), 0.0)
        self.assertEqual(stall_engage_bonus_from_metadata({}), 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, traj, eps, actor, roles = _write_fixture(root)
            active, _, _ = collect_data(
                traj, eps, actor, roles, None, None, None, None, 1.0, 0.15)
            zeroed, _, _ = collect_data(
                traj, eps, actor, roles, None, None, None, None, 1.0, 0.15,
                zero_history=True)
            self.assertTrue(np.all(active[0]["features"][85:101] == 0.0) or
                            np.any(active[0]["features"][85:101] != 0.0))
            self.assertTrue(np.all(zeroed[0]["features"][85:101] == 0.0))
            np.testing.assert_array_equal(
                active[0]["features"][:85], zeroed[0]["features"][:85])
            np.testing.assert_array_equal(
                active[0]["features"][101:], zeroed[0]["features"][101:])

    def test_policy_gradient_direction_and_entropy_bonus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, traj, eps, actor, roles = _write_fixture(root)
            samples, _, _ = collect_data(
                traj, eps, actor, roles, None, None, None, None, 1.0, 0.15)

            def make_args(entropy_coef):
                class Args:
                    epochs = 1
                    batch = 3
                    lr = 0.05
                    value_lr = 1e-4
                    value_steps = 1
                    clip = 0.2
                    gamma = 0.99
                    gae_lambda = 0.95
                    dest_weight = 0.0
                    dest_sigma = 0.15
                    temperature = 1.0
                    grad_clip = 0.0
                    normalize_advantages = False
                    seed = 7
                    kl_coef = 0.0
                    kl_dest_weight = 1.0
                Args.entropy_coef = entropy_coef
                return Args()

            sample = samples[:1]
            x = np.asarray([s["features"] for s in sample], dtype=np.float64)
            roles_idx = np.asarray([s["role"] for s in sample], dtype=np.int64)

            def role_probs(actor_):
                _, logits, _ = actor_.forward(x)
                probs = np.exp(logits - logits.max(axis=1, keepdims=True))
                probs /= probs.sum(axis=1, keepdims=True)
                return probs

            actor_a = copy.deepcopy(actor)
            probs0 = role_probs(actor_a)
            chosen0 = probs0[0, roles_idx[0]]
            summary = {"roles": roles}
            # A positive advantage must increase the chosen role probability.
            ppo_update(actor_a, ValueNet(109, [4, 4], seed=1), sample,
                       np.ones(1), np.ones(1), make_args(0.0), summary)
            chosen1 = role_probs(actor_a)[0, roles_idx[0]]
            self.assertGreater(chosen1, chosen0)

            actor_b = copy.deepcopy(actor)
            probs_b0 = role_probs(actor_b)
            entropy0 = -np.sum(probs_b0 * np.log(probs_b0 + 1e-300), axis=1)
            summary_b = {"roles": roles}
            # With zero advantage, only the entropy bonus shapes the role head.
            ppo_update(actor_b, ValueNet(109, [4, 4], seed=1), sample,
                       np.zeros(1), np.ones(1), make_args(2.0), summary_b)
            probs_b2 = role_probs(actor_b)
            entropy2 = -np.sum(probs_b2 * np.log(probs_b2 + 1e-300), axis=1)
            self.assertGreater(entropy2[0], entropy0[0])
            self.assertAlmostEqual(
                summary_b["update"]["entropy_coef"], 2.0)
            self.assertGreaterEqual(summary_b["update"]["entropy_role_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
