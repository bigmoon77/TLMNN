import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ogppo import (
    OgppoHead,
    cluster_analysis,
    cluster_label,
    DEFAULT_NUM_OPTIONS,
    DEFAULT_RANK,
)
from train_nn2 import CommanderMlp2
from train_ppo_nn2 import (
    ValueNet,
    collect_data,
    compute_gae,
    gaussian_logprob,
    load_actor,
    mask_log_softmax,
)
from train_ogppo_nn2 import (
    make_stratified_indices,
    option_mixture_probs,
    ppo_update_ogppo,
)


def _make_actor():
    roles = ["engage-ranged", "retreat", "rally", "engage"]
    actor = CommanderMlp2(117, [8, 8], len(roles), seed=5)
    data = {
        "schema": "commander_nn2_v7",
        "roles": roles,
        "feature_names": [f"f{i}" for i in range(117)],
        "input_dim": 117,
        "hidden": 8,
        "hidden_layers": [8, 8],
        "W1": actor.weights[0].tolist(),
        "b1": actor.biases[0].tolist(),
        "W2": actor.weights[1].tolist(),
        "b2": actor.biases[1].tolist(),
        "Wr": actor.Wr.tolist(),
        "br": actor.br.tolist(),
        "Wd": actor.Wd.tolist(),
        "bd": actor.bd.tolist(),
    }
    return actor, data, roles


def _write_checkpoint(root: Path):
    actor, data, roles = _make_actor()
    path = root / "actor.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, actor, data, roles


def _write_fixture(root: Path, head: OgppoHead, actor, roles):
    rng = np.random.default_rng(11)
    rows = []
    expected_logprobs = []
    for decision in range(6):
        features = [0.0] * 117
        features[0] = 0.15 + 0.1 * (decision % 3)
        features[6] = 0.0 if decision % 2 == 0 else 0.6
        features[11] = 0.25 if decision > 2 else 0.0
        features[12] = 0.2 + 0.1 * (decision % 2)
        features[98] = 0.1 if decision % 3 == 0 else 0.0
        features[108] = 1.0 if decision % 2 == 0 else 0.0
        x = np.asarray([features], dtype=np.float64)
        _, h = actor._hidden_forward(x)
        _, logits, dest = actor.forward(x)
        opt_soft = head.option_probs(h)
        option = decision % head.num_options
        eps_opt = 0.2
        q_opt = (1.0 - eps_opt) * opt_soft[:, option] + eps_opt / head.num_options
        opt_lp = float(np.log(q_opt[0]))
        delta = head.correction(option)
        if head.gate != 0.0:
            logits = logits + delta[:len(roles)].reshape(1, -1)
            dest = dest + delta[len(roles):].reshape(1, len(roles), 2)
        temp = 1.0
        mask = np.ones((1, len(roles)), dtype=bool)
        _, logp = mask_log_softmax(logits, mask, temp)
        role_idx = decision % len(roles)
        role_eps = 0.1
        mixed = (1.0 - role_eps) * float(np.exp(logp[0, role_idx])) \
            + role_eps / len(roles)
        role_lp = float(np.log(mixed))
        mean = np.clip(dest[0, role_idx], -4.0, 4.0)
        offset = mean + np.asarray([0.03, -0.02])
        dest_lp = float(gaussian_logprob(
            offset.reshape(1, 2), mean.reshape(1, 2), 0.15)[0])
        roles_list = list(roles)
        rows.append({
            "scope": "arena-1", "episode": 1, "decision": decision,
            "tick": 1000 + 40 * decision, "enemies": 1, "target": "e1",
            "explorationEpsilon": role_eps, "explorationTemperature": temp,
            "ogppoOptionEpsilon": eps_opt,
            "rewardV1Components": {"total": 0.1 * (decision + 1)},
            "maids": [{
                "uuid": "maid-0", "pos": [0.0, -60.0, 0.0],
                "role": roles_list[role_idx], "order": "MOVE",
                "dest": [offset[0] * 16.0, -60.0, offset[1] * 16.0],
                "status": "EXECUTING",
                "mask": {"melee": True, "ranged": True, "defend": True,
                         "heal": True, "guard": True, "move": True,
                         "hold": True},
                "nn2Features": features[:85],
                "nn2RiskFeatures": features[101:109],
                "nn2OutcomeFeatures": features[109:113],
                "history": {"features": features[85:101]},
                "allowedRoles": roles_list,
                "roleLogprob": role_lp,
                "destMean": mean.tolist(),
                "destOffset": offset.tolist(),
                "destLogprob": dest_lp,
                "explorationTemperature": temp,
                "ogppoOption": option,
                "ogppoOptionLogprob": opt_lp,
            }],
        })
    traj = root / "trajectory.jsonl"
    traj.write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                    encoding="utf-8")
    eps = root / "episodes.jsonl"
    eps.write_text(json.dumps({
        "arena": "arena-1", "episode": 1, "result": "win",
        "rewardV1": 15.0,
    }) + "\n", encoding="utf-8")
    return traj, eps


class OgppoTests(unittest.TestCase):
    def test_zero_gate_matches_legacy_actor_exactly(self):
        actor, _data, roles = _make_actor()
        head = OgppoHead(8, len(roles), num_options=4, rank=2, seed=3,
                         gate=0.0, option_epsilon=0.2)
        x = np.random.default_rng(0).normal(0.0, 1.0, (5, 117))
        _, h_base = actor._hidden_forward(x)
        _, base_logits, base_dest = actor.forward(x)
        _, h = actor._hidden_forward(x)
        self.assertTrue(np.array_equal(h, h_base))
        for option in range(4):
            corr = head.correction(option)
            self.assertTrue(np.all(corr == 0.0))
            corrected_logits = base_logits + corr[:len(roles)].reshape(1, -1)
            corrected_dest = base_dest + corr[len(roles):].reshape(
                1, len(roles), 2)
            self.assertTrue(np.array_equal(corrected_logits, base_logits))
            self.assertTrue(np.array_equal(corrected_dest, base_dest))
        # Serialized zero-gate head round-trips and remains exact.
        restored = OgppoHead.from_dict(head.to_dict(), 8, len(roles))
        self.assertEqual(restored.gate, 0.0)
        self.assertTrue(np.array_equal(restored.U, head.U))

    def test_goppo_round_trip_and_mixture_probability(self):
        head = OgppoHead(4, 3, num_options=4, rank=2, seed=1,
                         gate=0.0, option_epsilon=0.2)
        soft = np.asarray([[0.4, 0.3, 0.2, 0.1], [0.1, 0.1, 0.1, 0.7]])
        eps = np.asarray([0.2, 0.0])
        q = option_mixture_probs(soft, eps)
        np.testing.assert_allclose(q.sum(axis=1), 1.0)
        np.testing.assert_allclose(q[0], 0.8 * soft[0] + 0.2 / 4)
        np.testing.assert_allclose(q[1], soft[1])
        data = head.to_dict()
        restored = OgppoHead.from_dict(data, 4, 3)
        np.testing.assert_array_equal(restored.U, head.U)

    def test_extract_features_prefers_java_model_vector(self):
        from train_ppo_nn2 import extract_features
        maid = {
            "nn2Features": [0.5] * 85,
            "history": {"features": [0.0] * 16},
            "nn2RiskFeatures": [0.0] * 8,
            "nn2OutcomeFeatures": [0.0] * 4,
            "nn2ModelFeatures": [0.25] * 117,
        }
        vec = extract_features(maid, 117)
        self.assertEqual(vec.shape, (117,))
        self.assertTrue(np.all(vec == 0.25))
        # Legacy rows without the exact Java model vector still use fallback.
        del maid["nn2ModelFeatures"]
        vec2 = extract_features(maid, 117)
        self.assertEqual(vec2.shape, (117,))

    def test_cluster_label_uses_observation_only(self):
        features = [0.0] * 117
        features[0] = 0.2
        features[6] = 0.0
        features[11] = 0.25
        features[12] = 0.1
        features[98] = 0.0
        features[108] = 1.0
        label = cluster_label(features)
        self.assertEqual(label.count("_"), 5)
        analysis = cluster_analysis(
            ["a", "a", "b", "b"], [0, 1, 0, 0], 4)
        self.assertEqual(analysis["option_counts"]["0"], 3)
        self.assertEqual(analysis["clusters"]["a"]["count"], 2)
        self.assertAlmostEqual(sum(analysis["option_usage"].values()), 1.0)

    def test_stratified_batches_cover_every_sample(self):
        labels = ["a"] * 5 + ["b"] * 7 + ["c"] * 3
        rng = np.random.default_rng(2)
        seen = []
        for batch in make_stratified_indices(labels, 4, rng):
            seen.extend(int(i) for i in batch)
            self.assertLessEqual(len(batch), 4)
        self.assertEqual(sorted(seen), list(range(len(labels))))

    def test_ppo_update_changes_gate_and_keeps_finite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, actor, data, roles = _write_checkpoint(root)
            head = OgppoHead(8, len(roles), num_options=4, rank=2, seed=9,
                             gate=0.0, option_epsilon=0.2)
            traj, eps = _write_fixture(root, head, actor, roles)
            samples, _, _ = collect_data(
                traj, eps, actor, roles, None, None, None, None, 1.0, 0.15)
            from ogppo import cluster_label
            for sample in samples:
                sample["cluster"] = cluster_label(sample["features"])
            value_net = ValueNet(117, [4, 4], seed=1)
            values, advantages, returns = compute_gae(
                samples, value_net, 0.99, 0.95)

            class Args:
                epochs = 2
                batch = 3
                lr = 1e-2
                value_lr = 1e-4
                value_steps = 1
                clip = 0.15
                gamma = 0.99
                gae_lambda = 0.95
                dest_weight = 0.5
                dest_sigma = 0.15
                temperature = 1.0
                grad_clip = 5.0
                normalize_advantages = True
                seed = 7
                kl_coef = 0.0
                kl_dest_weight = 1.0
                entropy_coef = 0.05
                option_balance_coef = 0.02
                option_epsilon = 0.2
                stall_engage_bonus = 0.0

            summary = {"roles": roles}
            reference, _ = load_actor(ckpt)
            ppo_update_ogppo(actor, head, value_net, samples, advantages,
                             returns, Args(), summary,
                             reference_actor=reference)
            self.assertTrue(np.isfinite(head.gate))
            self.assertNotAlmostEqual(head.gate, 0.0, places=10)
            self.assertTrue(np.all(np.isfinite(head.Wo)))
            self.assertTrue(np.all(np.isfinite(head.E)))
            self.assertTrue(np.all(np.isfinite(head.U)))
            self.assertTrue(np.all(np.isfinite(actor.Wr)))
            self.assertIn("option_coverage", summary)
            self.assertEqual(
                summary["update"]["samples"], len(samples))
            self.assertEqual(
                sum(summary["option_coverage"]["option_counts"].values()),
                len(samples))

    def test_entropy_bonus_increases_role_entropy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, actor, data, roles = _write_checkpoint(root)
            head = OgppoHead(8, len(roles), num_options=4, rank=2, seed=4,
                             gate=0.0, option_epsilon=0.2)
            traj, eps = _write_fixture(root, head, actor, roles)
            samples, _, _ = collect_data(
                traj, eps, actor, roles, None, None, None, None, 1.0, 0.15)
            from ogppo import cluster_label
            for sample in samples:
                sample["cluster"] = cluster_label(sample["features"])
            value_net = ValueNet(117, [4, 4], seed=1)
            _, advantages, returns = compute_gae(
                samples, value_net, 0.99, 0.95)
            class Args:
                epochs = 1
                batch = len(samples)
                lr = 0.005
                value_lr = 1e-4
                value_steps = 1
                clip = 0.15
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
                entropy_coef = 2.0
                option_balance_coef = 0.0
                option_epsilon = 0.2
                stall_engage_bonus = 0.0
            actor_copy = copy.deepcopy(actor)
            head_copy = head.copy()

            def role_entropy(actor_, head_, samples_):
                x = np.asarray([s["features"] for s in samples_])
                _, h = actor_._hidden_forward(x)
                _, logits, _ = actor_.forward(x)
                opt = np.asarray([s["option"] for s in samples_])
                if head_.gate != 0.0:
                    corr = head_.corrections_for(opt)
                    logits = logits + corr[:, :len(roles)]
                probs = np.exp(logits - logits.max(axis=1, keepdims=True))
                probs /= probs.sum(axis=1, keepdims=True)
                return float(np.mean(-np.sum(
                    probs * np.log(probs + 1e-300), axis=1)))

            h0 = role_entropy(actor_copy, head_copy, samples)
            summary = {"roles": roles}
            ppo_update_ogppo(actor_copy, head_copy, value_net, samples,
                             np.zeros(len(samples)), returns, Args(), summary)
            h1 = role_entropy(actor_copy, head_copy, samples)
            self.assertGreater(h1, h0)


if __name__ == "__main__":
    unittest.main()

