import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from mlp import Mlp
from ovo_env import ovo
from train_pilot import perception_noise


class TrainingTests(unittest.TestCase):
    def test_export_folds_normalization_into_the_simulator_model(self):
        rng = np.random.default_rng(1)
        x = rng.normal(3.0, 0.2, (512, 52))
        x[:, 6] = 0.0
        y = np.tanh(x[:, :2] - 3.0)
        net = Mlp([52, 24, 2], seed=2)
        net.fit_normalizer(x)
        first = net.fit(x, y, 1, 3e-3, 64, rng)
        last = net.fit(x, y, 20, 3e-3, 64, rng)
        self.assertLess(last, first)
        model = net.export("unit", 3)
        self.assertEqual(np.abs(np.reshape(model["layers"][0]["weights"], (24, 52))[:, 6]).max(), 0.0)
        rust = ovo.mlp_forward(json.dumps(model), x.astype(np.float32))
        np.testing.assert_allclose(rust, net.predict(x), atol=1e-4)
        np.testing.assert_allclose(Mlp.from_export(model).predict(x), net.predict(x), atol=1e-4)

    def test_backprop_matches_finite_differences(self):
        rng = np.random.default_rng(4)
        x = rng.normal(0, 1, (8, 5))
        target = rng.normal(0, 1, (8, 3))
        for linear in (False, True):
            net = Mlp([5, 7, 3], seed=5, linear_output=linear)
            loss = lambda out: (float(np.sum((out - target) ** 2)), 2 * (out - target))  # noqa: E731
            captured = []
            net._adam_update = lambda grads, lr: captured.append(grads)
            net.step(x, loss, 0.0)
            analytic = captured[0][0][2, 3]
            eps = 1e-6
            net.weights[0][2, 3] += eps
            up = loss(net.predict(x))[0]
            net.weights[0][2, 3] -= 2 * eps
            down = loss(net.predict(x))[0]
            self.assertAlmostEqual(analytic, (up - down) / (2 * eps), places=5)

    def test_silu_layer_norm_backprop_and_rust_parity(self):
        rng = np.random.default_rng(7)
        x = rng.normal(0.5, 1.5, (12, 8))
        target = rng.normal(0.0, 0.5, (12, 2))
        for act in ("silu", "relu", "tanh"):
            for ln in (False, True):
                net = Mlp(
                    [8, 12, 12, 2],
                    seed=9,
                    activation=act,
                    layer_norm=ln,
                    residual_scale=0.35,
                    orthogonal=True,
                )
                net.fit_normalizer(x)
                loss = lambda out: (float(np.sum((out - target) ** 2)), 2.0 * (out - target))  # noqa: E731
                captured = []
                net._adam_update = lambda grads, lr: captured.append(grads)
                net.step(x, loss, 0.0)
                eps = 1e-6
                for idx, param in enumerate(net.params):
                    flat_i = min(3, param.size - 1)
                    analytic = captured[0][idx].ravel()[flat_i]
                    param.ravel()[flat_i] += eps
                    up = loss(net.predict(x))[0]
                    param.ravel()[flat_i] -= 2 * eps
                    down = loss(net.predict(x))[0]
                    param.ravel()[flat_i] += eps
                    self.assertAlmostEqual(analytic, (up - down) / (2 * eps), places=4)
                model = net.export("silu_ln", 2)
                self.assertAlmostEqual(model["residual_scale"], 0.35, places=6)
                rust = ovo.mlp_forward(json.dumps(model), x.astype(np.float32))
                np.testing.assert_allclose(rust, net.predict(x), atol=1e-4)
                restored = Mlp.from_export(model)
                self.assertAlmostEqual(restored.residual_scale, 0.35, places=6)
                np.testing.assert_allclose(restored.predict(x), net.predict(x), atol=1e-4)
                if ln:
                    single = net.predict(x[0])
                    np.testing.assert_allclose(single, net.predict(x[:1])[0], atol=1e-6)
        extreme = Mlp([2, 2], seed=1, activation="silu", linear_output=True)
        extreme.weights[0][:] = np.eye(2)
        extreme.biases[0][:] = 0.0
        extreme_silu = Mlp([2, 2, 2], seed=1, activation="silu", linear_output=True)
        extreme_silu.weights[0][:] = np.eye(2)
        extreme_silu.weights[1][:] = np.eye(2)
        extreme_x = np.array([[-1e20, 1.0]], dtype=np.float64)
        np.testing.assert_allclose(extreme_silu.predict(extreme_x)[0, 0], 0.0, atol=1e-12)

    def test_perception_noise_leaves_driving_inputs(self):
        x = np.zeros((1000, 52))
        out = perception_noise(1.0)(x.copy(), np.random.default_rng(0))
        np.testing.assert_array_equal(out[:, :14], 0.0)
        self.assertTrue((out[:, 14:20] >= -1).all() and (out[:, 20:] <= 1).all())
        self.assertGreater(out[:, 20:].std(), 0.2)
        self.assertIsNone(perception_noise(0.0))

    def test_short_run_writes_loadable_checkpoints(self):
        with tempfile.TemporaryDirectory() as out:
            subprocess.run([
                sys.executable, str(Path(__file__).with_name("train_pilot.py")),
                "--out", out, "--stages", "0", "1", "--rounds", "3", "--checkpoints", "1",
                "--envs", "4", "--demo-steps", "120", "--dagger-steps", "60",
                "--epochs", "6", "--hidden", "16", "--eval-episodes", "8",
            ], check=True, capture_output=True)
            progress = json.loads(Path(out, "progress.json").read_text())
            self.assertEqual([h["version"] for h in progress["history"]], [1, 2, 3])
            self.assertIsNone(progress["history"][0]["rollout"])
            self.assertGreater(progress["history"][1]["rollout"]["learner_steps"], 0)
            self.assertEqual(sorted(p.name for p in Path(out).glob("pilot_v*.json")),
                             ["pilot_v1.json", "pilot_v3.json"])
            model = Path(out, "pilot_v3.json").read_text()
            self.assertEqual(json.loads(model)["version"], 3)
            result = json.loads(ovo.evaluate_pilot_json(model, 4, 9, 0))
            self.assertGreater(result["policy_steps"], 0)

            ppo_out = Path(out, "ppo")
            subprocess.run([
                sys.executable, str(Path(__file__).with_name("finetune_ppo.py")),
                "--init", str(Path(out, "pilot_v3.json")), "--out", str(ppo_out),
                "--iterations", "3", "--checkpoint-every", "2", "--envs", "8", "--horizon", "32",
                "--minibatch", "64", "--eval-episodes", "4", "--eval-stages", "0",
            ], check=True, capture_output=True)
            progress = json.loads(Path(ppo_out, "progress.json").read_text())
            self.assertEqual([h.get("version") for h in progress["history"]], [3, None, 4, 5])
            self.assertIn(progress["best_version"], [3, 4, 5])
            best = json.loads(Path(ppo_out, "pilot_best.json").read_text())
            self.assertEqual(best["version"], progress["best_version"])
            self.assertEqual(sorted(p.name for p in ppo_out.glob("pilot_v*.json")),
                             ["pilot_v4.json", "pilot_v5.json"])
            tuned = Path(ppo_out, "pilot_v5.json").read_text()
            self.assertEqual(json.loads(tuned)["version"], 5)
            self.assertIn("successes", json.loads(ovo.evaluate_pilot_json(tuned, 2, 9, 1)))
            with self.assertRaises(subprocess.CalledProcessError):
                subprocess.run([
                    sys.executable, str(Path(__file__).with_name("finetune_ppo.py")),
                    "--init", str(Path(out, "pilot_v3.json")), "--out", str(ppo_out), "--stages", "2",
                ], check=True, capture_output=True)

            res_out = Path(out, "res_ppo")
            subprocess.run([
                sys.executable, str(Path(__file__).with_name("finetune_ppo.py")),
                "--out", str(res_out), "--stages", "0", "1", "--eval-stages", "0", "1",
                "--residual-scale", "0.45", "--layer-norm", "--widths", "4.0", "4.4",
                "--hidden", "16", "16", "--iterations", "2", "--checkpoint-every", "2",
                "--envs", "8", "--horizon", "32", "--minibatch", "64", "--eval-episodes", "4",
            ], check=True, capture_output=True)
            res_model = json.loads(Path(res_out, "pilot_best.json").read_text())
            self.assertAlmostEqual(res_model["residual_scale"], 0.45, places=6)
            self.assertEqual(res_model["layers"][0]["activation"], "silu")
            self.assertIsNotNone(res_model["layers"][0]["layer_norm_gamma"])
            ev = json.loads(ovo.evaluate_pilot_json(json.dumps(res_model), 4, 9, 1))
            self.assertGreater(ev["policy_steps"], 0)


if __name__ == "__main__":
    unittest.main()
