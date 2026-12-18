import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np


path = Path(__file__).resolve().parents[1] / "target/debug/libovo_py.so"
spec = importlib.util.spec_from_file_location("ovo_py", path)
ovo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ovo)


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.env = ovo.PyVecMicroEnv(4, seed=7)
        self.obs = np.empty((4, self.env.obs_dim), dtype=np.float32)
        self.actions = np.zeros((4, 2), dtype=np.float32)
        self.rewards = np.empty(4, dtype=np.float32)
        self.done = np.empty(4, dtype=np.uint8)
        self.truncated = np.empty_like(self.done)

    def test_batch_and_terminal_observations(self):
        self.env.reset_into(self.obs)
        self.assertTrue(np.isfinite(self.obs).all())
        for _ in range(240):
            self.env.step_into(self.actions, self.obs, self.rewards, self.done, self.truncated)
        self.assertTrue(self.truncated.all())
        self.assertFalse(self.done.any())
        ends = self.env.episode_ends()
        self.assertEqual(len(ends), 4)
        for i, success, obs in ends:
            self.assertFalse(success)
            self.assertEqual(len(obs), self.env.obs_dim)
            self.assertFalse(np.array_equal(obs, self.obs[i]))

    def test_motion_checkpoint_runs_driving_stages_in_rust(self):
        checkpoint = (Path(__file__).resolve().parents[3] / "models/maneuver_pilot.json").read_text()
        for stage in range(4, 9):
            report = json.loads(ovo.evaluate_pilot_json(checkpoint, 8, 1937, stage))
            self.assertGreater(report["policy_steps"], 0)
            self.assertGreaterEqual(report["successes"], 7)
            self.assertEqual(report["successes"] + report["collisions"] + report["timeouts"], 8)
        with self.assertRaises(ValueError):
            self.env.set_stage(10)

    def test_both_pilots_drive_from_their_own_observations(self):
        checkpoint = (Path(__file__).resolve().parents[3] / "models/shared_crossing.json").read_text()
        with self.assertRaises(ValueError):
            self.env.set_partner(checkpoint)
        self.env.set_stage(9)
        self.env.set_partner(checkpoint)
        self.env.reset_into(self.obs)
        labels = self.env.partner_labels()
        self.assertEqual(len(labels), 4)
        self.assertFalse(np.allclose(labels[0][0], self.obs[0]))
        report = json.loads(ovo.evaluate_pilot_json(checkpoint, 8, 1937, 9))
        self.assertEqual(report["partner_steps"], report["policy_steps"])
        self.assertGreater(report["partner_steps"], 0)
        self.assertEqual(report["successes"], 8)
        self.env.set_stage(8)
        with self.assertRaises(ValueError):
            self.env.partner_labels()

    def test_invalid_buffers(self):
        for actions, rewards, truncated in [
            (self.actions, self.rewards[:3], self.truncated),
            (self.actions, self.rewards, self.done),
            (np.asfortranarray(self.actions), self.rewards, self.truncated),
            (np.full_like(self.actions, np.nan), self.rewards, self.truncated),
        ]:
            with self.assertRaises(ValueError):
                self.env.step_into(actions, self.obs, rewards, self.done, truncated)
        self.obs.flags.writeable = False
        with self.assertRaises(ValueError):
            self.env.reset_into(self.obs)

    def test_dock_capacity_and_demand_balance(self):
        for rate in [0.0, -1.0, float("nan")]:
            with self.assertRaises(ValueError):
                ovo.run_surrogate_shift_json(dock_rate_per_hour=rate)
        metrics = json.loads(ovo.run_surrogate_shift_json(
            hours=0.05, forklift_count=4, orders_per_hour=7200,
            dock_queue_capacity=2, dock_rate_per_hour=5,
        ))
        self.assertEqual(len(metrics["docks"]), 16)
        self.assertEqual(metrics["demand_arrivals"], 360)
        self.assertGreater(metrics["rejected_arrivals"], 0)
        self.assertEqual(metrics["demand_arrivals"], sum(metrics[k] for k in [
            "waiting_arrivals", "rejected_arrivals", "in_progress",
            "completed_orders", "completed_putaways",
        ]))
        for dock in metrics["docks"]:
            self.assertLessEqual(dock["peak_waiting"], 2)
            if dock["inbound"]:
                self.assertLessEqual(dock["admitted"], 1)

        faster = json.loads(ovo.run_surrogate_shift_json(
            hours=0.05, forklift_count=4, orders_per_hour=7200,
            dock_queue_capacity=2, dock_rate_per_hour=45,
        ))
        self.assertTrue(any(d["inbound"] and d["admitted"] > 1 for d in faster["docks"]))

    def test_expert_and_shift(self):
        obs, actions, rewards = self.env.record_bc(150)
        self.assertEqual(obs.shape, (600, self.env.obs_dim))
        self.assertEqual(actions.shape, (600, 2))
        self.assertGreater(np.count_nonzero(rewards > 20), 0)
        self.assertFalse((rewards < -10).any())
        metrics = json.loads(ovo.run_surrogate_shift_json(hours=0.01, forklift_count=4))
        self.assertIn("completed_orders", metrics)

    def test_expert_labels_follow_the_live_state(self):
        expert = np.empty((4, 2), dtype=np.float32)
        self.env.reset_into(self.obs)
        successes = 0
        for _ in range(100):
            self.env.expert_into(expert)
            self.assertTrue((np.abs(expert) <= 1).all())
            self.env.step_into(expert, self.obs, self.rewards, self.done, self.truncated)
            successes += sum(success for _, success, _ in self.env.episode_ends())
        self.assertGreaterEqual(successes, 4)
        _, recorded, _ = ovo.PyVecMicroEnv(4, seed=7).record_bc(1)
        fresh = ovo.PyVecMicroEnv(4, seed=7)
        fresh.reset_into(self.obs)
        fresh.expert_into(expert)
        np.testing.assert_array_equal(expert, recorded)
        for bad in [np.empty((3, 2), np.float32), np.empty((4, 2), np.float64), np.asfortranarray(expert)]:
            with self.assertRaises((ValueError, TypeError)):
                self.env.expert_into(bad)

    def test_mlp_forward_and_pilot_evaluation(self):
        rng = np.random.default_rng(3)
        sizes = [self.env.obs_dim, 16, 2]
        layers = []
        for i, o in zip(sizes[:-1], sizes[1:]):
            layers.append({
                "in_dim": i, "out_dim": o, "activation": "tanh",
                "weights": rng.normal(0, 0.3, i * o).astype(np.float32).tolist(),
                "bias": rng.normal(0, 0.1, o).astype(np.float32).tolist(),
                "layer_norm_gamma": None, "layer_norm_beta": None,
            })
        model = {"name": "probe", "version": 1, "layers": layers}
        x = rng.normal(0, 1, (32, self.env.obs_dim)).astype(np.float32)
        h = x.astype(np.float64)
        for layer in layers:
            w = np.asarray(layer["weights"], np.float32).reshape(layer["out_dim"], layer["in_dim"])
            h = np.tanh(h @ w.T + np.asarray(layer["bias"], np.float32))
        np.testing.assert_allclose(ovo.mlp_forward(json.dumps(model), x), h, atol=1e-5)
        with self.assertRaises(ValueError):
            ovo.mlp_forward(json.dumps(model), x[:, :10])

        expert = json.loads(ovo.evaluate_pilot_json(None, 16, 5, 0))
        self.assertEqual(expert["successes"], 16)
        self.assertEqual(expert["policy_steps"], 0)
        for layer in layers:
            layer["weights"] = [0.0] * len(layer["weights"])
            layer["bias"] = [0.0] * len(layer["bias"])
        parked = json.loads(ovo.evaluate_pilot_json(json.dumps(model), 4, 5, 0))
        self.assertEqual(parked["timeouts"], 4)
        self.assertEqual(parked["policy_steps"], 4 * 240)
        model["layers"] = layers[:1]
        with self.assertRaises(ValueError):
            ovo.evaluate_pilot_json(json.dumps(model), 4, 5, 0)
        with self.assertRaises(ValueError):
            ovo.evaluate_pilot_json(None, 0)


if __name__ == "__main__":
    unittest.main()
