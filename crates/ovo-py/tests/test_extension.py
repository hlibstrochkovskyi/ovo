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


if __name__ == "__main__":
    unittest.main()
