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
