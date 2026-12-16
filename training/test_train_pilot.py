import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlp import Mlp  # noqa: E402
from ovo_env import ovo  # noqa: E402
from train_pilot import perception_noise  # noqa: E402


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
        rust = ovo.mlp_forward(json.dumps(model), x.astype(np.float32))
        np.testing.assert_allclose(rust, net.predict(x), atol=1e-4)
        np.testing.assert_allclose(Mlp.from_export(model).predict(x), net.predict(x), atol=1e-4)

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


if __name__ == "__main__":
    unittest.main()
