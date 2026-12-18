import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from train_macro import PhysicalMacroEnv, ROOT, centered_ranks, evaluate, ovo, reward, train


class MacroTests(unittest.TestCase):
    def test_batch_is_paired_and_reproducible(self):
        env = ovo.PyVecMacroEnv(hours=0.1)
        batch = [(None, None)] * 2
        scores = json.loads(env.evaluate_json([7, 3], batch))
        self.assertEqual(scores[0], scores[1])
        self.assertEqual(scores[0][1], json.loads(env.evaluate_json([3], batch))[0][0])
        with self.assertRaises(ValueError):
            env.evaluate_json([], batch)
        with self.assertRaises(ValueError):
            ovo.PyVecMacroEnv(hours=float("nan"))

    def test_checkpoint_roundtrip_and_holdout(self):
        env = ovo.PyVecMacroEnv(hours=0.05)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = train(out, env=env, seed=2, rounds=2, population=4, episodes=1)
            used = set(report["validation_seeds"])
            for row in report["history"]:
                used.update(row["train_seeds"])
            self.assertTrue(used.isdisjoint(report["test_seeds"]))
            pair = tuple(json.loads((out / (name + ".json")).read_text()) for name in ("dispatcher", "slotter"))
            self.assertEqual(evaluate(env, report["test_seeds"], [pair])[0], report["test"]["both"])
            with self.assertRaises(ValueError):
                evaluate(env, [2], [pair[::-1]])

    def test_es_v2_residual_training_and_validation(self):
        env = ovo.PyVecMacroEnv(hours=0.05)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = train(
                out,
                env=env,
                seed=5,
                rounds=2,
                population=4,
                episodes=1,
                validation_count=2,
                test_count=2,
                algorithm="es",
                mode="v2",
                hidden=8,
            )
            self.assertEqual(report["algorithm"], "es")
            self.assertEqual(report["mode"], "v2")
            disp = json.loads((out / "dispatcher.json").read_text())
            slot = json.loads((out / "slotter.json").read_text())
            self.assertEqual(disp["layers"][0]["in_dim"], 16)
            self.assertEqual(slot["layers"][0]["in_dim"], 14)
            self.assertIsNotNone(disp["residual_scale"])
            self.assertIsNotNone(slot["residual_scale"])
            self.assertEqual(evaluate(env, report["test_seeds"], [(disp, slot)])[0], report["test"]["both"])
            self.assertTrue((out / "dispatcher_v0.json").is_file())
            self.assertTrue((out / "slotter_v0.json").is_file())

    def test_centered_ranks_handles_ties_and_constants(self):
        import numpy as np

        np.testing.assert_array_equal(centered_ranks([5.0, 5.0, 5.0, 5.0]), np.zeros(4))
        ranks = centered_ranks([1.0, 2.0, 2.0, 4.0])
        self.assertAlmostEqual(ranks[1], ranks[2], places=12)
        self.assertAlmostEqual(float(ranks.mean()), 0.0, places=12)

    def test_physical_reward_and_env(self):
        engine = ROOT / "target/release/ovo-server"
        if not engine.is_file():
            self.skipTest("release ovo-server not built")
        plan = {
            "hours": 0.02,
            "start_hour": 9,
            "inbound_per_hour": 40,
            "outbound_per_hour": 40,
            "initial_fill": 0.1,
            "skus": 10,
            "seed": 1,
            "operations": {},
        }
        env = PhysicalMacroEnv(engine=engine, preset="hub", fleets=(4,), plan=plan, drain_seconds=0, jobs=1, threads=1)
        out = evaluate(env, [1], [(None, None)])
        self.assertEqual(len(out), 1)
        self.assertIn("completed_orders", out[0])
        self.assertGreater(
            reward({"completed_orders": 5, "completed_putaways": 5, "late_orders": 0, "traffic_wait_s": 0, "deadlocks_broken": 0, "safety_shield_triggers": 0, "total_collisions": 0}),
            reward({"completed_orders": 5, "completed_putaways": 5, "late_orders": 0, "traffic_wait_s": 0, "deadlocks_broken": 0, "safety_shield_triggers": 0, "total_collisions": 1}),
        )
