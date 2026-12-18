import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from train_macro import evaluate, ovo, train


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
