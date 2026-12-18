import json
from pathlib import Path
import tempfile
import unittest

from experiment import ROOT, layout_variant, run, summary


class Experiments(unittest.TestCase):
    def test_hash_mismatch_is_not_comparable(self):
        row = dict(fleet=1, aisle_m=4, chargers="original", policy="test", seed=1)
        with self.assertRaisesRegex(ValueError, "demand streams"):
            summary([dict(row, demand_hash="a"), dict(row, demand_hash="b")], [1])
        self.assertEqual(summary([dict(row, demand_hash="a")], [1, 2])["groups"], [])

    def test_distributed_chargers_exchange_locations_and_headings(self):
        base = {"parking_bays": [{"position": [1, 2], "yaw_deg": 0}],
                "chargers": [{"position": [3, 4], "approach_yaw_deg": 90}]}
        layout = layout_variant(base, None, None, "distributed")
        self.assertEqual(layout["chargers"][0], {"position": [1, 2], "approach_yaw_deg": 0})
        self.assertEqual(layout["parking_bays"][0]["yaw_deg"], 90)
        self.assertEqual(base["parking_bays"][0]["position"], [1, 2])

    def test_physical_resume_and_invalid_variants(self):
        engine = ROOT / "target/release/ovo-server"
        if not engine.exists():
            self.skipTest("build ovo-server --release for the physical integration test")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            config = Path(tmp) / "config.json"
            plan = json.loads((ROOT / "examples/waves.json").read_text())
            plan.update(hours=0.005, outbound_per_hour=300)
            (Path(tmp) / "plan.json").write_text(json.dumps(plan))
            settings = dict(plan="plan.json", preset="hub", fleet=[12, 14, 999], seeds=[5], drain_seconds=1)
            config.write_text(json.dumps(settings))
            result = run(config, out, engine)
            self.assertEqual(len(result["groups"]), 2)
            self.assertEqual(result["failed"], 1)
            self.assertEqual(len(result["demand_hashes"]), 1)
            self.assertTrue((out / "report.html").is_file())
            path = out / "run-0.json"
            stamp = path.stat().st_mtime_ns
            self.assertEqual(json.loads(path.read_text())["tick"], 380)
            self.assertEqual(run(config, out, engine), result)
            self.assertEqual(path.stat().st_mtime_ns, stamp)
            generated = dict(settings, fleet=[20], aisle_m=[4.2], preset="mega", regenerate_pillars=True)
            config.write_text(json.dumps(generated))
            design = run(config, out / "new-building", engine)
            self.assertEqual(design["failed"], 0)
            self.assertEqual(design["pillars"], "regenerated")
            self.assertEqual(design["demand_hashes"], result["demand_hashes"])
            config.write_text(json.dumps(dict(settings, seeds=[8])))
            with self.assertRaisesRegex(ValueError, "inputs or binary"):
                run(config, out, engine)
