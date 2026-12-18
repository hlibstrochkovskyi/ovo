"""Resumable, paired experiments using the physical OVO engine."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
AXES = ("fleet", "aisle_m", "chargers", "policy")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def layout_variant(base, fleet, aisle, placement):
    layout = deepcopy(base)
    if fleet is not None:
        if len(layout["fleet"]) != 1 or layout["fleet"][0]["explicit_spawns"]:
            raise ValueError("fleet sweeps require one automatically spawned vehicle type")
        if not isinstance(fleet, int) or not 1 <= fleet <= len(layout["parking_bays"]):
            raise ValueError("fleet exceeds parking capacity of the fixed layout")
        layout["fleet"][0]["count"] = fleet
    if aisle is not None:
        zones = [z["storage_fill"] for z in layout["zones"] if z.get("storage_fill")]
        if not zones or not 1 <= aisle <= 30:
            raise ValueError("aisle sweeps need parametric storage and widths from 1 to 30 m")
        for z in zones:
            z["aisle_width_m"] = aisle
    if placement == "distributed":
        bays = layout["parking_bays"]
        chargers = layout["chargers"]
        if not chargers or len(chargers) > len(bays):
            raise ValueError("distributed placement requires one parking bay per charger")
        for i, charger in enumerate(chargers):
            bay = bays[i * len(bays) // len(chargers)]
            charger["position"], bay["position"] = bay["position"], charger["position"]
            charger["approach_yaw_deg"], bay["yaw_deg"] = bay["yaw_deg"], charger["approach_yaw_deg"]
    elif placement != "original":
        raise ValueError("unknown charger placement")
    return layout


def summary(rows, seeds):
    demand = {}
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in AXES)
        group = groups.setdefault(key, [])
        if "error" in row:
            continue
        if not row["demand_hash"] or demand.setdefault(row["seed"], row["demand_hash"]) != row["demand_hash"]:
            raise ValueError("cannot compare different demand streams for the same seed")
        group.append(row)
    result = []
    for key, group in groups.items():
        if sorted(r["seed"] for r in group) != sorted(seeds):
            continue
        item = dict(zip(AXES, key))
        for field in ("orders_per_hour", "putaways_per_hour", "completed_orders", "completed_putaways",
                      "unfulfilled", "late_orders", "total_energy_wh", "traffic_wait_s", "deadlocks_broken",
                      "total_collisions", "safety_shield_triggers", "cost", "real_time_factor"):
            item[field] = mean(r[field] for r in group)
        moves = item["completed_orders"] + item["completed_putaways"]
        item["cost_per_completion"] = item["cost"] / moves if moves else None
        item["orders_per_hour_sd"] = stdev(r["orders_per_hour"] for r in group) if len(group) > 1 else None
        result.append(item)
    safe = [g for g in result if g["total_collisions"] == 0 and g["cost_per_completion"] is not None]
    peak = max((g["orders_per_hour"] for g in safe), default=0)
    near = [g for g in safe if peak > 0 and g["orders_per_hour"] >= 0.95 * peak]
    return {"seeds": seeds, "demand_hashes": demand, "groups": result,
            "failed": sum("error" in r for r in rows),
            "smallest_fleet_at_95pct_peak_orders": min((g["fleet"] for g in near), default=None),
            "lowest_unit_cost_at_95pct_peak_orders": min(near, key=lambda g: g["cost_per_completion"], default=None)}


def run(config, out, engine, jobs=1):
    root = config.parent
    cfg = json.loads(config.read_text())
    if set(cfg) - {"layout", "preset", "plan", "fleet", "aisle_m", "chargers", "policies", "seeds",
                   "drain_seconds", "threads", "costs", "timeout_seconds", "regenerate_pillars"}:
        raise ValueError("unrecognized experiment parameters")
    regenerate = cfg.get("regenerate_pillars", False)
    if not isinstance(regenerate, bool) or ("layout" in cfg and ("preset" in cfg or regenerate)):
        raise ValueError("pillar regeneration is available only for generated presets")
    plan = json.loads((root / cfg["plan"]).read_text())
    if not isinstance(plan.get("operations"), dict):
        raise ValueError("paired runs require a fixed schedule, set operations to {} in the shift plan")
    seeds = cfg["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("supply distinct seeds")
    costs = cfg.get("costs", {})
    hourly = costs.get("vehicle_hour", 0)
    kwh = costs.get("kwh", 0)
    if not all(math.isfinite(x) and x >= 0 for x in (hourly, kwh)):
        raise ValueError("invalid cost assumptions")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RAYON_NUM_THREADS=str(cfg.get("threads", 2)))
    def invoke(*args):
        p = subprocess.run([engine, *args], env=env, capture_output=True, text=True,
                           timeout=cfg.get("timeout_seconds", 3600))
        if p.returncode:
            raise ValueError((p.stderr + p.stdout)[:800])
        return json.loads(p.stdout)

    base = invoke("layout", "--layout", root / cfg["layout"]) if "layout" in cfg else invoke(
        "layout", "--preset", cfg.get("preset", "mega"))
    variants = cfg.get("policies", {"heuristic": {}})
    inputs = {"runner": digest(Path(__file__).read_bytes()), "engine": digest(engine.read_bytes()), "plan": plan, "config": cfg,
              "base": digest(json.dumps(base, sort_keys=True).encode()), "models": {}}
    for name, models in variants.items():
        if not set(models) <= {"dispatcher", "slotter", "pilot", "router"}:
            raise ValueError("unknown policy role")
        inputs["models"][name] = {k: digest((root / path).read_bytes()) for k, path in models.items()}
    manifest = out / "manifest.json"
    if not manifest.exists() and any(out.glob("run-*.json")):
        raise ValueError("cannot reuse results without a manifest")
    if manifest.exists() and json.loads(manifest.read_text()) != inputs:
        raise ValueError("inputs or binary changed, choose a new output directory")
    write(manifest, inputs)
    for index, seed in enumerate(seeds):
        write(out / f"demand-{index}.json", dict(plan, seed=seed))

    layouts = list(product(cfg.get("fleet", [None]), cfg.get("aisle_m", [None]), cfg.get("chargers", ["original"])))
    if not variants or not layouts or len(set(layouts)) != len(layouts):
        raise ValueError("sweep axes must be nonempty and distinct")
    tasks = []
    generated = {}
    for i, (fleet, aisle, placement) in enumerate(layouts):
        layout_file = out / f"layout-{i}.json"
        spec = {"fleet": fleet or sum(f["count"] for f in base["fleet"]), "aisle_m": aisle, "chargers": placement}
        try:
            if regenerate and aisle is not None and aisle not in generated:
                generated[aisle] = invoke("layout", "--preset", cfg.get("preset", "mega"),
                                          "--aisle-width", str(aisle))
            layout = layout_variant(generated.get(aisle, base), fleet, aisle, placement)
            write(layout_file, layout)
            validation = invoke("validate", "--layout", layout_file)
            spec["warnings"] = validation["warning_count"]
        except (ValueError, subprocess.TimeoutExpired) as e:
            spec["error"] = str(e)
        for policy, (j, seed) in product(variants, enumerate(seeds)):
            tasks.append((layout_file, j, dict(spec, seed=seed, policy=policy, index=len(tasks))))

    def execute(task):
        layout_file, j, row = task
        if "error" in row:
            return row
        target = out / f"run-{row['index']}.json"
        if target.exists():
            return json.loads(target.read_text())
        flags = []
        for role, path in variants[row["policy"]].items():
            flags.extend([f"--{role}-model", root / path])
        start = time.monotonic()
        try:
            report = invoke("run", "--layout", layout_file, "--shift-plan", out / f"demand-{j}.json",
                            "--drain-seconds", str(cfg.get("drain_seconds", 0)), *flags)
        except (ValueError, subprocess.TimeoutExpired) as e:
            return dict(row, error=str(e))
        elapsed = time.monotonic() - start
        kpi = report["kpi"]
        stats = report["shift"]["stats"]
        unmet = stats["inbound_requested"] + stats["outbound_requested"] - kpi["completed_orders"] - kpi["completed_putaways"]
        cost = kpi["total_energy_wh"] * kwh / 1000 + kpi["sim_time_s"] * row["fleet"] * hourly / 3600
        row.update(**kpi, **stats, unfulfilled=unmet, cost=cost, wall_seconds=elapsed,
                   completed_relocations=report["completed_relocations"], physics_hash=report["physics_hash"],
                   demand_hash=report["shift"]["demand_hash"], real_time_factor=kpi["sim_time_s"] / elapsed)
        write(target, row)
        return row

    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(execute, tasks):
            rows.append(row)
            print(f"{len(rows)}/{len(tasks)}", row.get("error", row.get("physics_hash")), flush=True)
    with (out / "runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    report = summary(rows, seeds)
    report["costs"] = costs
    if not costs:
        report["lowest_unit_cost_at_95pct_peak_orders"] = None
    report["pillars"] = "regenerated" if regenerate else "fixed"
    report["duration"] = round(plan["hours"] * 60, 3)
    report["drain"] = cfg.get("drain_seconds", 0)
    write(out / "summary.json", report)
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(report, allow_nan=False).replace("<", r"\u003c")
    (out / "report.html").write_text(template.replace("__EXPERIMENT__", payload))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=ROOT / "target/release/ovo-server")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    result = run(args.config, args.out, args.engine, args.jobs)
    print(f"{len(result['groups'])} matched groups, {result['failed']} failed runs")
    raise SystemExit(1 if result["failed"] else 0)
