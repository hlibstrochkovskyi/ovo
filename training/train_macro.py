"""Cross-entropy policy search over complete event-driven warehouse shifts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from mlp import Mlp
from ovo_env import ovo

ROOT = Path(__file__).resolve().parents[1]


def reward(m):
    if "completed_arrivals" in m:
        return (
            m["completed_arrivals"]
            - 0.6 * m["late_orders"]
            - 0.5 * (m["rejected_arrivals"] + m["blocked_arrivals"])
            - m["total_energy_wh"] / 2500
            - m["empty_distance_m"] / 5000
        )
    return (
        m["completed_orders"]
        + m["completed_putaways"]
        - 0.5 * m["late_orders"]
        - m["traffic_wait_s"] / 600.0
        - m["deadlocks_broken"] / 40.0
        - m["safety_shield_triggers"] / 200.0
        - 50.0 * m["total_collisions"]
    )


class PhysicalMacroEnv:
    def __init__(self, *, engine, preset="hub", fleets=(20, 60), plan=None, drain_seconds=300, jobs=3, threads=2):
        self.engine = Path(engine)
        self.preset = preset
        self.fleets = tuple(fleets)
        self.plan = plan or json.loads((ROOT / "examples/waves.json").read_text())
        self.drain_seconds = drain_seconds
        self.jobs = jobs
        self.threads = threads

    def evaluate_json(self, seeds, policies):
        if not seeds:
            raise ValueError("seeds must be nonempty")
        env = dict(os.environ, RAYON_NUM_THREADS=str(self.threads))
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan_files = {}
            for s in seeds:
                p = tmp_dir / f"plan-{s}.json"
                p.write_text(json.dumps(dict(self.plan, seed=int(s))))
                plan_files[s] = p
            policy_files = []
            for idx, (disp, slot) in enumerate(policies):
                df = sf = None
                if disp is not None:
                    df = tmp_dir / f"disp-{idx}.json"
                    df.write_text(disp)
                if slot is not None:
                    sf = tmp_dir / f"slot-{idx}.json"
                    sf.write_text(slot)
                policy_files.append((df, sf))

            tasks = [
                (pi, si, fleet)
                for pi in range(len(policies))
                for si, _ in enumerate(seeds)
                for fleet in self.fleets
            ]

            def run_one(item):
                pi, si, fleet = item
                df, sf = policy_files[pi]
                cmd = [
                    str(self.engine), "run",
                    "--preset", self.preset,
                    "--fleet", str(fleet),
                    "--shift-plan", str(plan_files[seeds[si]]),
                    "--drain-seconds", str(self.drain_seconds),
                ]
                if df is not None:
                    cmd.extend(["--dispatcher-model", str(df)])
                if sf is not None:
                    cmd.extend(["--slotter-model", str(sf)])
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
                if proc.returncode:
                    raise RuntimeError((proc.stderr or proc.stdout)[:800])
                kpi = json.loads(proc.stdout)["kpi"]
                return pi, kpi

            grouped = [[] for _ in range(len(policies))]
            pool = ThreadPoolExecutor(max_workers=self.jobs)
            try:
                futures = [pool.submit(run_one, item) for item in tasks]
                for fut in futures:
                    pi, kpi = fut.result()
                    grouped[pi].append(kpi)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)
            return json.dumps(grouped)


def evaluate(env, seeds, pairs):
    policies = [tuple(json.dumps(m, allow_nan=False) if m else None for m in pair) for pair in pairs]
    rows = json.loads(env.evaluate_json(seeds, policies))
    return [
        {
            "reward": float(np.mean([reward(m) for m in batch])),
            **{key: float(np.mean([m[key] for m in batch])) for key in batch[0] if key != "docks"},
        }
        for batch in rows
    ]


def initial_network(weights):
    n = len(weights)
    net = Mlp([n, n, 1], linear_output=True)
    net.weights[0][:] = np.eye(n) * 0.5
    net.weights[1][:] = weights
    return net


def parameters(nets):
    return [p for net in nets for p in (net.weights[0], net.biases[0], net.weights[1])]


def export_pair(nets, vector, version):
    offset = 0
    for p in parameters(nets):
        p[:] = vector[offset:offset + p.size].reshape(p.shape)
        offset += p.size
    return tuple(net.export(role, version) for net, role in zip(nets, ["dispatcher", "slotter"]))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def train(out, *, rounds, seed, env, population=16, episodes=4, validation_count=8, test_count=16):
    if min(rounds, episodes, validation_count, test_count) < 1 or population < 4:
        raise ValueError("use positive round, episode, validation, and test counts and at least four candidates")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    nets = [initial_network([-0.25, -1, -0.25, 3.5, 2, 0, -0.12]),
            initial_network([-0.6, -1, -0.25, -0.15, 0.1, 0])]
    center = np.concatenate([p.ravel() for p in parameters(nets)])
    sigma = np.full(center.shape, 0.13)
    holdout = validation_count + test_count
    draws = rng.choice(2**32, size=rounds * episodes + holdout, replace=False).tolist()
    n = len(draws)
    validation, test = draws[n - holdout:n - test_count], draws[n - test_count:]
    report = {"kind": "macro", "seed": seed, "validation_seeds": validation, "history": [],
              "baseline": evaluate(env, validation, [(None, None)])[0]}
    best = -np.inf
    for version in range(1, rounds + 1):
        seeds = draws[(version - 1) * episodes:version * episodes]
        candidates = rng.normal(center, sigma, size=(population, len(center)))
        candidates[0] = center
        pairs = [export_pair(nets, x, version) for x in candidates]
        scores = evaluate(env, seeds, pairs)
        ranking = np.argsort([-s["reward"] for s in scores], kind="stable")
        elite = candidates[ranking[:population // 4]]
        center = 0.25 * center + 0.75 * elite.mean(axis=0)
        sigma = np.maximum(0.025, 0.6 * sigma + 0.4 * elite.std(axis=0))
        pair = pairs[ranking[0]]
        measured = evaluate(env, validation, [pair])[0]
        if measured["reward"] > best:
            best, winner = measured["reward"], pair
            report["best"] = version
        for model in pair:
            write(out / f"{model['name']}_v{version}.json", model)
        report["history"].append({"version": version, "train_seeds": seeds,
                                  "train_reward": scores[ranking[0]]["reward"], **measured})
        write(out / "progress.json", report)
        print(f"v{version} validation reward {measured['reward']:.2f}", flush=True)
    for model in winner:
        write(out / (model["name"] + ".json"), model)
    d, s = winner
    report["test_seeds"] = test
    report["test"] = dict(zip(["baseline", "dispatcher", "slotter", "both"],
                              evaluate(env, test, [(None, None), (d, None), (None, s), winner])))
    write(out / "progress.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", type=Path, help="Warehouse JSON including fleet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--hours", type=float, default=0.5)
    parser.add_argument("--fleet", type=int, default=20)
    parser.add_argument("--rate", type=float, default=720)
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--preset", default="hub")
    parser.add_argument("--fleets", type=int, nargs="+", default=[20, 60])
    parser.add_argument("--plan", type=Path, default=ROOT / "examples/waves.json")
    parser.add_argument("--drain-seconds", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--engine", type=Path, default=ROOT / "target/release/ovo-server")
    parser.add_argument("--val-seeds", type=int, default=8)
    parser.add_argument("--test-seeds", type=int, default=16)
    args = parser.parse_args()
    if args.physical:
        env = PhysicalMacroEnv(
            engine=args.engine,
            preset=args.preset,
            fleets=args.fleets,
            plan=json.loads(args.plan.read_text()),
            drain_seconds=args.drain_seconds,
            jobs=args.jobs,
            threads=args.threads,
        )
    else:
        env = ovo.PyVecMacroEnv(args.hours, args.fleet, args.rate,
                                layout_json=args.layout.read_text() if args.layout else None)
    train(
        args.out,
        env=env,
        seed=args.seed,
        rounds=args.rounds,
        population=args.population,
        episodes=args.episodes,
        validation_count=args.val_seeds,
        test_count=args.test_seeds,
    )
