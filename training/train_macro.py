import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from mlp import Mlp, cosine_lr
from ovo_env import ovo

ROOT = Path(__file__).resolve().parents[1]
SLOT_V2_DIM = 14
DISPATCH_V2_DIM = 16
ROUTER_FEAT_DIM = 8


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
        - 2.0 * float(np.log1p(m["safety_shield_triggers"] / 20.0))
        - 50.0 * m["total_collisions"]
    )


class PhysicalMacroEnv:
    def __init__(
        self,
        *,
        engine,
        preset="hub",
        fleets=(20, 60),
        scenarios=None,
        plan=None,
        drain_seconds=300,
        jobs=3,
        threads=2,
        fixed_pilot=None,
        fixed_router=None,
    ):
        self.engine = Path(engine)
        self.scenarios = tuple(scenarios) if scenarios else tuple((preset, f) for f in fleets)
        self.plan = plan or json.loads((ROOT / "examples/waves.json").read_text())
        self.drain_seconds = drain_seconds
        self.jobs = jobs
        self.threads = threads
        self.fixed_pilot = Path(fixed_pilot) if fixed_pilot else None
        self.fixed_router = Path(fixed_router) if fixed_router else None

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
            for idx, item in enumerate(policies):
                disp = item[0]
                slot = item[1]
                rtr = item[2] if len(item) > 2 else None
                plt = item[3] if len(item) > 3 else None
                paths = []
                for tag, content in (("disp", disp), ("slot", slot), ("router", rtr), ("pilot", plt)):
                    if content is not None:
                        f = tmp_dir / f"{tag}-{idx}.json"
                        f.write_text(content)
                        paths.append(f)
                    else:
                        paths.append(None)
                policy_files.append(tuple(paths))

            tasks = [
                (pi, si, preset, fleet)
                for pi in range(len(policies))
                for si in range(len(seeds))
                for preset, fleet in self.scenarios
            ]

            def run_one(item):
                pi, si, preset, fleet = item
                df, sf, rf, pf = policy_files[pi]
                cmd = [
                    str(self.engine), "run",
                    "--preset", str(preset),
                    "--fleet", str(fleet),
                    "--shift-plan", str(plan_files[seeds[si]]),
                    "--drain-seconds", str(self.drain_seconds),
                ]
                if df is not None:
                    cmd.extend(["--dispatcher-model", str(df)])
                if sf is not None:
                    cmd.extend(["--slotter-model", str(sf)])
                router_path = rf or self.fixed_router
                if router_path is not None:
                    cmd.extend(["--router-model", str(router_path)])
                pilot_path = pf or self.fixed_pilot
                if pilot_path is not None:
                    cmd.extend(["--pilot-model", str(pilot_path)])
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


def initial_v2_network(in_dim, hidden, residual_scale, seed):
    sizes = [in_dim, 1] if hidden <= 0 else [in_dim, hidden, 1]
    net = Mlp(
        sizes,
        seed=seed,
        linear_output=False,
        activation="silu",
        layer_norm=(hidden > 0),
        residual_scale=residual_scale,
        orthogonal=(hidden > 0),
    )
    net.zero_output()
    return net


def parameters(nets):
    out = []
    for net in nets:
        if net is None:
            continue
        if (
            not net.layer_norm
            and net.residual_scale is None
            and net.linear_output
            and len(net.weights) == 2
        ):
            out.extend((net.weights[0], net.biases[0], net.weights[1]))
        else:
            out.extend(net.params)
    return out


def weight_mask(nets):
    masks = []
    for net in nets:
        if net is None:
            continue
        weight_ids = {id(w) for w in net.weights}
        for p in parameters([net]):
            masks.append(np.full(p.size, id(p) in weight_ids, dtype=bool))
    return np.concatenate(masks) if masks else np.zeros(0, dtype=bool)


def pack_params(nets):
    return np.concatenate([p.ravel() for p in parameters(nets)])


def unpack_and_export(nets, roles, vector, version, fixed_models):
    offset = 0
    for p in parameters(nets):
        p[:] = vector[offset : offset + p.size].reshape(p.shape)
        offset += p.size
    exported = []
    for net, role, fixed in zip(nets, roles, fixed_models):
        if net is not None:
            exported.append(net.export(role, version))
        else:
            exported.append(fixed)
    return tuple(exported)


def centered_ranks(values):
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n <= 1 or np.all(arr == arr[0]):
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(arr, kind="stable")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks / (n - 1) - 0.5


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def _draw_seeds(rng, count, exclude):
    out = []
    seen = set(exclude)
    while len(out) < count:
        s = int(rng.integers(100, 2**31))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def train(
    out,
    *,
    rounds,
    seed,
    env,
    population=16,
    episodes=4,
    validation_count=8,
    test_count=16,
    algorithm="cem",
    mode="v1",
    role="both",
    hidden=16,
    sigma_init=0.13,
    sigma_min=0.025,
    lr=0.04,
    weight_decay=1e-4,
    init_dispatcher=None,
    init_slotter=None,
    init_router=None,
    exclude_seeds=(7, 13),
):
    if min(rounds, episodes, validation_count, test_count) < 1 or population < 4:
        raise ValueError("use positive round, episode, validation, and test counts and at least four candidates")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    roles = ["dispatcher", "slotter", "router"] if role == "router" else ["dispatcher", "slotter"]
    fixed_disp = json.loads(Path(init_dispatcher).read_text()) if init_dispatcher else None
    fixed_slot = json.loads(Path(init_slotter).read_text()) if init_slotter else None
    fixed_router = json.loads(Path(init_router).read_text()) if init_router else None

    if role == "router":
        router_net = (
            Mlp.from_export(fixed_router)
            if fixed_router is not None
            else initial_v2_network(ROUTER_FEAT_DIM, hidden, 15.0, seed + 47)
        )
        active_nets = [None, None, router_net]
        fixed_models = [fixed_disp, fixed_slot, None]
    else:
        if mode == "v2":
            disp_net = (
                Mlp.from_export(fixed_disp)
                if fixed_disp is not None
                else initial_v2_network(DISPATCH_V2_DIM, hidden, 25.0, seed + 11)
            )
            slot_net = (
                Mlp.from_export(fixed_slot)
                if fixed_slot is not None
                else initial_v2_network(SLOT_V2_DIM, hidden, 20.0, seed + 29)
            )
        else:
            disp_net = (
                Mlp.from_export(fixed_disp)
                if fixed_disp is not None
                else initial_network([-0.25, -1, -0.25, 3.5, 2, 0, -0.12])
            )
            slot_net = (
                Mlp.from_export(fixed_slot)
                if fixed_slot is not None
                else initial_network([-0.6, -1, -0.25, -0.15, 0.1, 0])
            )

        active_nets = [
            disp_net if role in ("both", "dispatcher") else None,
            slot_net if role in ("both", "slotter") else None,
        ]
        fixed_models = [
            None if role in ("both", "dispatcher") else fixed_disp,
            None if role in ("both", "slotter") else fixed_slot,
        ]

    center = pack_params(active_nets)
    decay_mask = weight_mask(active_nets)
    sigma = np.full(center.shape, sigma_init, dtype=np.float64)
    holdout = validation_count + test_count
    draws = _draw_seeds(rng, rounds * episodes + holdout, exclude_seeds)
    n = len(draws)
    validation, test = draws[n - holdout : n - test_count], draws[n - test_count :]
    report = {
        "kind": "macro",
        "algorithm": algorithm,
        "mode": mode,
        "role": role,
        "seed": seed,
        "validation_seeds": validation,
        "history": [],
        "baseline": evaluate(env, validation, [(None, None)])[0],
    }
    best_pair = unpack_and_export(active_nets, roles, center, 0, fixed_models)
    best_val = evaluate(env, validation, [best_pair])[0]
    best = best_val["reward"]
    winner = best_pair
    report["best"] = 0
    report["initial"] = best_val
    for r_name, net, model in zip(roles, active_nets, best_pair):
        if net is not None and model is not None:
            write(out / f"{r_name}_v0.json", model)
    report["history"].append({"version": 0, "train_seeds": [], "train_reward": best, **best_val})
    print(f"baseline val {report['baseline']['reward']:.2f} | init val {best:.2f}", flush=True)

    adam_m = np.zeros_like(center)
    adam_v = np.zeros_like(center)

    for version in range(1, rounds + 1):
        seeds = draws[(version - 1) * episodes : version * episodes]
        if algorithm == "es":
            cur_sigma = cosine_lr(sigma_init, version - 1, rounds, min_ratio=max(0.1, sigma_min / max(sigma_init, 1e-6)))
            cur_lr = cosine_lr(lr, version - 1, rounds, min_ratio=0.15)
            pairs_n = max(2, population // 2)
            eps = rng.standard_normal((pairs_n, len(center)))
            candidates = np.vstack([center[None, :], center + cur_sigma * eps, center - cur_sigma * eps])
            exported = [unpack_and_export(active_nets, roles, x, version, fixed_models) for x in candidates]
            scores = evaluate(env, seeds, exported)
            pert_rewards = np.asarray([s["reward"] for s in scores[1:]], dtype=np.float64)
            shaped = centered_ranks(pert_rewards)
            plus_r = shaped[:pairs_n]
            minus_r = shaped[pairs_n:]
            grad = ((plus_r - minus_r)[:, None] * eps).mean(axis=0) / (2.0 * cur_sigma)
            adam_m = 0.9 * adam_m + 0.1 * grad
            adam_v = 0.999 * adam_v + 0.001 * (grad * grad)
            m_hat = adam_m / (1.0 - 0.9**version)
            v_hat = adam_v / (1.0 - 0.999**version)
            center = np.where(decay_mask, center * (1.0 - cur_lr * weight_decay), center) + cur_lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            updated_pair = unpack_and_export(active_nets, roles, center, version, fixed_models)
            best_train_idx = int(np.argmax([s["reward"] for s in scores]))
            probe = [updated_pair] if best_train_idx == 0 else [updated_pair, exported[best_train_idx]]
            val_scores = evaluate(env, validation, probe)
            pick = int(np.argmax([s["reward"] for s in val_scores]))
            pair = probe[pick]
            measured = val_scores[pick]
            train_best_reward = scores[best_train_idx]["reward"]
        else:
            candidates = rng.normal(center, sigma, size=(population, len(center)))
            candidates[0] = center
            exported = [unpack_and_export(active_nets, roles, x, version, fixed_models) for x in candidates]
            scores = evaluate(env, seeds, exported)
            ranking = np.argsort([-s["reward"] for s in scores], kind="stable")
            elite = candidates[ranking[: max(2, population // 4)]]
            center = 0.25 * center + 0.75 * elite.mean(axis=0)
            sigma = np.maximum(sigma_min, 0.6 * sigma + 0.4 * elite.std(axis=0))
            pair = exported[ranking[0]]
            measured = evaluate(env, validation, [pair])[0]
            train_best_reward = scores[ranking[0]]["reward"]

        if measured["reward"] > best:
            best, winner = measured["reward"], pair
            report["best"] = version
        for r_name, net, model in zip(roles, active_nets, pair):
            if net is not None and model is not None:
                write(out / f"{r_name}_v{version}.json", model)
        report["history"].append({
            "version": version,
            "train_seeds": seeds,
            "train_reward": train_best_reward,
            **measured,
        })
        write(out / "progress.json", report)
        print(
            f"v{version} train={train_best_reward:.2f} val={measured['reward']:.2f} best={best:.2f} (v{report['best']})",
            flush=True,
        )

    for r_name, net, model in zip(roles, active_nets, winner):
        if net is not None and model is not None:
            write(out / f"{r_name}.json", model)
    report["test_seeds"] = test
    if role == "router":
        d, s, r = winner
        eval_list = [(None, None, None), (d, s, None), (None, None, r), (d, s, r)]
        report["test"] = dict(zip(["baseline", "macro", "router", "all"], evaluate(env, test, eval_list)))
    else:
        d, s = winner
        eval_list = [(None, None), (d, None), (None, s), winner]
        report["test"] = dict(zip(["baseline", "dispatcher", "slotter", "both"], evaluate(env, test, eval_list)))
    write(out / "progress.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evolutionary policy search for warehouse macro policies.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", type=Path, help="Warehouse JSON including fleet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--hours", type=float, default=0.5)
    parser.add_argument("--fleet", type=int, default=20)
    parser.add_argument("--rate", type=float, default=720)
    parser.add_argument("--algorithm", choices=("cem", "es"), default="es")
    parser.add_argument("--mode", choices=("v1", "v2"), default="v2")
    parser.add_argument("--role", choices=("both", "dispatcher", "slotter", "router"), default="both")
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--sigma-min", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--init-dispatcher", type=Path, default=None)
    parser.add_argument("--init-slotter", type=Path, default=None)
    parser.add_argument("--init-router", type=Path, default=None)
    parser.add_argument("--fixed-pilot", type=Path, default=None)
    parser.add_argument("--fixed-router", type=Path, default=None)
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--preset", default="hub")
    parser.add_argument("--fleets", type=int, nargs="+", default=[20, 60])
    parser.add_argument("--scenarios", nargs="+", default=None, help="preset:fleet pairs, e.g. hub:20 hub:40 hub:60")
    parser.add_argument("--plan", type=Path, default=ROOT / "examples/waves.json")
    parser.add_argument("--drain-seconds", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--engine", type=Path, default=ROOT / "target/release/ovo-server")
    parser.add_argument("--val-seeds", type=int, default=8)
    parser.add_argument("--test-seeds", type=int, default=16)
    args = parser.parse_args()
    if args.role == "router" and not args.physical:
        parser.error("--role router requires --physical")
    scenarios = None
    if args.scenarios:
        scenarios = [(s.split(":")[0], int(s.split(":")[1])) for s in args.scenarios]
    if args.physical:
        env = PhysicalMacroEnv(
            engine=args.engine,
            preset=args.preset,
            fleets=args.fleets,
            scenarios=scenarios,
            plan=json.loads(args.plan.read_text()),
            drain_seconds=args.drain_seconds,
            jobs=args.jobs,
            threads=args.threads,
            fixed_pilot=args.fixed_pilot,
            fixed_router=args.fixed_router,
        )
    else:
        env = ovo.PyVecMacroEnv(
            args.hours,
            args.fleet,
            args.rate,
            layout_json=args.layout.read_text() if args.layout else None,
        )
    train(
        args.out,
        env=env,
        seed=args.seed,
        rounds=args.rounds,
        population=args.population,
        episodes=args.episodes,
        validation_count=args.val_seeds,
        test_count=args.test_seeds,
        algorithm=args.algorithm,
        mode=args.mode,
        role=args.role,
        hidden=args.hidden,
        sigma_init=args.sigma,
        sigma_min=args.sigma_min,
        lr=args.lr,
        weight_decay=args.weight_decay,
        init_dispatcher=args.init_dispatcher,
        init_slotter=args.init_slotter,
        init_router=args.init_router,
    )
