import argparse
import json
from pathlib import Path
import time

import numpy as np

from mlp import Mlp
from ovo_env import evaluate, ovo

INSERT_PHASE = 2 / 8
SDF = slice(14, 20)
LIDAR = slice(20, 52)
STAGE_NAMES = ["straight", "angled", "right_angle", "tight_random", "drive", "loaded", "reverse_loaded", "parking", "crossing", "shared_crossing"]


def insert_mask(obs):
    return np.isclose(obs[:, 7], INSERT_PHASE)


def policy_mask(obs):
    return insert_mask(obs) | np.isclose(obs[:, 7], 0.0)


def perception_noise(p):
    def augment(x, rng):
        rows = rng.random(len(x)) < p
        n = int(rows.sum())
        x[rows, SDF] = rng.uniform(-1.0, 1.0, (n, SDF.stop - SDF.start))
        x[rows, LIDAR] = rng.uniform(0.0, 1.0, (n, LIDAR.stop - LIDAR.start))
        return x

    return augment if p > 0 else None


def record_demos(stages, envs, steps, seed, width):
    xs, ys = [], []
    for stage in stages:
        env = ovo.PyVecMicroEnv(envs, seed=seed + stage, stage=stage, aisle_width_m=width)
        x, y, _ = env.record_bc(steps * (2 if stage == 9 else 1))
        keep = policy_mask(x)
        xs.append(x[keep])
        ys.append(y[keep])
    return np.concatenate(xs).astype(np.float64), np.concatenate(ys).astype(np.float64)


def dagger_rollout(net, stages, envs, steps, seed, beta, width, rng):
    xs, ys = [], []
    stats = {"learner_steps": 0, "successes": 0, "failures": 0}
    for stage in stages:
        env = ovo.PyVecMicroEnv(envs, seed=seed + stage, stage=stage, aisle_width_m=width)
        obs = np.empty((envs, env.obs_dim), dtype=np.float32)
        expert = np.empty((envs, 2), dtype=np.float32)
        rewards = np.empty(envs, dtype=np.float32)
        terminated = np.empty(envs, dtype=np.uint8)
        truncated = np.empty(envs, dtype=np.uint8)
        env.reset_into(obs)
        if stage == 9:
            env.set_partner(json.dumps(net.export("partner", 0)))
        for _ in range(steps):
            if stage == 9:
                inputs, labels = zip(*env.partner_labels())
                xs.append(np.asarray(inputs))
                ys.append(np.asarray(labels))
            env.expert_into(expert)
            mask = policy_mask(obs)
            xs.append(obs[mask].copy())
            ys.append(expert[mask].copy())
            learner = mask & (rng.random(envs) >= beta)
            actions = expert.copy()
            if learner.any():
                actions[learner] = net.predict(obs[learner]).astype(np.float32)
            stats["learner_steps"] += int(learner.sum())
            env.step_into(actions, obs, rewards, terminated, truncated)
            for _, success, _ in env.episode_ends():
                stats["successes" if success else "failures"] += 1
    return np.concatenate(xs).astype(np.float64), np.concatenate(ys).astype(np.float64), stats


def summarize(results):
    return {
        STAGE_NAMES[r["stage"]]: {
            "success_rate": r["successes"] / r["episodes"],
            "collision_rate": r["collisions"] / r["episodes"],
            "timeout_rate": r["timeouts"] / r["episodes"],
            "mean_steps": r["mean_steps"],
            "mean_reward": r["mean_reward"],
        }
        for r in results
    }


def format_row(label, summary):
    cells = " ".join(
        f"{name[:8]:>8}={s['success_rate']:.2f}/{s['collision_rate']:.2f}" for name, s in summary.items()
    )
    return f"{label:>7} {cells}"


def main():
    parser = argparse.ArgumentParser(description="Train the maneuver pilot with behavior cloning and DAgger.")
    parser.add_argument("--out", type=Path, default=Path("training/runs/pilot"))
    parser.add_argument("--stages", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--rounds", type=int, default=20, help="model versions to train (v1 is pure cloning)")
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[1, 5, 10, 20])
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--demo-steps", type=int, default=400, help="expert steps per environment and stage")
    parser.add_argument("--dagger-steps", type=int, default=240, help="rollout steps per environment and stage")
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    parser.add_argument("--epochs", type=int, default=30, help="epochs for v1; later rounds use a third")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--perception-noise", type=float, default=0.5,
                        help="share of training samples with randomized clearance and lidar inputs")
    parser.add_argument("--max-samples", type=int, default=400_000)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--eval-seed", type=int, default=1_000_003)
    parser.add_argument("--aisle-width", type=float, default=4.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-demos", action="store_true")
    args = parser.parse_args()
    if any(s not in range(len(STAGE_NAMES)) for s in args.stages):
        parser.error("unknown driving exercise")
    if not 1 <= args.rounds or any(c < 1 for c in args.checkpoints):
        parser.error("rounds and checkpoints must be positive")
    checkpoints = {c for c in args.checkpoints if c <= args.rounds} | {args.rounds}

    if not 0.0 <= args.perception_noise <= 1.0:
        parser.error("perception noise must be in [0, 1]")
    augment = perception_noise(args.perception_noise)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def eval_model(model):
        return summarize(evaluate(model, args.stages, args.eval_episodes, args.eval_seed, args.aisle_width))

    expert = eval_model(None)
    print(format_row("expert", expert), flush=True)

    x, y = record_demos(args.stages, args.envs, args.demo_steps, args.seed * 1000, args.aisle_width)
    if args.save_demos:
        np.savez_compressed(args.out / "expert.npz", observations=x.astype(np.float32), actions=y.astype(np.float32))
    net = Mlp([x.shape[1], *args.hidden, 2], seed=args.seed)
    net.fit_normalizer(x)
    history = []
    for version in range(1, args.rounds + 1):
        rollout = None
        if version > 1:
            beta = 0.5 ** (version - 1)
            seed = args.seed * 1000 + 100 * version
            dx, dy, rollout = dagger_rollout(
                net, args.stages, args.envs, args.dagger_steps, seed, beta, args.aisle_width, rng
            )
            x, y = np.concatenate([x, dx]), np.concatenate([y, dy])
            if len(x) > args.max_samples:
                keep = rng.choice(len(x), args.max_samples, replace=False)
                x, y = x[keep], y[keep]
        epochs = args.epochs if version == 1 else max(1, args.epochs // 3)
        loss = net.fit(x, y, epochs, args.lr, args.batch, rng, augment=augment)
        model = net.export("driving_school_pilot", version)
        model["pilot_stages"] = args.stages
        summary = eval_model(model)
        entry = {
            "version": version,
            "samples": len(x),
            "loss": loss,
            "rollout": rollout,
            "eval": summary,
            "elapsed_s": round(time.time() - started, 1),
        }
        if version in checkpoints:
            path = args.out / f"pilot_v{version}.json"
            path.write_text(json.dumps(model, allow_nan=False))
            entry["checkpoint"] = path.name
        history.append(entry)
        print(format_row(f"v{version}", summary), f"loss={loss:.5f} n={len(x)}", flush=True)
        (args.out / "progress.json").write_text(json.dumps({
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "expert": expert,
            "history": history,
        }, indent=2))


if __name__ == "__main__":
    main()
