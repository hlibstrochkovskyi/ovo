"""Reinforcement fine-tuning of a cloned driving-school pilot with PPO.

Cloning can only approach the expert, and the expert itself hits the rack on
part of the angled starts. PPO starts from a cloned checkpoint (the mean of a
Gaussian policy) and optimizes the micro environment's reward directly. Versions
continue the numbering of the initial checkpoint, so the progress reads as one
line from v1 (cloning) through DAgger to the PPO versions.

PPO trains on the stages where the network drives the whole episode (straight
and angled insertion). Evaluation covers every stage, where the expert performs
the approach and the network the insertion, as in the warehouse.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from mlp import Mlp
from ovo_env import evaluate, ovo
from train_pilot import STAGE_NAMES, format_row, insert_mask, summarize

LOG_2PI = np.log(2 * np.pi)


def gaussian_logp(actions, mean, log_std):
    z = (actions - mean) / np.exp(log_std)
    return np.sum(-0.5 * z * z - log_std - 0.5 * LOG_2PI, axis=1)


class Rollouts:
    def __init__(self, stages, envs, seed, width):
        per = max(1, envs // len(stages))
        self.envs = [
            ovo.PyVecMicroEnv(per, seed=seed + 31 * stage, stage=stage, aisle_width_m=width)
            for stage in stages
        ]
        self.n = per * len(stages)
        dim = self.envs[0].obs_dim
        self.obs = np.empty((self.n, dim), dtype=np.float32)
        self.expert = np.empty((self.n, 2), dtype=np.float32)
        self.rewards = np.empty(self.n, dtype=np.float32)
        self.terminated = np.empty(self.n, dtype=np.uint8)
        self.truncated = np.empty(self.n, dtype=np.uint8)
        self.bounds = [(i * per, (i + 1) * per) for i in range(len(stages))]
        for env, (a, b) in zip(self.envs, self.bounds):
            view = np.empty((b - a, dim), dtype=np.float32)
            env.reset_into(view)
            self.obs[a:b] = view

    def expert_labels(self):
        for env, (a, b) in zip(self.envs, self.bounds):
            labels = np.empty((b - a, 2), dtype=np.float32)
            env.expert_into(labels)
            self.expert[a:b] = labels
        return self.expert

    def step(self, actions):
        """Advance every environment; returns final observations of truncated episodes and outcomes."""
        finals = {}
        outcomes = []
        for env, (a, b) in zip(self.envs, self.bounds):
            obs = np.empty((b - a, self.obs.shape[1]), dtype=np.float32)
            rew = np.empty(b - a, dtype=np.float32)
            term = np.empty(b - a, dtype=np.uint8)
            trunc = np.empty(b - a, dtype=np.uint8)
            env.step_into(np.ascontiguousarray(actions[a:b], dtype=np.float32), obs, rew, term, trunc)
            self.obs[a:b], self.rewards[a:b] = obs, rew
            self.terminated[a:b], self.truncated[a:b] = term, trunc
            for i, success, final in env.episode_ends():
                finals[a + i] = np.asarray(final, dtype=np.float32)
                outcomes.append("success" if success else "timeout" if trunc[i] else "collision")
        return finals, outcomes


def score(summary):
    """Mean success minus mean collision rate across the evaluated stages."""
    return float(np.mean([s["success_rate"] - s["collision_rate"] for s in summary.values()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, required=True, help="cloned checkpoint from train_pilot.py")
    parser.add_argument("--out", type=Path, default=Path("training/runs/pilot_ppo"))
    parser.add_argument("--stages", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--eval-stages", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--value-lr", type=float, default=1e-3)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--log-std", type=float, nargs=2, default=[-1.6, -2.6],
                        help="exploration log std at the first and last iteration")
    parser.add_argument("--bc-coef", type=float, default=0.05,
                        help="initial weight of the expert-imitation term, decayed to zero")
    parser.add_argument("--value-scale", type=float, default=10.0)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--eval-seed", type=int, default=1_000_003)
    parser.add_argument("--aisle-width", type=float, default=4.2)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if any(s not in (0, 1) for s in args.stages):
        parser.error("PPO trains on stages 0 and 1, where the network drives the whole episode")
    if args.iterations < 1 or args.checkpoint_every < 1:
        parser.error("iterations and checkpoint interval must be positive")

    init = json.loads(args.init.read_text())
    policy = Mlp.from_export(init)
    base_version = int(init["version"])
    rng = np.random.default_rng(args.seed)
    roll = Rollouts(args.stages, args.envs, args.seed * 1000, args.aisle_width)
    n, t_max, dim = roll.n, args.horizon, roll.obs.shape[1]
    value = Mlp([dim, 64, 64, 1], seed=args.seed, linear_output=True)
    value.fit_normalizer(roll.obs.astype(np.float64))
    args.out.mkdir(parents=True, exist_ok=True)

    def eval_model(model):
        return summarize(evaluate(model, args.eval_stages, args.eval_episodes, args.eval_seed, args.aisle_width))

    start = eval_model(init)
    print(format_row(f"v{base_version}", start), "(initial)", flush=True)
    history = [{"version": base_version, "iteration": 0, "eval": start}]
    best = (score(start), base_version)
    started = time.time()

    obs_buf = np.empty((t_max, n, dim))
    act_buf = np.empty((t_max, n, 2))
    logp_buf = np.empty((t_max, n))
    rew_buf = np.empty((t_max, n))
    done_buf = np.empty((t_max, n))
    val_buf = np.empty((t_max, n))
    exp_buf = np.empty((t_max, n, 2))

    for it in range(1, args.iterations + 1):
        frac = (it - 1) / max(1, args.iterations - 1)
        log_std = args.log_std[0] + frac * (args.log_std[1] - args.log_std[0])
        bc_coef = args.bc_coef * (1.0 - frac)
        outcomes = []
        for t in range(t_max):
            obs = roll.obs.astype(np.float64)
            if not insert_mask(roll.obs).all():
                raise RuntimeError("PPO stages must stay in the insertion phase")
            mean = policy.predict(obs)
            actions = mean + np.exp(log_std) * rng.standard_normal(mean.shape)
            obs_buf[t], act_buf[t], exp_buf[t] = obs, actions, roll.expert_labels()
            logp_buf[t] = gaussian_logp(actions, mean, log_std)
            val_buf[t] = value.predict(obs)[:, 0] * args.value_scale
            finals, ended = roll.step(actions)
            outcomes += ended
            rew_buf[t] = roll.rewards
            done_buf[t] = roll.terminated | roll.truncated
            truncated = np.flatnonzero(roll.truncated)
            if len(truncated):
                tail = np.stack([finals[i] for i in truncated]).astype(np.float64)
                rew_buf[t, truncated] += args.gamma * value.predict(tail)[:, 0] * args.value_scale

        next_value = value.predict(roll.obs.astype(np.float64))[:, 0] * args.value_scale
        adv = np.zeros((t_max, n))
        last = np.zeros(n)
        for t in reversed(range(t_max)):
            live = 1.0 - done_buf[t]
            following = next_value if t == t_max - 1 else val_buf[t + 1]
            delta = rew_buf[t] + args.gamma * following * live - val_buf[t]
            last = delta + args.gamma * args.lam * live * last
            adv[t] = last
        returns = (adv + val_buf).reshape(-1)
        obs_flat = obs_buf.reshape(-1, dim)
        act_flat = act_buf.reshape(-1, 2)
        exp_flat = exp_buf.reshape(-1, 2)
        logp_old = logp_buf.reshape(-1)
        adv_flat = adv.reshape(-1)
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        clip_frac = []
        for _ in range(args.epochs):
            order = rng.permutation(len(obs_flat))
            for s in range(0, len(order), args.minibatch):
                idx = order[s : s + args.minibatch]
                a, a_old, advantage, expert = act_flat[idx], logp_old[idx], adv_flat[idx], exp_flat[idx]

                def policy_grad(mean):
                    ratio = np.exp(gaussian_logp(a, mean, log_std) - a_old)
                    unclipped = ratio * advantage
                    clipped = np.clip(ratio, 1 - args.clip, 1 + args.clip) * advantage
                    active = unclipped <= clipped
                    clip_frac.append(1.0 - active.mean())
                    b = len(mean)
                    dlogp = np.where(active, -advantage * ratio, 0.0) / b
                    grad = dlogp[:, None] * (a - mean) / np.exp(2 * log_std)
                    grad += bc_coef * 2.0 * (mean - expert) / mean.size
                    loss = -np.minimum(unclipped, clipped).mean() + bc_coef * np.mean((mean - expert) ** 2)
                    return loss, grad

                def value_grad(out):
                    err = out[:, 0] - returns[idx] / args.value_scale
                    return float(np.mean(err * err)), (2.0 * err / len(err))[:, None]

                policy.step(obs_flat[idx], policy_grad, args.lr, max_grad_norm=0.5)
                value.step(obs_flat[idx], value_grad, args.value_lr, max_grad_norm=1.0)

        counts = {k: outcomes.count(k) for k in ("success", "collision", "timeout")}
        entry = {
            "iteration": it,
            "log_std": log_std,
            "rollout": counts,
            "clip_fraction": float(np.mean(clip_frac)),
            "elapsed_s": round(time.time() - started, 1),
        }
        if it % args.checkpoint_every == 0 or it == args.iterations:
            version = base_version + it // args.checkpoint_every + (it % args.checkpoint_every > 0)
            model = policy.export("driving_school_pilot", version)
            entry["version"] = version
            entry["eval"] = eval_model(model)
            path = args.out / f"pilot_v{version}.json"
            path.write_text(json.dumps(model, allow_nan=False))
            entry["checkpoint"] = path.name
            if score(entry["eval"]) > best[0]:
                best = (score(entry["eval"]), version)
                (args.out / "pilot_best.json").write_text(path.read_text())
            print(format_row(f"v{version}", entry["eval"]), f"it={it} rollout={counts}", flush=True)
        history.append(entry)
        (args.out / "progress.json").write_text(json.dumps({
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "stages": [STAGE_NAMES[s] for s in args.stages],
            "best_version": best[1],
            "history": history,
        }, indent=2))


if __name__ == "__main__":
    main()
