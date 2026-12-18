import argparse
import json
from pathlib import Path
import time

import numpy as np

from mlp import Mlp, cosine_lr
from ovo_env import evaluate, ovo
from train_pilot import STAGE_NAMES, format_row, policy_mask, summarize

LOG_2PI = np.log(2 * np.pi)


def gaussian_logp(actions, mean, log_std):
    z = (actions - mean) / np.exp(log_std)
    return np.sum(-0.5 * z * z - log_std - 0.5 * LOG_2PI, axis=1)


class Rollouts:
    def __init__(self, stages, envs, seed, widths, shield=False):
        widths = list(widths) if isinstance(widths, (list, tuple)) else [float(widths)]
        combos = [(stage, w) for stage in stages for w in widths]
        per = max(1, envs // len(combos))
        self.stages = [stage for stage, _ in combos]
        self.envs = [
            ovo.PyVecMicroEnv(
                per,
                seed=seed + 1009 * wi + 31 * stage,
                stage=stage,
                aisle_width_m=w,
                shield=shield,
            )
            for wi, (stage, w) in enumerate(combos)
        ]
        self.n = per * len(combos)
        dim = self.envs[0].obs_dim
        self.obs = np.empty((self.n, dim), dtype=np.float32)
        self.expert = np.empty((self.n, 2), dtype=np.float32)
        self.rewards = np.empty(self.n, dtype=np.float32)
        self.terminated = np.empty(self.n, dtype=np.uint8)
        self.truncated = np.empty(self.n, dtype=np.uint8)
        self.bounds = [(i * per, (i + 1) * per) for i in range(len(combos))]
        for env, (a, b) in zip(self.envs, self.bounds):
            env.reset_into(self.obs[a:b])

    def expert_labels(self):
        for env, (a, b) in zip(self.envs, self.bounds):
            env.expert_into(self.expert[a:b])
        return self.expert

    def step(self, actions):
        actions = np.ascontiguousarray(actions, dtype=np.float32)
        finals = {}
        outcomes = []
        for env, (a, b) in zip(self.envs, self.bounds):
            env.step_into(
                actions[a:b],
                self.obs[a:b],
                self.rewards[a:b],
                self.terminated[a:b],
                self.truncated[a:b],
            )
            for i, success, final in env.episode_ends():
                finals[a + i] = np.asarray(final, dtype=np.float32)
                outcomes.append("success" if success else "timeout" if self.truncated[a + i] else "collision")
        return finals, outcomes


def score(summary):
    return float(np.mean([
        s["success_rate"] - s["collision_rate"] + 0.02 * (s["mean_reward"] / 25.0)
        for s in summary.values()
    ]))


def main():
    parser = argparse.ArgumentParser(description="Fine-tune or train a residual pilot with PPO.")
    parser.add_argument("--init", type=Path, help="cloned checkpoint from train_pilot.py")
    parser.add_argument("--out", type=Path, default=Path("training/runs/pilot_ppo"))
    parser.add_argument("--name", default="driving_school_pilot")
    parser.add_argument("--stages", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--eval-stages", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    parser.add_argument("--activation", choices=("tanh", "silu", "relu"), default="silu")
    parser.add_argument("--layer-norm", action="store_true")
    parser.add_argument("--residual-scale", type=float, default=None)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--value-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--value-clip", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--log-std", type=float, nargs=2, default=[-1.6, -2.6],
                        help="exploration log std at the first and last iteration")
    parser.add_argument("--bc-coef", type=float, default=0.05,
                        help="initial weight of the expert-imitation or residual-anchor term")
    parser.add_argument("--value-scale", type=float, default=10.0)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--eval-seed", type=int, default=1_000_003)
    parser.add_argument("--aisle-width", type=float, default=4.2)
    parser.add_argument("--widths", type=float, nargs="+", default=None)
    parser.add_argument("--shield", action="store_true")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if any(s not in (0, 1, 4, 5, 6, 7, 8, 9) for s in args.stages):
        parser.error("PPO requires full-policy stages 0, 1 or 4–9")
    if args.iterations < 1 or args.checkpoint_every < 1:
        parser.error("iterations and checkpoint interval must be positive")
    if args.init is None and args.residual_scale is None:
        parser.error("provide either --init or --residual-scale")

    widths = args.widths if args.widths else [args.aisle_width]
    rng = np.random.default_rng(args.seed)
    roll = Rollouts(args.stages, args.envs, args.seed * 1000, widths, shield=args.shield)
    n, t_max, dim = roll.n, args.horizon, roll.obs.shape[1]

    if args.init is not None:
        init = json.loads(args.init.read_text())
        policy = Mlp.from_export(init)
        if args.residual_scale is not None:
            if policy.residual_scale is None:
                parser.error("--residual-scale cannot convert a non-residual --init checkpoint")
            policy.residual_scale = args.residual_scale
            init = policy.export(init.get("name", args.name), int(init["version"]))
            if "pilot_stages" in init or "pilot_stages" in json.loads(args.init.read_text()):
                init["pilot_stages"] = json.loads(args.init.read_text()).get("pilot_stages", sorted(set(args.stages)))
        base_version = int(init["version"])
        base_stages = set(init.get("pilot_stages", [0, 1, 2, 3]))
    else:
        policy = Mlp(
            [dim, *args.hidden, 2],
            seed=args.seed,
            activation=args.activation,
            layer_norm=args.layer_norm,
            residual_scale=args.residual_scale,
            orthogonal=True,
        )
        base_version = 0
        base_stages = set(args.stages)

    residual_scale = policy.residual_scale
    value = Mlp(
        [dim, 64, 64, 1],
        seed=args.seed + 17,
        linear_output=True,
        activation="silu" if args.layer_norm else "tanh",
        layer_norm=args.layer_norm,
        orthogonal=args.layer_norm,
    )
    warmup = []
    for _ in range(t_max):
        obs_w = roll.obs.astype(np.float64)
        warmup.append(obs_w)
        if residual_scale is not None:
            exp_w = roll.expert_labels().astype(np.float64)
            act_w = exp_w if args.init is None else np.clip(exp_w + residual_scale * policy.predict(obs_w), -1.0, 1.0)
        else:
            act_w = policy.predict(obs_w)
        roll.step(act_w)
    warm_arr = np.concatenate(warmup)
    value.fit_normalizer(warm_arr)
    value.zero_output()
    if args.init is None:
        policy.fit_normalizer(warm_arr)
        policy.zero_output()
        init = policy.export(args.name, base_version)
        init["pilot_stages"] = sorted(base_stages | set(args.stages))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pilot_best.json").write_text(json.dumps(init, allow_nan=False))

    def eval_model(model):
        return summarize(evaluate(model, args.eval_stages, args.eval_episodes, args.eval_seed, args.aisle_width, args.shield))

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
        for stage, env in zip(roll.stages, roll.envs):
            if stage == 9:
                env.set_partner(json.dumps(policy.export("partner", it)))
        frac = (it - 1) / max(1, args.iterations - 1)
        log_std = args.log_std[0] + frac * (args.log_std[1] - args.log_std[0])
        bc_coef = args.bc_coef * (1.0 - frac)
        cur_lr = cosine_lr(args.lr, it - 1, args.iterations, min_ratio=0.1)
        cur_vlr = cosine_lr(args.value_lr, it - 1, args.iterations, min_ratio=0.1)
        outcomes = []
        partner_obs = []
        for t in range(t_max):
            for stage, env in zip(roll.stages, roll.envs):
                if stage == 9 and (t % 4 == 0):
                    for p_obs, _ in env.partner_labels():
                        partner_obs.append(p_obs)
            obs = roll.obs.astype(np.float64)
            if not policy_mask(roll.obs).all():
                raise RuntimeError("PPO cannot train on expert-controlled alignment steps")
            expert = roll.expert_labels().astype(np.float64)
            mean = policy.predict(obs)
            actions = mean + np.exp(log_std) * rng.standard_normal(mean.shape)
            obs_buf[t], act_buf[t], exp_buf[t] = obs, actions, expert
            logp_buf[t] = gaussian_logp(actions, mean, log_std)
            val_buf[t] = value.predict(obs)[:, 0] * args.value_scale
            if residual_scale is not None:
                exec_actions = np.clip(expert + residual_scale * np.clip(actions, -1.0, 1.0), -1.0, 1.0)
                stopped = (np.abs(expert[:, 0]) < 1e-4) & (np.abs(expert[:, 1]) < 1e-4)
                exec_actions[stopped] = 0.0
                zero_v = np.abs(expert[:, 0]) < 1e-4
                exec_actions[zero_v, 0] = 0.0
                stalled = (np.abs(expert[:, 0]) > 0.03) & (
                    exec_actions[:, 0] * expert[:, 0] < 0.35 * expert[:, 0] * expert[:, 0]
                )
                exec_actions[stalled, 0] = 0.35 * expert[stalled, 0]
            else:
                exec_actions = actions
            finals, ended = roll.step(exec_actions)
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
        val_old_flat = (val_buf / args.value_scale).reshape(-1)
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
                ret_target = returns[idx] / args.value_scale
                v_old = val_old_flat[idx]

                def policy_grad(mean):
                    ratio = np.exp(gaussian_logp(a, mean, log_std) - a_old)
                    unclipped = ratio * advantage
                    clipped = np.clip(ratio, 1 - args.clip, 1 + args.clip) * advantage
                    active = unclipped <= clipped
                    clip_frac.append(float(np.mean(np.abs(ratio - 1.0) > args.clip)))
                    b = len(mean)
                    dlogp = np.where(active, -advantage * ratio, 0.0) / b
                    grad = dlogp[:, None] * (a - mean) / np.exp(2 * log_std)
                    anchor = 0.0 if residual_scale is not None else expert
                    grad += bc_coef * 2.0 * (mean - anchor) / mean.size
                    loss = -np.minimum(unclipped, clipped).mean() + bc_coef * np.mean((mean - anchor) ** 2)
                    return loss, grad

                def value_grad(out):
                    v = out[:, 0]
                    v_clip = v_old + np.clip(v - v_old, -args.value_clip, args.value_clip)
                    err_u = v - ret_target
                    err_c = v_clip - ret_target
                    use_c = (err_c * err_c) > (err_u * err_u)
                    loss = float(np.mean(np.maximum(err_u * err_u, err_c * err_c)))
                    in_bounds = np.abs(v - v_old) <= args.value_clip
                    grad_v = np.where(use_c, np.where(in_bounds, 2.0 * err_c, 0.0), 2.0 * err_u)
                    return loss, (grad_v / len(v))[:, None]

                policy.step(obs_flat[idx], policy_grad, cur_lr, max_grad_norm=0.5, weight_decay=args.weight_decay)
                value.step(obs_flat[idx], value_grad, cur_vlr, max_grad_norm=1.0, weight_decay=args.weight_decay)

        if residual_scale is not None and partner_obs:
            p_arr = np.asarray(partner_obs, dtype=np.float64)
            p_order = rng.permutation(len(p_arr))
            for s in range(0, min(len(p_order), args.minibatch * 2), args.minibatch):
                p_idx = p_order[s : s + args.minibatch]
                policy.step(
                    p_arr[p_idx],
                    lambda out: (0.15 * float(np.mean(out * out)), 0.30 * out / out.size),
                    cur_lr,
                    max_grad_norm=0.5,
                    weight_decay=args.weight_decay,
                )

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
            model = policy.export(args.name, version)
            model["pilot_stages"] = sorted(base_stages | set(args.stages))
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
