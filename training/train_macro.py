"""Cross-entropy policy search over complete event-driven warehouse shifts."""

import argparse
import json
from pathlib import Path

import numpy as np

from mlp import Mlp
from ovo_env import ovo


def reward(m):
    return (
        m["completed_arrivals"]
        - 0.6 * m["late_orders"]
        - 0.5 * (m["rejected_arrivals"] + m["blocked_arrivals"])
        - m["total_energy_wh"] / 2500
        - m["empty_distance_m"] / 5000
    )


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


def train(out, *, rounds, seed, env, population=16, episodes=4):
    if min(rounds, episodes) < 1 or population < 4:
        raise ValueError("use at least one round and episode and four candidates")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    nets = [initial_network([-0.25, -1, -0.25, 3.5, 2, 0, -0.12]),
            initial_network([-0.6, -1, -0.25, -0.15, 0.1, 0])]
    center = np.concatenate([p.ravel() for p in parameters(nets)])
    sigma = np.full(center.shape, 0.13)
    draws = rng.choice(2**32, size=rounds * episodes + 24, replace=False).tolist()
    validation, test = draws[-24:-16], draws[-16:]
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
    args = parser.parse_args()
    env = ovo.PyVecMacroEnv(args.hours, args.fleet, args.rate,
                            layout_json=args.layout.read_text() if args.layout else None)
    train(args.out, env=env, seed=args.seed, rounds=args.rounds, population=args.population, episodes=args.episodes)
