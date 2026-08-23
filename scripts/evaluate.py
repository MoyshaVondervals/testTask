"""Evaluate high-level controllers on top of a frozen FB checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fbplan import data, graph as graph_mod  # noqa: E402
from fbplan.distance import (  # noqa: E402
    MeasureDistance,
    analytic_calibration,
    fit_calibration,
)
from fbplan.evaluation import aggregate, run_episodes  # noqa: E402
from fbplan.fb import FrozenFB  # noqa: E402
from fbplan.policies import (  # noqa: E402
    DirectLatentPolicy,
    PlannerConfig,
    PlanningPolicy,
    SingleIntentionPolicy,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="antmaze-medium-navigate-v0")
    p.add_argument("--checkpoint", default="checkpoints/fb-test/medium")
    p.add_argument("--policies", default="single,plan")
    p.add_argument("--tasks", default="1,2,3,4,5")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--out", default=None)
    p.add_argument("--cache_dir", default="results/cache")

    p.add_argument("--num_nodes", type=int, default=300)
    p.add_argument("--candidate_pool", type=int, default=20_000)
    p.add_argument("--num_reference", type=int, default=3_000)
    p.add_argument("--calibration", default="fitted", choices=["fitted", "analytic"])
    p.add_argument("--calib_max_offset", type=int, default=600,
                   help="longest temporal gap used to fit the measure -> steps curve")
    p.add_argument("--min_ratio", type=float, default=0.5)
    p.add_argument("--intention", default="centroid", choices=["centroid", "state"])
    p.add_argument("--hop_penalty", type=float, default=0.0)
    p.add_argument("--max_edge_steps", type=float, default=float("inf"))
    p.add_argument("--hold_steps", type=int, default=60)
    p.add_argument("--commit_steps", type=float, default=60.0)
    p.add_argument("--reached_steps", type=float, default=20.0)
    p.add_argument("--direct_margin", type=float, default=0.0)
    p.add_argument("--plan_below_ratio", type=float, default=0.0,
                   help="force routing through subgoals when the goal measure is this low")
    p.add_argument("--executor", default="low", choices=["low", "high"])
    p.add_argument("--no_graph", action="store_true",
                   help="ablation: subgoals scored directly, no composition")
    return p.parse_args()


def load_or_build(cache_path, build_fn):
    if cache_path is not None and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    obj = build_fn()
    if cache_path is not None:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(obj, f)
    return obj


def main():
    args = parse_args()
    fb = FrozenFB(args.checkpoint)
    env, _, val_dataset = data.make_env_and_datasets(args.env)
    tasks = [int(t) for t in args.tasks.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    policies = args.policies.split(",")
    needs_graph = "plan" in policies

    tag = Path(args.checkpoint).name
    records = []
    for seed in seeds:
        distance = graph = None
        if needs_graph:
            t0 = time.time()
            if args.calibration == "analytic":
                calibration = analytic_calibration(fb.discount)
            else:
                calibration = load_or_build(
                    f"{args.cache_dir}/calib_{tag}_s{seed}_o{args.calib_max_offset}"
                    f"_r{args.num_reference}.pkl",
                    lambda: fit_calibration(fb, val_dataset, num_reference=args.num_reference,
                                            max_offset=args.calib_max_offset, seed=seed),
                )
            rng = np.random.default_rng(seed + 1234)
            reference = val_dataset["observations"][
                rng.choice(len(val_dataset["observations"]), args.num_reference, replace=False)
            ]
            distance = MeasureDistance(fb, reference, calibration)
            graph = load_or_build(
                f"{args.cache_dir}/graph_{tag}_s{seed}_n{args.num_nodes}"
                f"_r{args.min_ratio}_h{args.hop_penalty}_e{args.max_edge_steps}"
                f"_{args.intention}_{args.calibration}.pkl",
                lambda: graph_mod.build_graph(
                    fb, distance, val_dataset, num_nodes=args.num_nodes,
                    candidate_pool=args.candidate_pool, min_ratio=args.min_ratio,
                    hop_penalty=args.hop_penalty, max_edge_steps=args.max_edge_steps,
                    seed=seed, intention=args.intention),
            )
            print(f"[seed {seed}] graph {graph.num_nodes} nodes, "
                  f"{graph.mean_degree:.1f} edges/node, "
                  f"calibration {calibration.steps_grid[-1]:.0f}..{calibration.max_steps:.0f} steps "
                  f"({time.time() - t0:.0f}s)", flush=True)

        for task_id in tasks:
            z_task, _, _ = data.task_latent(fb, env, val_dataset, task_id)
            for name in policies:
                if name == "single":
                    policy = SingleIntentionPolicy(fb, z_task)
                elif name == "direct":
                    policy = DirectLatentPolicy(fb, z_task)
                elif name == "plan":
                    policy = PlanningPolicy(
                        fb, distance, graph, z_task,
                        PlannerConfig(hold_steps=args.hold_steps,
                                      commit_steps=args.commit_steps,
                                      reached_steps=args.reached_steps,
                                      min_ratio=args.min_ratio,
                                      executor=args.executor,
                                      use_graph=not args.no_graph,
                                      direct_margin=args.direct_margin,
                                      plan_below_ratio=args.plan_below_ratio,
                                      hop_penalty=args.hop_penalty),
                    )
                else:
                    raise ValueError(name)

                t0 = time.time()
                result = run_episodes(env, policy, task_id, args.episodes, seed)
                records.append(dict(policy=policy.name, seed=seed, task=task_id, **result))
                extras = (f" switches {result['switches']:.0f}"
                          f" reached {result['subgoal_reached_frac']:.2f}"
                          f" direct {result['direct_frac']:.2f}"
                          if result["switches"] else "")
                print(f"[seed {seed}] task {task_id} {policy.name:16s} "
                      f"success {result['success']:.2f} len {result['length']:.0f}{extras} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    summary = {}
    for name in sorted({r["policy"] for r in records}):
        rows = [r for r in records if r["policy"] == name]
        per_seed = [aggregate([r for r in rows if r["seed"] == s])["success"] for s in seeds]
        summary[name] = dict(
            success_mean=float(np.mean(per_seed)),
            success_std=float(np.std(per_seed)),
            per_seed=per_seed,
            per_task={t: float(np.mean([r["success"] for r in rows if r["task"] == t]))
                      for t in tasks},
        )
        print(f"{name:16s} success {summary[name]['success_mean']:.3f} "
              f"+- {summary[name]['success_std']:.3f}  per-task "
              f"{ {k: round(v, 2) for k, v in summary[name]['per_task'].items()} }")

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(dict(args=vars(args), records=records, summary=summary), f, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
