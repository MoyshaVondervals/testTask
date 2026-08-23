"""Draw the intention graph and rollout trajectories on the maze layout."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fbplan import data, graph as graph_mod  # noqa: E402
from fbplan.distance import UNREACHABLE, MeasureDistance, fit_calibration  # noqa: E402
from fbplan.fb import FrozenFB  # noqa: E402
from fbplan.policies import PlannerConfig, PlanningPolicy, SingleIntentionPolicy  # noqa: E402


def draw_maze(ax, env):
    maze = np.asarray(env.unwrapped.maze_map)
    for i in range(maze.shape[0]):
        for j in range(maze.shape[1]):
            if maze[i, j] == 1:
                xy = env.unwrapped.ij_to_xy((i, j))
                unit = env.unwrapped._maze_unit
                ax.add_patch(plt.Rectangle((xy[0] - unit / 2, xy[1] - unit / 2), unit, unit,
                                           color="0.85", zorder=0))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def rollout(env, policy, task_id, seed):
    observation, _ = env.reset(seed=seed, options=dict(task_id=task_id))
    policy.reset()
    xs, subgoals, done = [observation[:2]], [], False
    while not done:
        action, info = policy.act(observation)
        if info.get("replanned") and info.get("subgoal") is not None:
            subgoals.append(info["subgoal"])
        observation, _, terminated, truncated, info = env.step(np.asarray(action))
        xs.append(observation[:2])
        done = terminated or truncated
    return np.asarray(xs), subgoals, float(info.get("success", 0.0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="antmaze-medium-navigate-v0")
    p.add_argument("--checkpoint", default="checkpoints/fb-test/medium")
    p.add_argument("--tasks", default="1,2,3,4,5")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_nodes", type=int, default=300)
    p.add_argument("--min_ratio", type=float, default=0.5)
    p.add_argument("--commit_steps", type=float, default=60.0)
    p.add_argument("--reached_steps", type=float, default=20.0)
    p.add_argument("--executor", default="high", choices=["low", "high"])
    p.add_argument("--out", default="results/figures")
    args = p.parse_args()

    fb = FrozenFB(args.checkpoint)
    env, _, val = data.make_env_and_datasets(args.env)
    calibration = fit_calibration(fb, val, seed=args.seed)
    rng = np.random.default_rng(args.seed + 1234)
    reference = val["observations"][rng.choice(len(val["observations"]), 3000, replace=False)]
    distance = MeasureDistance(fb, reference, calibration)
    graph = graph_mod.build_graph(fb, distance, val, num_nodes=args.num_nodes,
                                  min_ratio=args.min_ratio, seed=args.seed)

    os.makedirs(args.out, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 5))
    draw_maze(ax, env)
    xy = graph.states[:, :2]
    rows, cols = np.nonzero(graph.edge_weights < UNREACHABLE)
    for i, j in zip(rows, cols):
        if i < j:
            ax.plot(*zip(xy[i], xy[j]), color="tab:blue", lw=0.3, alpha=0.35, zorder=1)
    ax.scatter(xy[:, 0], xy[:, 1], s=6, color="tab:blue", zorder=2)
    ax.set_title(f"intention graph: {graph.num_nodes} nodes, "
                 f"{graph.mean_degree:.0f} edges/node")
    fig.tight_layout()
    fig.savefig(f"{args.out}/graph.png", dpi=160)
    plt.close(fig)

    tasks = [int(t) for t in args.tasks.split(",")]
    fig, axes = plt.subplots(3, len(tasks), figsize=(3.1 * len(tasks), 9.4))
    for col, task_id in enumerate(tasks):
        z_task, _, _ = data.task_latent(fb, env, val, task_id)
        policies = [
            SingleIntentionPolicy(fb, z_task),
            PlanningPolicy(fb, distance, graph, z_task,
                           PlannerConfig(commit_steps=args.commit_steps,
                                         reached_steps=args.reached_steps,
                                         executor=args.executor)),
        ]
        for row, policy in enumerate(policies):
            ax = axes[row, col]
            draw_maze(ax, env)
            path, subgoals, success = rollout(env, policy, task_id, args.seed)
            ax.plot(path[:, 0], path[:, 1], lw=1.2, color="tab:orange", zorder=3)
            ax.scatter(*path[0], marker="o", s=30, color="black", zorder=4)
            goal = env.unwrapped.cur_goal_xy
            ax.scatter(*goal, marker="*", s=110, color="tab:green", zorder=4)
            if subgoals:
                sg = graph.states[np.asarray(subgoals)][:, :2]
                ax.scatter(sg[:, 0], sg[:, 1], marker="x", s=26, color="tab:blue", zorder=4)
            ax.set_title(f"task {task_id} {policy.name}\nsuccess {success:.0f}, "
                         f"{len(path)} steps", fontsize=8)

        ax = axes[2, col]
        draw_maze(ax, env)
        costs = policies[1].node_costs
        finite = np.isfinite(costs)
        ax.scatter(xy[~finite, 0], xy[~finite, 1], s=10, color="0.5", marker="s", zorder=2)
        sc = ax.scatter(xy[finite, 0], xy[finite, 1], c=costs[finite], s=14, cmap="viridis",
                        zorder=3)
        ax.scatter(*env.unwrapped.cur_goal_xy, marker="*", s=110, color="tab:red", zorder=4)
        plt.colorbar(sc, ax=ax, fraction=0.046)
        ax.set_title(f"task {task_id}: planned cost to goal\n"
                     f"{int(finite.sum())}/{len(costs)} nodes connected", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{args.out}/rollouts.png", dpi=160)
    print("wrote", f"{args.out}/graph.png", f"{args.out}/rollouts.png")


if __name__ == "__main__":
    main()
