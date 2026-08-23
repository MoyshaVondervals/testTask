"""Hyper-parameter sweep for the planner, run on the tuning seed only."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env", default="antmaze-medium-navigate-v0")
    p.add_argument("--checkpoint", default="checkpoints/fb-test/medium")
    p.add_argument("--out", default="results/sweep_medium.json")
    p.add_argument("--num_nodes", default="300,600")
    p.add_argument("--min_ratio", default="0.5,0.6,0.7")
    p.add_argument("--hop_penalty", default="0.0,15.0")
    p.add_argument("--max_edge_steps", default="inf")
    p.add_argument("--hold_steps", default="60")
    p.add_argument("--executor", default="low", choices=["low", "high"])
    args = p.parse_args()

    grid = list(itertools.product(
        [int(x) for x in args.num_nodes.split(",")],
        [float(x) for x in args.min_ratio.split(",")],
        [float(x) for x in args.hop_penalty.split(",")],
        [float(x) for x in args.max_edge_steps.split(",")],
        [int(x) for x in args.hold_steps.split(",")],
    ))

    rows = []
    for num_nodes, min_ratio, hop_penalty, max_edge_steps, hold_steps in grid:
        out = (f"results/sweep/plan_n{num_nodes}_r{min_ratio}_h{hop_penalty}"
               f"_e{max_edge_steps}_hold{hold_steps}_x{args.executor}_s{args.seed}.json")
        cmd = [
            sys.executable, "scripts/evaluate.py",
            "--env", args.env, "--checkpoint", args.checkpoint,
            "--policies", "plan", "--episodes", str(args.episodes),
            "--seeds", str(args.seed), "--out", out,
            "--num_nodes", str(num_nodes), "--min_ratio", str(min_ratio),
            "--hop_penalty", str(hop_penalty), "--max_edge_steps", str(max_edge_steps),
            "--hold_steps", str(hold_steps), "--executor", args.executor,
        ]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        with open(ROOT / out) as f:
            summaries = json.load(f)["summary"]
        summary = summaries["plan" if args.executor == "low" else "plan-high"]
        rows.append(dict(num_nodes=num_nodes, min_ratio=min_ratio, hop_penalty=hop_penalty,
                         max_edge_steps=max_edge_steps, hold_steps=hold_steps,
                         success=summary["success_mean"], per_task=summary["per_task"]))
        print(f"  -> success {summary['success_mean']:.3f}", flush=True)

    rows.sort(key=lambda r: -r["success"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(ROOT / args.out, "w") as f:
        json.dump(rows, f, indent=2)
    for r in rows:
        print(f"nodes {r['num_nodes']:4d} min_ratio {r['min_ratio']:.2f} "
              f"hop {r['hop_penalty']:5.1f} max_edge {r['max_edge_steps']:6.0f} "
              f"hold {r['hold_steps']:3d} -> {r['success']:.3f}")


if __name__ == "__main__":
    main()
