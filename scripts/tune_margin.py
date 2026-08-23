"""Tune when to plan at all: the margin by which a route must beat going direct."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--margins", default="0,25,50")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--executor", default="high")
    p.add_argument("--out", default="results/tune_margin.json")
    args = p.parse_args()

    rows = []
    for margin in [float(x) for x in args.margins.split(",")]:
        out = f"results/sweep/margin{margin}_x{args.executor}_s{args.seeds}.json"
        cmd = [sys.executable, "scripts/evaluate.py", "--policies", "plan",
               "--executor", args.executor, "--episodes", str(args.episodes),
               "--seeds", args.seeds, "--direct_margin", str(margin),
               "--num_nodes", "300", "--min_ratio", "0.5", "--hold_steps", "60",
               "--out", out]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        with open(ROOT / out) as f:
            blob = json.load(f)
        name = "plan" if args.executor == "low" else "plan-high"
        summary = blob["summary"][name]
        rows.append(dict(margin=margin, success=summary["success_mean"],
                         std=summary["success_std"], per_task=summary["per_task"]))
        print(f"  margin {margin}: {summary['success_mean']:.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(ROOT / args.out, "w") as f:
        json.dump(rows, f, indent=2)
    for r in rows:
        print(f"margin {r['margin']:5.0f} -> {r['success']:.3f} +- {r['std']:.3f} "
              f"{ {k: round(v, 2) for k, v in r['per_task'].items()} }")


if __name__ == "__main__":
    main()
