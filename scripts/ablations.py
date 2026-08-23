"""Ablate the pieces of the planner: composition, calibration, intentions, executor."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VARIANTS = {
    "full": [],
    "executor=low": ["--executor", "low"],
    "no-graph": ["--no_graph"],
    "analytic-calibration": ["--calibration", "analytic"],
    "state-intentions": ["--intention", "state"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="10,11,12")
    p.add_argument("--episodes", type=int, default=25)
    p.add_argument("--out", default="results/ablations_medium.json")
    p.add_argument("--variants", default=",".join(VARIANTS))
    args = p.parse_args()

    base = ["--policies", "plan", "--executor", "high", "--num_nodes", "300",
            "--min_ratio", "0.5", "--hold_steps", "60"]

    rows = []
    for name in args.variants.split(","):
        extra = VARIANTS[name]
        out = f"results/sweep/ablation_{name.replace('=', '_')}.json"
        cmd = ([sys.executable, "scripts/evaluate.py"] + base
               + ["--episodes", str(args.episodes), "--seeds", args.seeds, "--out", out]
               + extra)
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        with open(ROOT / out) as f:
            summary = list(json.load(f)["summary"].values())[0]
        rows.append(dict(variant=name, success=summary["success_mean"],
                         std=summary["success_std"], per_task=summary["per_task"]))
        print(f"  {name}: {summary['success_mean']:.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(ROOT / args.out, "w") as f:
        json.dump(rows, f, indent=2)
    for r in sorted(rows, key=lambda r: -r["success"]):
        print(f"{r['variant']:22s} {r['success']:.3f} +- {r['std']:.3f}  "
              f"{ {k: round(v, 2) for k, v in r['per_task'].items()} }")


if __name__ == "__main__":
    main()
