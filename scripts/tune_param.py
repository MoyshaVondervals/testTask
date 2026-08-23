"""Sweep one planner flag on the tuning seeds."""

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
    p.add_argument("--param", required=True, help="evaluate.py flag name, without --")
    p.add_argument("--values", required=True, help="comma-separated values")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--env", default="antmaze-medium-navigate-v0")
    p.add_argument("--checkpoint", default="checkpoints/fb-test/medium")
    p.add_argument("--extra", default="", help="extra flags passed through, space separated")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    out_path = args.out or f"results/tune_{args.param}.json"
    rows = []
    for value in args.values.split(","):
        run_out = f"results/sweep/tune_{args.param}_{value}_s{args.seeds}.json"
        cmd = ([sys.executable, "scripts/evaluate.py", "--env", args.env,
                "--checkpoint", args.checkpoint, "--policies", "plan", "--executor", "high",
                "--episodes", str(args.episodes), "--seeds", args.seeds,
                f"--{args.param}", value, "--out", run_out]
               + (args.extra.split() if args.extra else []))
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        with open(ROOT / run_out) as f:
            summary = list(json.load(f)["summary"].values())[0]
        rows.append(dict(value=value, success=summary["success_mean"],
                         std=summary["success_std"], per_task=summary["per_task"]))
        print(f"  {args.param}={value}: {summary['success_mean']:.3f}", flush=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(ROOT / out_path, "w") as f:
        json.dump(rows, f, indent=2)
    for r in rows:
        print(f"{args.param}={r['value']:>6s} -> {r['success']:.3f} +- {r['std']:.3f}  "
              f"{ {k: round(v, 2) for k, v in r['per_task'].items()} }")


if __name__ == "__main__":
    main()
