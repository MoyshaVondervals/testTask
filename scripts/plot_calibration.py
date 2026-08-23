"""Plot the fitted measure -> steps curve against the analytic one."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fbplan import data  # noqa: E402
from fbplan.distance import analytic_calibration, fit_calibration  # noqa: E402
from fbplan.fb import FrozenFB  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="antmaze-medium-navigate-v0")
    p.add_argument("--checkpoint", default="checkpoints/fb-test/medium")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--diagnostics", default="results/distance_diagnostics.json")
    p.add_argument("--out", default="results/figures/calibration.png")
    args = p.parse_args()

    fb = FrozenFB(args.checkpoint)
    _, _, val = data.make_env_and_datasets(args.env)
    fitted = fit_calibration(fb, val, seed=args.seed)
    analytic = analytic_calibration(fb.discount)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.plot(fitted.ratio_grid, fitted.steps_grid, "o-", ms=3, label="fitted on offline pairs")
    ax.plot(analytic.ratio_grid, analytic.steps_grid, "--",
            label=r"analytic $\log(\rho)/\log\gamma$")
    ax.set_xlabel(r"normalised measure $\rho$")
    ax.set_ylabel("steps to target")
    ax.set_ylim(0, max(fitted.max_steps, 300) * 1.05)
    ax.set_xlim(0, 1.2)
    ax.legend(fontsize=8)
    ax.set_title("measure -> steps", fontsize=10)

    ax = axes[1]
    if os.path.exists(args.diagnostics):
        with open(args.diagnostics) as f:
            report = json.load(f)
        table = report["steps_by_true_cell_distance"]
        keys = sorted(int(k) for k in table)
        for name, label in [("calibrated", "direct FB estimate"),
                            ("planned", "through the graph"),
                            ("analytic", "analytic estimate")]:
            ax.plot(keys, [table[str(k)][name] for k in keys], "o-", ms=4, label=label)
        ax.set_xlabel("true maze distance (cells)")
        ax.set_ylabel("estimated steps (median)")
        ax.legend(fontsize=8)
        ax.set_title("does the estimate keep growing with distance?", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
