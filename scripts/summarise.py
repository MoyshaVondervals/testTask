"""Collect result files into a markdown table."""

from __future__ import annotations

import argparse
import glob
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*", default=["results/*.json"])
    p.add_argument("--paired", action="store_true",
                   help="also report per-task differences against the baseline")
    args = p.parse_args()

    paths = sorted({path for pattern in args.files for path in glob.glob(pattern)})
    rows = []
    for path in paths:
        with open(path) as f:
            blob = json.load(f)
        if "summary" not in blob:
            continue
        for name, summary in blob["summary"].items():
            rows.append((name, summary, blob["args"], path))

    print("| policy | success | per-seed | task1 | task2 | task3 | task4 | task5 | source |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, summary, cfg, path in sorted(rows, key=lambda r: -r[1]["success_mean"]):
        per_task = summary["per_task"]
        cells = " | ".join(f"{per_task[k]:.2f}" for k in sorted(per_task, key=int))
        seeds = ", ".join(f"{v:.2f}" for v in summary["per_seed"])
        print(f"| {name} | **{summary['success_mean']:.3f}** ± {summary['success_std']:.3f} "
              f"| {seeds} | {cells} | `{path.split('/')[-1]}` |")


if __name__ == "__main__":
    main()
