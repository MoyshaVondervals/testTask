"""Paired comparison of two policies over identical start states."""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict

import numpy as np


def load(patterns):
    rows = defaultdict(dict)  # policy -> (seed, task) -> record
    for pattern in patterns:
        for path in glob.glob(pattern):
            with open(path) as f:
                blob = json.load(f)
            for record in blob.get("records", []):
                rows[record["policy"]][(record["seed"], record["task"])] = record
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--baseline", default="single-intention")
    p.add_argument("--policy", required=True)
    args = p.parse_args()

    rows = load(args.files)
    base, ours = rows[args.baseline], rows[args.policy]
    keys = sorted(set(base) & set(ours))
    if not keys:
        raise SystemExit("no overlapping (seed, task) cells")

    diffs = np.array([ours[k]["success"] - base[k]["success"] for k in keys])
    print(f"{args.policy} vs {args.baseline}: {len(keys)} paired (seed, task) cells")
    print(f"  mean success {np.mean([ours[k]['success'] for k in keys]):.3f} "
          f"vs {np.mean([base[k]['success'] for k in keys]):.3f}")
    print(f"  mean difference {diffs.mean():+.3f}  (cells won {int((diffs > 0).sum())}, "
          f"lost {int((diffs < 0).sum())}, tied {int((diffs == 0).sum())})")

    # Episode-level McNemar, when per-episode outcomes are stored.
    if "successes" in ours[keys[0]] and "successes" in base[keys[0]]:
        b_only = n_only = 0
        for k in keys:
            a = np.asarray(base[k]["successes"])
            b = np.asarray(ours[k]["successes"])
            n = min(len(a), len(b))
            b_only += int(((a[:n] > 0) & (b[:n] == 0)).sum())
            n_only += int(((a[:n] == 0) & (b[:n] > 0)).sum())
        total = b_only + n_only
        if total:
            # exact two-sided binomial test against p = 0.5
            from scipy.stats import binomtest
            pvalue = binomtest(n_only, total, 0.5).pvalue
            print(f"  McNemar on episodes: ours-only wins {n_only}, baseline-only wins "
                  f"{b_only}, p = {pvalue:.4f}")

    print("\n  per task:")
    tasks = sorted({k[1] for k in keys})
    for task in tasks:
        cells = [k for k in keys if k[1] == task]
        d = np.mean([ours[k]["success"] - base[k]["success"] for k in cells])
        print(f"    task {task}: {np.mean([ours[k]['success'] for k in cells]):.3f} vs "
              f"{np.mean([base[k]['success'] for k in cells]):.3f}  ({d:+.3f})")


if __name__ == "__main__":
    main()
