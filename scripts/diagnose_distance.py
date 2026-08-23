"""How good is the FB distance? Validate it against true maze distances.

The maze layout is used *only* here, as ground truth for the diagnostic; neither
the planner nor the policies ever see it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fbplan import data, graph as graph_mod  # noqa: E402
from fbplan.distance import UNREACHABLE, MeasureDistance, fit_calibration  # noqa: E402
from fbplan.fb import FrozenFB  # noqa: E402


def maze_cell_distances(maze: np.ndarray):
    free = [(i, j) for i in range(maze.shape[0]) for j in range(maze.shape[1]) if maze[i, j] == 0]
    index = {cell: k for k, cell in enumerate(free)}
    dist = np.full((len(free), len(free)), np.inf)
    for source in free:
        seen = {source: 0}
        queue = deque([source])
        while queue:
            cell = queue.popleft()
            for step in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt = (cell[0] + step[0], cell[1] + step[1])
                if maze[nxt] == 0 and nxt not in seen:
                    seen[nxt] = seen[cell] + 1
                    queue.append(nxt)
        for cell, d in seen.items():
            dist[index[source], index[cell]] = d
    return index, dist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="antmaze-medium-navigate-v0")
    p.add_argument("--checkpoint", default="checkpoints/fb-test/medium")
    p.add_argument("--num_nodes", type=int, default=300)
    p.add_argument("--min_ratio", type=float, default=0.5)
    p.add_argument("--hop_penalty", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/distance_diagnostics.json")
    args = p.parse_args()

    fb = FrozenFB(args.checkpoint)
    env, _, val = data.make_env_and_datasets(args.env)
    unwrapped = env.unwrapped
    cell_index, cell_dist = maze_cell_distances(np.asarray(unwrapped.maze_map))

    calibration = fit_calibration(fb, val, seed=args.seed)
    rng = np.random.default_rng(args.seed + 1234)
    reference = val["observations"][rng.choice(len(val["observations"]), 3000, replace=False)]
    distance = MeasureDistance(fb, reference, calibration)
    graph = graph_mod.build_graph(fb, distance, val, num_nodes=args.num_nodes,
                                  min_ratio=args.min_ratio, hop_penalty=args.hop_penalty,
                                  seed=args.seed)

    ratios = distance.ratios(graph.states, graph.intentions, graph.normalisers)
    calibrated = calibration.steps(ratios)
    with np.errstate(divide="ignore", invalid="ignore"):
        analytic = np.where(ratios > 0,
                            np.log(np.minimum(np.maximum(ratios, 1e-9), 1.0)) / np.log(fb.discount),
                            np.inf)

    cells = np.asarray([cell_index[tuple(unwrapped.xy_to_ij(xy))] for xy in graph.states[:, :2]])
    truth = cell_dist[np.ix_(cells, cells)]
    off = ~np.eye(len(cells), dtype=bool)

    rows, cols = np.nonzero((graph.edge_weights < UNREACHABLE) & off)
    sparse = csr_matrix((np.maximum(graph.edge_weights[rows, cols], 1e-6), (rows, cols)),
                        shape=graph.edge_weights.shape)
    planned = dijkstra(sparse, directed=True)

    def rank_corr(estimate):
        mask = off & np.isfinite(estimate) & np.isfinite(truth)
        return float(spearmanr(estimate[mask], truth[mask]).statistic), float(mask.mean())

    edges = (graph.edge_weights < UNREACHABLE) & off
    report = {
        "nodes": int(graph.num_nodes),
        "edges_per_node": float(graph.mean_degree),
        "spearman_analytic": rank_corr(analytic),
        "spearman_calibrated": rank_corr(calibrated),
        "spearman_planned": rank_corr(planned),
        "wall_crossing_edges": float(((truth >= 3) & edges).sum() / max(edges.sum(), 1)),
        "calibration_grid": {
            "ratio": [round(float(x), 4) for x in calibration.ratio_grid],
            "steps": [round(float(x), 1) for x in calibration.steps_grid],
        },
        "steps_by_true_cell_distance": {
            int(k): dict(
                calibrated=float(np.median(calibrated[off & (truth == k)])),
                analytic=float(np.median(analytic[off & (truth == k) & np.isfinite(analytic)])),
                planned=float(np.median(planned[off & (truth == k) & np.isfinite(planned)])),
            )
            for k in range(0, int(np.nanmax(truth[np.isfinite(truth)])) + 1)
            if (off & (truth == k)).sum() > 20
        },
    }

    print(json.dumps(report, indent=2))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
