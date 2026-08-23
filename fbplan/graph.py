"""Intention graph over offline states.

Node i is a state s_i drawn from the offline dataset and carries the intention
z_i = B(s_i): the latent whose low-level policy heads for s_i. Edge i -> j is
kept when the FB measure says s_j is reliably reachable from s_i, and weighted by
the calibrated number of steps. A shortest path is then a sequence of intentions,
each of which pi_l is actually able to execute.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from fbplan.distance import UNREACHABLE, MeasureDistance


@dataclass
class IntentionGraph:
    states: np.ndarray  # (N, obs_dim)
    intentions: np.ndarray  # (N, latent_dim)
    normalisers: np.ndarray  # (N,) measure normaliser per node
    edge_weights: np.ndarray  # (N, N) in steps, UNREACHABLE where there is no edge

    @property
    def num_nodes(self) -> int:
        return len(self.states)

    @property
    def mean_degree(self) -> float:
        return float((self.edge_weights < UNREACHABLE).sum(axis=1).mean() - 1.0)


def select_nodes(fb, dataset, num_nodes: int, candidate_pool: int, seed: int,
                 intention: str = "centroid"):
    """k-means over B(s): nodes spread over behaviour space, robust to outliers.

    `intention="centroid"` uses the cluster mean of B as the node's intention, which
    averages out the pose- and velocity-specific part of a single state's backward
    representation; `intention="state"` uses B of the representative state itself.
    """
    rng = np.random.default_rng(seed)
    pool = dataset["observations"][rng.choice(len(dataset["observations"]), candidate_pool,
                                              replace=False)]
    pool_b = np.asarray(fb.backward(jnp.asarray(pool)))
    centroids, labels = kmeans2(pool_b, num_nodes, minit="++", seed=seed, iter=25)

    picked, intentions = [], []
    for k in range(num_nodes):
        members = np.flatnonzero(labels == k)
        if len(members) == 0:
            continue
        closest = members[int(np.argmin(np.linalg.norm(pool_b[members] - centroids[k], axis=1)))]
        picked.append(closest)
        intentions.append(centroids[k] if intention == "centroid" else pool_b[closest])
    return pool[np.asarray(picked)], np.stack(intentions)


def build_graph(fb, distance: MeasureDistance, dataset, num_nodes: int = 300,
                candidate_pool: int = 20_000, min_ratio: float = 0.5,
                hop_penalty: float = 0.0, max_edge_steps: float = np.inf,
                seed: int = 0, intention: str = "centroid") -> IntentionGraph:
    states, intentions = select_nodes(fb, dataset, num_nodes, candidate_pool, seed, intention)
    normalisers = distance.normalisers(intentions)
    ratios = distance.ratios(states, intentions, normalisers)

    # An edge survives only if it is reachable in both directions: one-way "shortcuts"
    # are where the measure hallucinates paths through walls.
    symmetric = np.minimum(ratios, ratios.T)
    weights = distance.calibration.steps(ratios) + hop_penalty
    # Long edges are both the least trustworthy and the hardest for pi_l to execute
    # in one go, so they are dropped outright.
    keep = (symmetric >= min_ratio) & (weights <= max_edge_steps + hop_penalty)
    np.fill_diagonal(keep, False)
    edge_weights = np.where(keep, weights, UNREACHABLE)
    np.fill_diagonal(edge_weights, 0.0)
    return IntentionGraph(states, intentions, normalisers, edge_weights)


def cost_to_goal(graph: IntentionGraph, terminal_steps: np.ndarray,
                 terminal_valid: np.ndarray, hop_penalty: float = 0.0):
    """Shortest-path cost from every node to the task goal, and the next hop.

    The goal is one extra node whose incoming edges are `terminal_steps`, kept only
    where `terminal_valid`. That mask matters: without it every node has a direct
    edge to the goal, the shortest path is always that edge, and planning collapses
    back to the flat distance estimate the graph is meant to repair.
    """
    n = graph.num_nodes
    full = np.full((n + 1, n + 1), UNREACHABLE)
    full[:n, :n] = graph.edge_weights
    full[:n, n] = np.where(terminal_valid, np.minimum(terminal_steps + hop_penalty, UNREACHABLE),
                           UNREACHABLE)

    rows, cols = np.nonzero(full < UNREACHABLE)
    data = np.maximum(full[rows, cols], 1e-6)  # csr reads explicit zeros as "no edge"
    sparse = csr_matrix((data, (rows, cols)), shape=(n + 1, n + 1))
    costs, predecessors = dijkstra(sparse.T.tocsr(), directed=True, indices=n,
                                   return_predecessors=True)
    # On the reversed graph, the predecessor of j is the node that follows j on the
    # way to the goal: exactly the next intention of the plan. -9999 means no path,
    # n means "the goal itself is next".
    return costs[:n], predecessors[:n]
