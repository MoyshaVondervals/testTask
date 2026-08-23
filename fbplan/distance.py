"""Turning FB successor measures into a distance in environment steps.

M(s, z_g) = <F(s, z_g), B(g)> is a discounted visitation density, not a distance:
its scale depends on the goal g and on how much data lies around it. Two steps fix
that.

1. Normalisation. Divide by a high quantile of M(., z_g) over reference states, so
   that the value at the most-reachable state is ~1 whatever the goal.
2. Calibration. Fit a monotone map from the normalised measure to the number of
   steps, using (s_t, s_{t+dt}) pairs from the offline dataset, where dt is known.
   The analytic log_gamma(ratio) is off by up to 40% (see report), and a
   miscalibrated edge weight breaks the additivity that shortest paths rely on.

Both steps use only the offline data and the frozen FB networks.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

UNREACHABLE = 1e6


@dataclass
class StepCalibration:
    """Monotone ratio -> steps map, stored as an interpolation grid."""

    ratio_grid: np.ndarray  # increasing
    steps_grid: np.ndarray  # non-increasing

    def steps(self, ratio: np.ndarray) -> np.ndarray:
        return np.interp(
            ratio, self.ratio_grid, self.steps_grid,
            left=self.steps_grid[0], right=self.steps_grid[-1],
        )

    @property
    def max_steps(self) -> float:
        return float(self.steps_grid[0])


class MeasureDistance:
    """Distance in steps between states and goal latents, read off FB."""

    def __init__(self, fb, reference_states: np.ndarray, calibration: StepCalibration,
                 percentile: float = 99.5):
        self.fb = fb
        self.reference_states = jnp.asarray(reference_states)
        self.calibration = calibration
        self.percentile = percentile

    def normalisers(self, z_targets: np.ndarray, chunk: int = 32) -> np.ndarray:
        """High quantile of M(., z_g) over reference states, one per target."""
        z = jnp.asarray(z_targets)
        out = np.empty(len(z_targets), dtype=np.float64)
        for start in range(0, len(z_targets), chunk):
            block = np.asarray(self.fb.measure_grid(self.reference_states, z[start:start + chunk]))
            out[start:start + chunk] = np.percentile(block, self.percentile, axis=0)
        return out

    def ratios(self, states: np.ndarray, z_targets: np.ndarray,
               normalisers: np.ndarray, chunk: int = 64) -> np.ndarray:
        """ratio[i, j] = M(s_i, z_j) / normaliser_j."""
        obs = jnp.asarray(states)
        z = jnp.asarray(z_targets)
        blocks = [np.asarray(self.fb.measure_grid(obs, z[start:start + chunk]))
                  for start in range(0, len(z_targets), chunk)]
        return np.concatenate(blocks, axis=1) / np.maximum(normalisers[None, :], 1e-8)

    def steps(self, states, z_targets, normalisers) -> np.ndarray:
        return self.calibration.steps(self.ratios(states, z_targets, normalisers))


def analytic_calibration(discount: float, num_points: int = 200,
                        max_steps: float = 600.0) -> StepCalibration:
    """The textbook mapping log(ratio) / log(gamma), for ablating the fitted one."""
    ratio = np.linspace(1e-3, 1.2, num_points)
    steps = np.minimum(np.log(np.minimum(ratio, 1.0)) / np.log(discount), max_steps)
    return StepCalibration(ratio, np.minimum.accumulate(steps[::-1])[::-1])


def fit_calibration(fb, dataset, num_goals: int = 256, max_offset: int = 600,
                    episode_length: int = 1000, num_reference: int = 3000,
                    num_bins: int = 24, percentile: float = 99.5,
                    seed: int = 0) -> StepCalibration:
    """Fit the ratio -> steps map on offline pairs with known temporal gaps."""
    rng = np.random.default_rng(seed)
    observations = dataset["observations"]
    n = len(observations)

    reference = observations[rng.choice(n, num_reference, replace=False)]
    goal_idxs = rng.integers(0, n, num_goals)
    z_goals = np.asarray(fb.backward(jnp.asarray(observations[goal_idxs])))
    distance = MeasureDistance(fb, reference, StepCalibration(np.array([0.0]), np.array([0.0])),
                               percentile)
    normalisers = distance.normalisers(z_goals)

    ratios, gaps = [], []
    for j, goal_idx in enumerate(goal_idxs):
        episode_start = (goal_idx // episode_length) * episode_length
        offsets = np.unique(
            np.round(np.exp(rng.uniform(0.0, np.log(max_offset), 60))).astype(int)
        )
        sources = goal_idx - offsets
        keep = sources >= episode_start
        if not keep.any():
            continue
        sources, offsets = sources[keep], offsets[keep]
        measure = np.asarray(
            fb.measure(jnp.asarray(observations[sources]),
                       jnp.asarray(z_goals[j])[None, :], jnp.asarray(z_goals[j])[None, :])
        )
        ratios.append(measure / max(normalisers[j], 1e-8))
        gaps.append(offsets.astype(np.float64))

    ratios = np.concatenate(ratios)
    gaps = np.concatenate(gaps)

    edges = np.quantile(ratios, np.linspace(0.0, 1.0, num_bins + 1))
    edges[-1] += 1e-9
    centres, medians = [], []
    for k in range(num_bins):
        mask = (ratios >= edges[k]) & (ratios < edges[k + 1])
        if mask.sum() < 20:
            continue
        centres.append(np.median(ratios[mask]))
        medians.append(np.median(gaps[mask]))
    centres = np.asarray(centres)
    medians = np.asarray(medians)
    # enforce monotonicity: steps must not increase with the measure
    medians = np.minimum.accumulate(medians)
    return StepCalibration(centres, medians)
