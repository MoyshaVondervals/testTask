"""Episode rollouts and aggregation."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np


def run_episodes(env, policy, task_id: int, num_episodes: int, seed: int) -> Dict[str, float]:
    successes, lengths, switches, direct_fracs, reached_fracs = [], [], [], [], []
    for episode in range(num_episodes):
        episode_seed = seed * 10_000 + task_id * 100 + episode
        # OGBench perturbs the start position with the *global* numpy RNG and ignores
        # the seed passed to reset(), so it has to be pinned here. With it pinned,
        # every policy sees exactly the same start states: the comparison is paired.
        np.random.seed(episode_seed)
        observation, _ = env.reset(seed=episode_seed,
                                   options=dict(task_id=task_id, render_goal=False))
        policy.reset()
        done, info, steps, num_switches, direct_steps = False, {}, 0, 0, 0
        reached, timed_out = 0, 0
        while not done:
            action, policy_info = policy.act(observation)
            num_switches += int(bool(policy_info.get("replanned")))
            reached += int(bool(policy_info.get("reached")))
            timed_out += int(bool(policy_info.get("timed_out")))
            direct_steps += int("subgoal" in policy_info and policy_info["subgoal"] is None)
            observation, _, terminated, truncated, info = env.step(np.asarray(action))
            steps += 1
            done = terminated or truncated
        successes.append(float(info.get("success", 0.0)))
        lengths.append(steps)
        switches.append(num_switches)
        direct_fracs.append(direct_steps / max(steps, 1))
        reached_fracs.append(reached / max(reached + timed_out, 1))
    return {
        "successes": [float(x) for x in successes],  # per-episode, for paired tests
        "success": float(np.mean(successes)),
        "length": float(np.mean(lengths)),
        "switches": float(np.mean(switches)),
        "direct_frac": float(np.mean(direct_fracs)),
        "subgoal_reached_frac": float(np.mean(reached_fracs)),
    }


def aggregate(per_task: List[Dict[str, float]]) -> Dict[str, float]:
    out = defaultdict(list)
    for row in per_task:
        for k, v in row.items():
            if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
                out[k].append(v)
    return {k: float(np.mean(v)) for k, v in out.items()}
