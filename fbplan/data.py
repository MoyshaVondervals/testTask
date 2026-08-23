"""Environment, offline data, and zero-shot task latents."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import ogbench


def make_env_and_datasets(env_name: str) -> Tuple[object, Dict, Dict]:
    env, train_dataset, val_dataset = ogbench.make_env_and_datasets(
        env_name, compact_dataset=False, add_info=True
    )
    env.unwrapped._add_noise_to_goal = False
    return env, train_dataset, val_dataset


def relabel_rewards(env, dataset: Dict, task_id: int) -> np.ndarray:
    """Sparse task reward on offline states: 1 inside the goal tolerance, else 0.

    Matches `relabel_dataset` of the reference implementation.
    """
    env.reset(options=dict(task_id=task_id))
    goal_xy = np.asarray(env.unwrapped.cur_goal_xy)
    tol = env.unwrapped._goal_tol
    dists = np.linalg.norm(dataset["qpos"][:, :2] - goal_xy, axis=-1)
    return (dists <= tol).astype(np.float32)


def task_latent(fb, env, dataset: Dict, task_id: int, num_samples: int = 100_000):
    """Zero-shot latent z_task and the reward labels used to infer it."""
    rewards = relabel_rewards(env, dataset, task_id)[:num_samples]
    observations = dataset["observations"][:num_samples]
    z_task = fb.infer_task_latent(observations, rewards, fb.config["reward_temperature"])
    return z_task, rewards, observations


def goal_self_measure(fb, observations, rewards, z_task, max_states: int = 512, seed: int = 0):
    """M(g, z_task) averaged over rewarding offline states.

    This is the normaliser that turns the task measure into step units, the same
    role the diagonal M(s_j, z_j) plays for graph edges.
    """
    import jax.numpy as jnp

    idxs = np.flatnonzero(rewards > 0)
    if len(idxs) == 0:
        raise ValueError("no rewarding states in the offline sample; cannot normalise")
    rng = np.random.default_rng(seed)
    if len(idxs) > max_states:
        idxs = rng.choice(idxs, size=max_states, replace=False)
    goal_states = jnp.asarray(observations[idxs])
    z = jnp.repeat(jnp.asarray(z_task)[None, :], len(idxs), axis=0)
    return float(np.mean(np.asarray(fb.measure(goal_states, z, z))))
