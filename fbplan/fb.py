"""Frozen FB agent: successor measures, low-level policy, single-intention controller."""

from __future__ import annotations

import functools
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from fbplan import modules


class FrozenFB:
    """Read-only interface to a trained FB checkpoint.

    Nothing here is trained. The checkpoint supplies
      F(s, z)  -- forward representation (ensemble of 2),
      B(s)     -- backward representation,
      pi_l     -- low-level policy over intentions,
      pi_h     -- single-intention high-level controller (the baseline).
    """

    def __init__(self, checkpoint_dir: str, ensemble_reduce: str = "min"):
        with open(os.path.join(checkpoint_dir, "flags.json")) as f:
            flags = json.load(f)
        self.env_name = flags["env_name"]
        self.config = flags["agent"]
        self.latent_dim = int(self.config["latent_dim"])
        self.discount = float(self.config["discount"])
        self.params = modules.load_params(os.path.join(checkpoint_dir, "params.pkl"))
        assert ensemble_reduce in ("min", "mean")
        self.ensemble_reduce = ensemble_reduce

    def normalize_z(self, z):
        return modules.normalize_z(z, self.latent_dim)

    @functools.partial(jax.jit, static_argnums=0)
    def backward(self, observations):
        """B(s)."""
        return modules.backward_repr(self.params, observations)

    @functools.partial(jax.jit, static_argnums=0)
    def measure(self, observations, z_policy, z_target):
        """Successor measure <F(s, z_policy), z_target>.

        Broadcasting follows the shapes of `observations` and `z_target`; the
        ensemble is reduced with min (pessimistic) or mean.
        """
        f = modules.forward_repr(self.params, observations, self.normalize_z(z_policy))
        _, z_target = modules.broadcast_leading(f[0], z_target)
        m = jnp.sum(f * z_target, axis=-1)
        return jnp.min(m, axis=0) if self.ensemble_reduce == "min" else jnp.mean(m, axis=0)

    @functools.partial(jax.jit, static_argnums=0)
    def measure_grid(self, states, z_targets):
        """M(s_i, z_j) for every state / target pair. Returns (len(states), len(z_targets))."""
        return jax.vmap(lambda z: self.measure(states, z[None, :], z[None, :]))(z_targets).T

    @functools.partial(jax.jit, static_argnums=0)
    def low_action(self, observation, z):
        """Deterministic low-level action pi_l(s, z)."""
        a = modules.actor_mean(self.params, observation, self.normalize_z(z), "modules_actor")
        return jnp.clip(a, -1.0, 1.0)

    @functools.partial(jax.jit, static_argnums=0)
    def high_intention(self, observation, z_task):
        """Intention chosen by the frozen single-intention controller pi_h(s, z_task)."""
        return modules.actor_mean(
            self.params, observation, self.normalize_z(z_task), "modules_high_actor"
        )

    def infer_task_latent(self, observations, rewards, reward_temperature: float = 0.0):
        """Zero-shot task latent: reward-weighted average of B(s), as in the baseline."""
        b = np.asarray(self.backward(jnp.asarray(observations)))
        weights = jax.nn.softmax(reward_temperature * jnp.asarray(rewards), axis=0)
        z = np.mean(np.asarray(weights * rewards)[:, None] * b, axis=0)
        return np.asarray(self.normalize_z(jnp.asarray(z)))
