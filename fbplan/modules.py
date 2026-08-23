"""Forward pass of the frozen FB modules, reimplemented directly in JAX.

The checkpoints are Flax parameter trees produced by
https://github.com/stestoKTH/switching-successor-measures. Only the forward pass
is needed here, so the networks are applied without a Flax dependency;
`tests/test_modules.py` checks the outputs against the original Flax modules.
"""

from __future__ import annotations

import pickle
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np

Params = Dict[str, Any]


def _dense(p: Params, x: jnp.ndarray) -> jnp.ndarray:
    return x @ p["kernel"] + p["bias"]


def _layer_norm(p: Params, x: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + eps) * p["scale"] + p["bias"]


def _mlp(p: Params, x: jnp.ndarray, layer_norm: bool, activate_final: bool) -> jnp.ndarray:
    n_dense = sum(1 for k in p if k.startswith("Dense_"))
    for i in range(n_dense):
        x = _dense(p[f"Dense_{i}"], x)
        if i == 0:
            if layer_norm:
                x = _layer_norm(p["LayerNorm_0"], x)
            x = jnp.tanh(x)
        elif i + 1 < n_dense or activate_final:
            x = jax.nn.gelu(x)
    return x


def broadcast_leading(a: jnp.ndarray, b: jnp.ndarray):
    """Broadcast two arrays over their leading axes, keeping the feature axis."""
    lead = jnp.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    return jnp.broadcast_to(a, lead + a.shape[-1:]), jnp.broadcast_to(b, lead + b.shape[-1:])


def forward_repr(params: Params, observations, latents) -> jnp.ndarray:
    """F(s, z) for the 2-member ensemble. Returns (2, batch, latent_dim)."""
    observations, latents = broadcast_leading(observations, latents)
    x = jnp.concatenate([observations, latents], axis=-1)
    return jax.vmap(_mlp, in_axes=(0, None, None, None))(
        params["modules_forward_repr"]["value_net"], x, True, False
    )


def backward_repr(params: Params, observations) -> jnp.ndarray:
    """B(s). Returns (batch, latent_dim)."""
    return _mlp(params["modules_backward_repr"]["value_net"], observations, True, False)


def actor_mean(params: Params, observations, latents, module: str = "modules_actor") -> jnp.ndarray:
    """Mode of the (Gaussian) actor: low-level action or high-level intention."""
    observations, latents = broadcast_leading(observations, latents)
    x = jnp.concatenate([observations, latents], axis=-1)
    h = _mlp(params[module]["actor_net"], x, False, True)
    return _dense(params[module]["mean_net"], h)


def normalize_z(z: jnp.ndarray, latent_dim: int) -> jnp.ndarray:
    """Latents live on the sphere of radius sqrt(latent_dim), as during training."""
    return z / (jnp.linalg.norm(z, axis=-1, keepdims=True) + 1e-8) * jnp.sqrt(latent_dim)


def load_params(path: str) -> Params:
    with open(path, "rb") as f:
        state = pickle.load(f)
    params = state["agent"]["network"]["params"]
    return jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x), dtype=jnp.float32), params)
