"""Check the JAX forward pass against the original Flax modules of the reference repo.

The module definitions below are copied from
https://github.com/stestoKTH/switching-successor-measures (utils/networks.py) so
that the loaded checkpoints are known to be applied exactly as they were trained.
"""

import sys
from pathlib import Path
from typing import Any, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fbplan import modules  # noqa: E402

CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints/fb-test/medium"


def default_init(scale=1.0):
    return nn.initializers.variance_scaling(scale, "fan_avg", "uniform")


def ensemblize(cls, num_qs, out_axes=0, **kwargs):
    return nn.vmap(
        cls,
        variable_axes={"params": 0},
        split_rngs={"params": True},
        in_axes=None,
        out_axes=out_axes,
        axis_size=num_qs,
        **kwargs,
    )


class MLP(nn.Module):
    hidden_dims: Sequence[int]
    activations: Any = nn.gelu
    initial_activation: Any = nn.tanh
    activate_final: bool = False
    kernel_init: Any = default_init()
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=self.kernel_init)(x)
            if i == 0:
                if self.layer_norm:
                    x = nn.LayerNorm()(x)
                x = self.initial_activation(x)
            elif i + 1 < len(self.hidden_dims) or self.activate_final:
                x = self.activations(x)
        return x


class GCValue(nn.Module):
    hidden_dims: Sequence[int]
    value_dim: int = 1
    activations: Any = nn.gelu
    layer_norm: bool = True
    num_ensembles: int = 1

    def setup(self):
        mlp_class = MLP if self.num_ensembles == 1 else ensemblize(MLP, self.num_ensembles)
        self.value_net = mlp_class(
            (*self.hidden_dims, self.value_dim),
            activations=self.activations,
            activate_final=False,
            layer_norm=self.layer_norm,
        )

    def __call__(self, observations, goals=None):
        inputs = [observations] if goals is None else [observations, goals]
        return self.value_net(jnp.concatenate(inputs, axis=-1))


class GCActor(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int
    activations: Any = nn.gelu
    layer_norm: bool = False

    def setup(self):
        self.actor_net = MLP(
            self.hidden_dims,
            activations=self.activations,
            activate_final=True,
            layer_norm=self.layer_norm,
        )
        self.mean_net = nn.Dense(self.action_dim, kernel_init=default_init(1e-2))

    def __call__(self, observations, goals):
        return self.mean_net(self.actor_net(jnp.concatenate([observations, goals], axis=-1)))


def main():
    params = modules.load_params(str(CHECKPOINT / "params.pkl"))
    rng = np.random.default_rng(0)
    obs = jnp.asarray(rng.normal(size=(7, 29)).astype(np.float32))
    z = jnp.asarray(rng.normal(size=(7, 128)).astype(np.float32))

    f_ref = GCValue((512, 512, 512), value_dim=128, layer_norm=True, num_ensembles=2).apply(
        {"params": params["modules_forward_repr"]}, obs, z
    )
    b_ref = GCValue((512, 512, 512), value_dim=128, layer_norm=True, num_ensembles=1).apply(
        {"params": params["modules_backward_repr"]}, obs
    )
    a_ref = GCActor((512, 512, 512), action_dim=8).apply({"params": params["modules_actor"]}, obs, z)
    h_ref = GCActor((512, 512, 512), action_dim=128).apply(
        {"params": params["modules_high_actor"]}, obs, z
    )

    checks = {
        "forward_repr": (modules.forward_repr(params, obs, z), f_ref),
        "backward_repr": (modules.backward_repr(params, obs), b_ref),
        "actor": (modules.actor_mean(params, obs, z, "modules_actor"), a_ref),
        "high_actor": (modules.actor_mean(params, obs, z, "modules_high_actor"), h_ref),
    }
    ok = True
    for name, (mine, ref) in checks.items():
        err = float(jnp.max(jnp.abs(mine - ref)))
        scale = float(jnp.max(jnp.abs(ref)))
        print(f"{name:15s} max abs err {err:.3e}  (values up to {scale:.3f})")
        ok &= err < 1e-4
    print("OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
