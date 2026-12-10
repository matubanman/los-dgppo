"""Orthogonal-initialized MLP building blocks."""

from typing import Sequence
import flax.linen as nn
import jax.numpy as jnp


def ortho_init(scale: float = jnp.sqrt(2.0)):
    return nn.initializers.orthogonal(scale)


class MLP(nn.Module):
    sizes: Sequence[int]
    act_final: bool = False
    final_scale: float = 1.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        for idx, dim in enumerate(self.sizes):
            is_last = idx == len(self.sizes) - 1
            scale = jnp.sqrt(2.0) if (not is_last or self.act_final) else self.final_scale
            x = nn.Dense(dim, kernel_init=ortho_init(scale))(x)
            if not is_last or self.act_final:
                x = nn.silu(x)
        return x
