"""Decentralized Graph Transformer Policy with bounded Tanh-Gaussian actions (Paper Sec. IV)."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import jax.random as jr

from ..graph import LocalObsGraph
from .gnn import RoleGatedLocalGNN
from .mlp import MLP, ortho_init

STD_MIN = 0.05
STD_MAX = 0.75


def _atanh_clipped(a: jnp.ndarray) -> jnp.ndarray:
    a_safe = jnp.clip(a, -1.0 + 1e-6, 1.0 - 1e-6)
    return 0.5 * (jnp.log1p(a_safe) - jnp.log1p(-a_safe))


def _tanh_log_det_jacobian(z: jnp.ndarray) -> jnp.ndarray:
    # Numerically stable log(1 - tanh(z)^2) = 2 * (log(2) - z - softplus(-2z))
    return 2.0 * (jnp.log(2.0) - z - jax.nn.softplus(-2.0 * z))


def _normal_log_prob(z: jnp.ndarray, mean: jnp.ndarray, std: jnp.ndarray) -> jnp.ndarray:
    var = std * std
    return -0.5 * (jnp.square(z - mean) / var + 2.0 * jnp.log(std) + jnp.log(2.0 * jnp.pi))


def sample_tanh_gaussian(mean: jnp.ndarray, std: jnp.ndarray,
                         key: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Sample bounded action a = tanh(z) in (-1, 1)^2 and exact log pi(a | o)."""
    eps = jr.normal(key, shape=mean.shape)
    z = mean + std * eps
    action = jnp.tanh(z)
    log_pi = jnp.sum(_normal_log_prob(z, mean, std) - _tanh_log_det_jacobian(z), axis=-1)
    return action, log_pi


def tanh_gaussian_log_prob_and_entropy(mean: jnp.ndarray, std: jnp.ndarray,
                                       action: jnp.ndarray,
                                       key: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate log pi(a | o) and reparameterized Monte-Carlo entropy H(pi(. | o))."""
    z = _atanh_clipped(action)
    log_pi = jnp.sum(_normal_log_prob(z, mean, std) - _tanh_log_det_jacobian(z), axis=-1)

    # Low-variance reparameterized entropy estimate of TanhNormal
    eps = jr.normal(key, shape=mean.shape)
    z_ent = mean + std * eps
    ent = -jnp.sum(_normal_log_prob(z_ent, mean, std) - _tanh_log_det_jacobian(z_ent), axis=-1)
    return log_pi, ent


class ActorNet(nn.Module):
    """Decentralized policy pi_theta(u_{i,k} | o_{i,k}) (Paper Eq. 36 & Algorithm 1 line 15)."""
    action_dim: int = 2
    embed_dim: int = 64
    n_heads: int = 4
    gnn_layers: int = 2

    @nn.compact
    def __call__(self, obs: LocalObsGraph) -> tuple[jnp.ndarray, jnp.ndarray]:
        feat = RoleGatedLocalGNN(
            embed_dim=self.embed_dim, n_heads=self.n_heads, n_layers=self.gnn_layers
        )(obs.ego_feat, obs.node_feat, obs.edge_feat, obs.attn_gate)
        h = MLP((64, 64), act_final=True)(feat)
        mean = nn.Dense(self.action_dim, kernel_init=ortho_init(0.01))(h)
        # Initialize bias at -0.4 -> initial std ~= 0.05 + 0.70 * sigmoid(-0.4) ~= 0.33
        raw_std = nn.Dense(
            self.action_dim,
            kernel_init=ortho_init(0.01),
            bias_init=nn.initializers.constant(-0.4),
        )(h)
        std = STD_MIN + (STD_MAX - STD_MIN) * jax.nn.sigmoid(raw_std)
        return mean, std
