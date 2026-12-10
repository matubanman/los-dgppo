"""Decentralized 4-Head Neural LoS-DGCBF Critic and Centralized CTDE Cost Critic (Paper Sec. IV)."""

import flax.linen as nn
import jax.numpy as jnp

from ..graph import LocalObsGraph
from .gnn import RoleGatedLocalGNN
from .mlp import MLP


class BarrierCriticNet(nn.Module):
    """Decentralized M_c-head neural LoS-DGCBF {V_psi^{h^(m)}(o_{i,k})}_{m=1}^{M_c} (Eq. 36, 40).

    Strictly local: never accesses obs.agent_pos or obs.env_state.
    """
    n_cost: int = 4
    embed_dim: int = 64
    n_heads: int = 4
    gnn_layers: int = 2

    @nn.compact
    def __call__(self, obs: LocalObsGraph) -> jnp.ndarray:
        feat = RoleGatedLocalGNN(
            embed_dim=self.embed_dim, n_heads=self.n_heads, n_layers=self.gnn_layers
        )(obs.ego_feat, obs.node_feat, obs.edge_feat, obs.attn_gate)
        out = MLP((64, 64, self.n_cost), act_final=False, final_scale=0.1)(feat)
        return out  # (N, n_cost)


class CentralizedCostCriticNet(nn.Module):
    """Centralized value critic V_phi^l(x_k) for CTDE cooperative stage cost (Eq. 39, Remark 1).

    Translation-invariant and team-size agnostic: encodes each robot locally, performs
    relative-position multi-head attention across the team, and mean-pools over V.
    Discarded at online execution time (Algorithm 1 line 15).
    """
    embed_dim: int = 64
    n_heads: int = 4
    gnn_layers: int = 2

    @nn.compact
    def __call__(self, obs: LocalObsGraph) -> jnp.ndarray:
        per_agent = RoleGatedLocalGNN(
            embed_dim=self.embed_dim, n_heads=self.n_heads, n_layers=self.gnn_layers
        )(obs.ego_feat, obs.node_feat, obs.edge_feat, obs.attn_gate)  # (N, 2*D)
        h = MLP((self.embed_dim,), act_final=True)(per_agent)         # (N, D)

        # Pairwise translation-invariant team coupling (captures corner-relay credit assignment!)
        n = h.shape[0]
        rel = obs.agent_pos[None, :, :] - obs.agent_pos[:, None, :]   # (N, N, 2)
        dist = jnp.linalg.norm(rel + jnp.eye(n)[:, :, None] * 1e-6, axis=-1, keepdims=True)
        pair_emb = MLP((self.embed_dim,), act_final=True)(jnp.concatenate([rel, dist], axis=-1))

        q = nn.Dense(self.embed_dim)(h)                               # (N, D)
        k = nn.Dense(self.embed_dim)(h)[None, :, :] + pair_emb        # (N, N, D)
        v = nn.Dense(self.embed_dim)(h)[None, :, :] + pair_emb        # (N, N, D)
        logits = jnp.sum(q[:, None, :] * k, axis=-1) / jnp.sqrt(float(self.embed_dim))
        attn = nn.softmax(logits, axis=-1)
        coupled = h + jnp.sum(attn[:, :, None] * v, axis=1)           # (N, D)

        team_vec = jnp.concatenate([jnp.mean(coupled, axis=0), jnp.max(coupled, axis=0)], axis=-1)
        val = MLP((64, 64, 1), act_final=False, final_scale=1.0)(team_vec)
        return jnp.squeeze(val, axis=-1)  # scalar ()
