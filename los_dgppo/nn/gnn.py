"""Role-Differentiated Multi-Head Graph Transformer on G_{i,k}^{loc} (Paper Sec. IV-B, Eq. 35-36)."""

import flax.linen as nn
import jax
import jax.numpy as jnp

from .mlp import MLP, ortho_init


class RoleGatedTransformerLayer(nn.Module):
    embed_dim: int = 64
    n_heads: int = 4

    @nn.compact
    def __call__(self, tokens: jnp.ndarray, edge_emb: jnp.ndarray, gate: jnp.ndarray) -> jnp.ndarray:
        """Weighted multi-head Graph Transformer attention (Paper Eq. 36).

        tokens:   (M, D)   local node embeddings v_u
        edge_emb: (M, D)   projected 10-D edge features e_{iu}^{aug}
        gate:     (M,)     role-differentiated smooth weights w_{iu} in [0, 1] (gate[0] == 1 for ego)
        Returns updated tokens (M, D).
        """
        assert self.embed_dim % self.n_heads == 0
        head_dim = self.embed_dim // self.n_heads
        m = tokens.shape[0]

        h = nn.LayerNorm()(tokens)
        kv_in = h + edge_emb
        q = nn.Dense(self.embed_dim, kernel_init=ortho_init(1.0))(h).reshape(m, self.n_heads, head_dim)
        k = nn.Dense(self.embed_dim, kernel_init=ortho_init(1.0))(kv_in).reshape(m, self.n_heads, head_dim)
        v = nn.Dense(self.embed_dim, kernel_init=ortho_init(1.0))(kv_in).reshape(m, self.n_heads, head_dim)

        # Logits (M_query, M_key, H)
        logits = jnp.einsum("qhd,khd->qkh", q, k) / jnp.sqrt(float(head_dim))
        logits = logits - jnp.max(logits, axis=1, keepdims=True)
        # Paper Eq. (36): w_{iu} * exp(q_i^T k_u / sqrt(d_k)) / sum_{u'} w_{iu'} * exp(...)
        # When gate[u] == 0 (non-tree neighbor at d >= R_s - 2*d_bar or padded slot),
        # its contribution to BOTH numerator and denominator is identically 0 -> exact C^1 continuity!
        weights = gate[None, :, None] * jnp.exp(logits)
        attn = weights / (jnp.sum(weights, axis=1, keepdims=True) + 1e-12)

        agg = jnp.einsum("qkh,khd->qhd", attn, v).reshape(m, self.embed_dim)
        out = tokens + nn.Dense(self.embed_dim, kernel_init=ortho_init(1.0))(agg)
        ff = MLP((self.embed_dim, self.embed_dim), act_final=False, final_scale=1.0)(nn.LayerNorm()(out))
        return out + ff


class SingleRobotLocalGNN(nn.Module):
    embed_dim: int = 64
    n_heads: int = 4
    n_layers: int = 2

    @nn.compact
    def __call__(self, ego_feat: jnp.ndarray, node_feat: jnp.ndarray,
                 edge_feat: jnp.ndarray, attn_gate: jnp.ndarray) -> jnp.ndarray:
        """Encode one robot's local star graph G_{i,k}^{loc} -> (2 * embed_dim,) vector."""
        tokens = MLP((self.embed_dim, self.embed_dim), act_final=True)(
            jnp.concatenate([node_feat, edge_feat], axis=-1)
        )
        edge_emb = MLP((self.embed_dim,), act_final=True)(edge_feat)
        for _ in range(self.n_layers):
            tokens = RoleGatedTransformerLayer(self.embed_dim, self.n_heads)(tokens, edge_emb, attn_gate)

        z_ego = tokens[0]  # aggregated ego node embedding z_{i,k} (Eq. 36)
        xi_ego = MLP((self.embed_dim,), act_final=True)(ego_feat)
        return jnp.concatenate([z_ego, xi_ego], axis=-1)


class RoleGatedLocalGNN(nn.Module):
    """Vectorized decentralized encoder running independently on each robot in O(1) per-robot time."""
    embed_dim: int = 64
    n_heads: int = 4
    n_layers: int = 2

    @nn.compact
    def __call__(self, ego_feat: jnp.ndarray, node_feat: jnp.ndarray,
                 edge_feat: jnp.ndarray, attn_gate: jnp.ndarray) -> jnp.ndarray:
        per_robot = nn.vmap(
            SingleRobotLocalGNN,
            variable_axes={"params": None},
            split_rngs={"params": False},
            in_axes=(0, 0, 0, 0),
        )(embed_dim=self.embed_dim, n_heads=self.n_heads, n_layers=self.n_layers)
        return per_robot(ego_feat, node_feat, edge_feat, attn_gate)
