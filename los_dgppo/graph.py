"""Local star-graph observation structures for LOS-DGPPO (Paper Sec. IV-B)."""

from typing import Any, NamedTuple
import jax.numpy as jnp


class LocalObsGraph(NamedTuple):
    """Batched per-robot local heterogeneous graphs G_{i,k}^{loc} for all N robots.

    Shapes (for team size N and per-robot local token capacity M):
      - ego_feat:   (N, D_ego)    ego state embedding input [v_x, v_y, goal_dx, goal_dy, goal_dist]
      - node_feat:  (N, M, D_node) local token features (ego, goal, neighbors/sentinels, LiDAR hits)
      - edge_feat:  (N, M, 10)    10-D augmented edge features e_{ij,k}^{aug} (Eq. 34) / token edges
      - attn_gate:  (N, M)        role-differentiated smooth attention weights w_{iu} in [0, 1] (Eq. 35)
      - agent_pos:  (N, 2)        workspace positions (used ONLY by centralized critic V^l / eval, NEVER by actor or V^h)
      - env_state:  Any           simulator truth state (stripped before decentralized actor/V^h networks)
    """
    ego_feat: jnp.ndarray
    node_feat: jnp.ndarray
    edge_feat: jnp.ndarray
    attn_gate: jnp.ndarray
    agent_pos: jnp.ndarray
    env_state: Any = None

    def strip_env_state(self) -> "LocalObsGraph":
        return self._replace(env_state=None)
