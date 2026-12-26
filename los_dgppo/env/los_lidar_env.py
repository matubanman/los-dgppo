"""LOS-DGPPO Environment strictly implementing Paper Sections II, III, IV-B, and V-A.

Equation correspondence with paper/main.pdf:
  - Dynamics & step bound d_bar:           Eq. (2)-(5)
  - LiDAR point cloud Y_{i,k}:             Eq. (6)
  - Disk observation graph N_{i,k}:        Eq. (7)-(8)
  - Designated spanning tree T_*, N_i^*:   Eq. (9)-(10), Lemma 1, Sec. V-A (Euclidean MST)
  - 4 dimensionless local constraints:     Eq. (18)-(23), Proposition 1
  - Cooperative LoS margin cost l_LoS:     Eq. (25)-(27), Remark 1
  - Dual-criterion LiDAR + 10-D occluder
    edges + sentinel + C^1 role cutoff:    Eq. (33)-(35), Proposition 3, Theorem 2
"""

from typing import NamedTuple, Optional
import functools as ft
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from ..graph import LocalObsGraph
from .geometry import (
    ObstacleScene,
    bounded_degree_euclidean_mst,
    is_graph_connected,
    lidar_scan,
    pairwise_segment_clearance,
    point_to_obstacles_dist,
    point_to_segment_projection,
    safe_norm,
)

# Fixed per-robot local token capacities -> exact O(1) per-robot inference for any N (4..128)
MAX_NBR_SLOTS = 12
MAX_LIDAR_SLOTS = 16
TOTAL_LOCAL_TOKENS = 1 + 1 + MAX_NBR_SLOTS + MAX_LIDAR_SLOTS  # 30 tokens per robot
NODE_FEAT_DIM = 9
EDGE_FEAT_DIM = 10
EGO_FEAT_DIM = 5


class EnvState(NamedTuple):
    pos: jnp.ndarray          # (N, 2)
    vel: jnp.ndarray          # (N, 2)
    goal: jnp.ndarray         # (N, 2)
    tree: jnp.ndarray         # (N, N) bool designated spanning tree T_*
    scene: ObstacleScene      # static obstacles O
    step_count: jnp.ndarray   # int32 scalar
    ever_reached: jnp.ndarray # (N,) bool


class EnvConfig(NamedTuple):
    scenario: str = "RandomClutter"   # RandomClutter | NarrowDoorway | LCorridor | ScaleUp
    num_agents: int = 4
    n_obs: int = 8
    area_size: float = 2.0
    max_steps: int = 200
    dt: float = 0.03
    v_max: float = 0.5
    a_max: float = 10.0
    # Robot & sensor radii (Paper Sec. V-A & Propositions 1, 3)
    car_radius: float = 0.05          # r
    r_sense: float = 0.50             # R_s
    r_lidar: float = 0.50             # R_L
    n_rays: int = 32                  # N_ray
    r_los_max: float = 0.44           # R_LoS <= R_s - 2*d_bar - eps_r (Eq. 33: 0.50 - 0.0424 = 0.4576)
    r_los_0: float = 0.005            # physical LoS corridor radius r_{LoS,0} (Eq. 10)
    r_los_thr: float = 0.050          # r_LoS > r_{LoS,0} satisfying Eq. (24)
    delta_obs: float = 0.022          # >= d_bar (Eq. 24 & Remark 2)
    delta_col: float = 0.022          # inter-robot clearance buffer
    goal_radius: float = 0.07         # goal completion tolerance
    max_tree_degree: int = 3          # bounded tree degree Delta_bar
    # Local graph & role-differentiated cutoff (Paper Sec. IV-B, Eq. 34-35)
    k_ego_rays: int = 8               # K_ego
    k_seg_rays: int = 2               # K_seg per designated tree link
    r_cut_0: float = 0.28             # R_0 in (2r + delta_col, R_s - 2*d_bar)
    # Stage cost weights (Paper Sec. III-B, Eq. 25-27 & Sec. V-A)
    eta_d: float = 0.75               # R_des = eta_d * R_LoS
    eta_c: float = 2.50               # r_buf = eta_c * r_LoS
    w_p: float = 1.0                  # goal tracking distance weight
    w_u: float = 0.01                 # control effort weight
    w_v_goal: float = 0.15            # smooth braking damping inside goal zone
    w_dist: float = 0.30              # cooperative range margin weight
    w_occ: float = 0.50               # cooperative occlusion margin weight
    # Ablation switches (Paper Table I & Table II)
    use_los_cost: bool = True         # False -> w/o Cooperative Cost l_LoS
    use_occlusion_head: bool = True   # False -> w/o Occlusion Head h^(4) (3 heads)
    use_los_dgcbf: bool = True        # False -> w/o LoS-DGCBF h^(3:4) / Vanilla DGPPO (2 heads)
    use_occluder_graph: bool = True   # False -> w/o Role Cutoff & Occluder Edge
    use_smooth_cutoff: bool = True    # False -> hard binary disk indicator gate (Table II w_o_role_cutoff)

    @property
    def d_bar(self) -> float:
        return float(np.sqrt(2.0) * self.v_max * self.dt)

    @property
    def r_cut_end(self) -> float:
        return float(self.r_sense - 2.0 * self.d_bar)

    @property
    def r_des(self) -> float:
        return float(self.eta_d * self.r_los_max)

    @property
    def r_buf(self) -> float:
        return float(self.eta_c * self.r_los_thr)

    @property
    def active_head_indices(self) -> tuple[int, ...]:
        if not self.use_los_dgcbf:
            return (0, 1)
        if not self.use_occlusion_head:
            return (0, 1, 2)
        return (0, 1, 2, 3)

    @property
    def n_cost(self) -> int:
        return len(self.active_head_indices)


class LosLidarEnv:
    """Vectorizable JAX environment for LOS-DGPPO."""

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.num_agents = cfg.num_agents
        self.area_size = cfg.area_size
        self.max_episode_steps = cfg.max_steps
        self.dt = cfg.dt
        self.action_dim = 2
        self.state_dim = 4
        self.node_dim = NODE_FEAT_DIM
        self.edge_dim = EDGE_FEAT_DIM
        self.ego_dim = EGO_FEAT_DIM
        self.n_cost = cfg.n_cost

        # Sanity-check theoretical preconditions (Propositions 1 & 3, Theorem 2)
        assert cfg.r_los_max < cfg.r_cut_end, (
            f"Proposition 3 violated: R_LoS={cfg.r_los_max} must be < R_s - 2*d_bar={cfg.r_cut_end:.4f}"
        )
        assert 2.0 * cfg.car_radius + cfg.delta_col < cfg.r_cut_0 < cfg.r_cut_end, (
            "Theorem 2 cutoff interval violated: need 2r + delta_col < R_0 < R_s - 2*d_bar"
        )

    # ------------------------------------------------------------------
    # Smooth C^1 cosine cutoff sigma_cut (Paper Eq. 35)
    # ------------------------------------------------------------------
    def _sigma_cut(self, d: jnp.ndarray, r0: float, r1: float) -> jnp.ndarray:
        t = jnp.clip((d - r0) / jnp.maximum(r1 - r0, 1e-6), 0.0, 1.0)
        return 0.5 * (1.0 + jnp.cos(jnp.pi * t))

    # ------------------------------------------------------------------
    # Per-step sensor observation -> LocalObsGraph & 4-head constraints
    # ------------------------------------------------------------------
    def _sensor_quantities(self, state: EnvState):
        """Compute LiDAR scan, pairwise observations, c_tilde_LoS, and 4 constraint heads."""
        cfg = self.cfg
        n = self.num_agents
        pos, vel, goal, tree = state.pos, state.vel, state.goal, state.tree

        # 1. LiDAR point cloud Y_{i,k} (N, N_ray, 2)
        rel_hits, ranges, hit_mask = lidar_scan(pos, state.scene, cfg.n_rays, cfg.r_lidar)

        # 2. Pairwise relative states e_{ij,k} = (p_j - p_i, v_j - v_i) (Eq. 8)
        ep = pos[None, :, :] - pos[:, None, :]   # (N, N, 2): [i, j] is p_j - p_i
        ev = vel[None, :, :] - vel[:, None, :]   # (N, N, 2): [i, j] is v_j - v_i
        eye = jnp.eye(n, dtype=bool)
        dist_ij = jnp.linalg.norm(ep + eye[:, :, None] * 1e-6, axis=-1)
        dist_ij = jnp.where(eye, 1e6, dist_ij)
        in_obs = (~eye) & (dist_ij < cfg.r_sense)  # N_{i,k} (Eq. 7)

        # 3. Point-to-segment projection across all pairs and LiDAR rays (Eq. 21-22)
        def per_robot_occlusion(y_i, valid_y, ep_i, obs_i, tree_i):
            # y_i: (N_ray, 2), valid_y: (N_ray,), ep_i: (N, 2)
            has_any_hit = jnp.any(valid_y)

            def per_nbr(e_vec, is_obs_j, is_tree_j):
                lam_all, dseg_all = point_to_segment_projection(y_i, e_vec)  # (N_ray,)
                dseg_masked = jnp.where(valid_y, dseg_all, 1e6)
                b_star = jnp.argmin(dseg_masked)
                min_d = dseg_masked[b_star]
                c_obs = jnp.where(has_any_hit, min_d, cfg.r_lidar)
                # Eq. (22): if j in N_i,k -> c_obs; if j in N_i^* \ N_i,k -> 0.0
                c_tilde = jnp.where(is_obs_j, c_obs, jnp.where(is_tree_j, 0.0, cfg.r_lidar))
                lam_star = jnp.where(is_obs_j & has_any_hit, lam_all[b_star], 0.0)
                y_star = y_i[b_star]
                n_occ = jnp.where(
                    (is_obs_j & has_any_hit)[None],
                    y_star - lam_star * e_vec,
                    jnp.zeros((2,), dtype=jnp.float32),
                )
                return c_tilde, lam_star, n_occ, dseg_masked

            return jax.vmap(per_nbr)(ep_i, obs_i, tree_i)

        c_tilde, lam_star, n_occ, dseg_all = jax.vmap(per_robot_occlusion)(
            rel_hits, hit_mask, ep, in_obs, tree
        )
        # Shapes: c_tilde (N, N), lam_star (N, N), n_occ (N, N, 2), dseg_all (N, N, N_ray)

        # 4. Four dimensionless local constraint heads h_i^{(1:4)} (Eq. 18-23)
        # Head 1: obstacle avoidance h^{(1)}
        d_obs = jnp.min(jnp.where(hit_mask, ranges, cfg.r_lidar), axis=-1)  # (N,)
        r_obs_thr = cfg.car_radius + cfg.delta_obs
        h1 = (r_obs_thr - d_obs) / r_obs_thr

        # Head 2: inter-robot collision avoidance h^{(2)}
        d_col = jnp.min(jnp.where(in_obs, dist_ij, cfg.r_sense), axis=-1)   # (N,)
        r_col_thr = 2.0 * cfg.car_radius + cfg.delta_col
        h2 = (r_col_thr - d_col) / r_col_thr

        # Head 3: designated tree range h^{(3)} (Eq. 19-20)
        d_trunc = jnp.where(in_obs, dist_ij, cfg.r_sense)                   # (N, N)
        has_tree = jnp.any(tree, axis=-1)
        h3_raw = jnp.max(jnp.where(tree, (d_trunc - cfg.r_los_max) / cfg.r_los_max, -1.0), axis=-1)
        h3 = jnp.where(has_tree, h3_raw, -1.0)

        # Head 4: designated tree LiDAR occlusion h^{(4)} (Eq. 23)
        h4_raw = jnp.max(jnp.where(tree, (cfg.r_los_thr - c_tilde) / cfg.r_los_thr, -1.0), axis=-1)
        h4 = jnp.where(has_tree, h4_raw, -1.0)

        # Bounded O(1) clipping preserving exact zero-sublevel sets & near-zero linear slope
        heads_4 = jnp.clip(jnp.stack([h1, h2, h3, h4], axis=-1), -1.5, 1.5)  # (N, 4)

        return dict(
            rel_hits=rel_hits,
            ranges=ranges,
            hit_mask=hit_mask,
            ep=ep,
            ev=ev,
            dist_ij=dist_ij,
            in_obs=in_obs,
            c_tilde=c_tilde,
            lam_star=lam_star,
            n_occ=n_occ,
            dseg_all=dseg_all,
            heads_4=heads_4,
        )

    def build_obs_graph(self, state: EnvState, sq: Optional[dict] = None) -> LocalObsGraph:
        """Construct star-shaped local heterogeneous graph G_{i,k}^{loc} (Sec. IV-B)."""
        cfg = self.cfg
        n = self.num_agents
        if sq is None:
            sq = self._sensor_quantities(state)

        pos, vel, goal, tree = state.pos, state.vel, state.goal, state.tree
        goal_vec = goal - pos
        goal_dist = jnp.linalg.norm(goal_vec, axis=-1, keepdims=True)
        # Local receding-horizon clamping (> max N=4 travel distance ~1.25 m, so N=4 is unchanged
        # while arbitrary large-arena ScaleUp distances never saturate Graph Transformer attention)
        r_goal_horizon = 1.35
        goal_scale_obs = jnp.minimum(1.0, r_goal_horizon / jnp.maximum(goal_dist, 1e-6))
        goal_vec_obs = goal_vec * goal_scale_obs
        goal_dist_obs = jnp.minimum(goal_dist, r_goal_horizon)
        ego_feat = jnp.concatenate([vel, goal_vec_obs, goal_dist_obs], axis=-1)  # (N, 5)

        def build_single(i, v_i, g_vec_i, g_dist_i, rel_y, rng_y, valid_y,
                         ep_i, ev_i, d_i, obs_i, tree_i, c_i, lam_i, nocc_i, dseg_i):
            # --- Slot 0: Ego token ---
            ego_node = jnp.array([0.0, 0.0, v_i[0], v_i[1], 1.0, 0.0, 0.0, 0.0, 0.0])
            ego_edge = jnp.zeros((10,), dtype=jnp.float32)
            ego_gate = jnp.asarray(1.0, dtype=jnp.float32)

            # --- Slot 1: Goal token ---
            goal_node = jnp.array([g_vec_i[0], g_vec_i[1], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
            goal_edge = jnp.array([g_vec_i[0], g_vec_i[1], -v_i[0], -v_i[1], g_dist_i[0],
                                   0.0, 0.0, 0.0, 0.0, 0.0])
            goal_gate = jnp.asarray(1.0, dtype=jnp.float32)

            # --- Slots 2 .. 2+MAX_NBR_SLOTS-1: Neighbor & Sentinel tokens (Eq. 34-35) ---
            is_self = jnp.arange(n) == i
            if cfg.use_occluder_graph:
                # Tree neighbors (observed OR lost sentinel) come first, then closest observed non-tree
                priority = jnp.where(
                    is_self, 1e9,
                    jnp.where(tree_i, -100.0 + jnp.minimum(d_i, cfg.r_sense),
                              jnp.where(obs_i, d_i, 1e6 + d_i))
                )
            else:
                # Ablation w/o Role Cutoff & Occluder Edge: only observed neighbors, uniform gate
                priority = jnp.where(is_self, 1e9, jnp.where(obs_i, d_i, 1e6 + d_i))

            order = jnp.argsort(priority)
            # Pad/gather to fixed MAX_NBR_SLOTS even when N - 1 < MAX_NBR_SLOTS
            slot_ids = jnp.arange(MAX_NBR_SLOTS)
            valid_slot = slot_ids < (n - 1)
            j_idx = order[jnp.minimum(slot_ids, jnp.maximum(n - 2, 0))]

            j_obs = valid_slot & obs_i[j_idx]
            j_tree = valid_slot & tree_i[j_idx]
            j_lost = j_tree & (~j_obs) & cfg.use_occluder_graph
            j_active = j_obs | j_lost

            ep_s = jnp.where(j_obs[:, None], ep_i[j_idx], 0.0)
            ev_s = jnp.where(j_obs[:, None], ev_i[j_idx], 0.0)
            vj_s = jnp.where(j_obs[:, None], v_i[None, :] + ev_i[j_idx], 0.0)
            dist_s = jnp.where(j_obs, d_i[j_idx], jnp.where(j_lost, cfg.r_sense, 0.0))

            if cfg.use_occluder_graph:
                role_s = j_tree.astype(jnp.float32)
                c_s = jnp.where(j_obs, c_i[j_idx], 0.0)
                lam_s = jnp.where(j_obs, lam_i[j_idx], 0.0)
                nocc_s = jnp.where(j_obs[:, None], nocc_i[j_idx], 0.0)
                cut_s = self._sigma_cut(dist_s, cfg.r_cut_0, cfg.r_cut_end)
                # Eq. (35): w_ij = I_{tree} + (1 - I_{tree}) * sigma_cut(||e^p||)
                nbr_gate = jnp.where(j_active, role_s + (1.0 - role_s) * cut_s, 0.0)
            else:
                role_s = jnp.zeros_like(dist_s)
                c_s = jnp.zeros_like(dist_s)
                lam_s = jnp.zeros_like(dist_s)
                nocc_s = jnp.zeros_like(ep_s)
                if cfg.use_smooth_cutoff:
                    nbr_gate = jnp.where(j_obs, self._sigma_cut(dist_s, cfg.r_cut_0, cfg.r_cut_end), 0.0)
                else:
                    nbr_gate = jnp.where(j_obs, 1.0, 0.0)

            nbr_nodes = jnp.concatenate([
                ep_s,
                vj_s,
                jnp.zeros((MAX_NBR_SLOTS, 2), dtype=jnp.float32),
                j_active[:, None].astype(jnp.float32),
                jnp.zeros((MAX_NBR_SLOTS, 1), dtype=jnp.float32),
                j_lost[:, None].astype(jnp.float32),
            ], axis=-1)  # (MAX_NBR_SLOTS, 9)

            nbr_edges = jnp.concatenate([
                ep_s, ev_s, dist_s[:, None], role_s[:, None],
                c_s[:, None], lam_s[:, None], nocc_s,
            ], axis=-1)  # (MAX_NBR_SLOTS, 10)

            # --- Slots 2+MAX_NBR_SLOTS .. end: Dual-criterion LiDAR tokens (Sec. IV-B item 1) ---
            ego_rank = jnp.argsort(jnp.where(valid_y, rng_y, 1e6))
            k_ego_mask = jnp.zeros((cfg.n_rays,), dtype=bool).at[ego_rank[:cfg.k_ego_rays]].set(True)
            k_ego_mask = k_ego_mask & valid_y

            if cfg.use_occluder_graph:
                # Union with K_seg rays minimizing d_seg(y; e_{ij}^p) for each observed tree link
                obs_tree = tree_i & obs_i & (~is_self)

                def tree_link_rays(dseg_j, active_j):
                    r_idx = jnp.argsort(dseg_j)[:cfg.k_seg_rays]
                    m = jnp.zeros((cfg.n_rays,), dtype=bool).at[r_idx].set(True)
                    return m & valid_y & active_j

                seg_masks = jax.vmap(tree_link_rays)(dseg_i, obs_tree)  # (N, N_ray)
                union_mask = k_ego_mask | jnp.any(seg_masks, axis=0)
            else:
                union_mask = k_ego_mask

            ray_order = jnp.argsort(jnp.where(union_mask, rng_y, 1e6 + rng_y))[:MAX_LIDAR_SLOTS]
            sel_valid = union_mask[ray_order]
            y_sel = jnp.where(sel_valid[:, None], rel_y[ray_order], 0.0)
            r_sel = jnp.where(sel_valid, rng_y[ray_order], cfg.r_lidar)
            if cfg.use_smooth_cutoff:
                # Smooth range taper near R_L so rays entering R_L are also C^1-continuous
                lidar_taper = self._sigma_cut(r_sel, cfg.r_lidar - 2.0 * cfg.d_bar, cfg.r_lidar)
                lidar_gate = jnp.where(sel_valid, lidar_taper, 0.0)
            else:
                lidar_gate = jnp.where(sel_valid, 1.0, 0.0)

            lidar_nodes = jnp.concatenate([
                y_sel,
                jnp.zeros((MAX_LIDAR_SLOTS, 5), dtype=jnp.float32),
                sel_valid[:, None].astype(jnp.float32),
                jnp.zeros((MAX_LIDAR_SLOTS, 1), dtype=jnp.float32),
            ], axis=-1)  # (MAX_LIDAR_SLOTS, 9)

            v_neg = jnp.broadcast_to(-v_i, (MAX_LIDAR_SLOTS, 2))
            lidar_edges = jnp.concatenate([
                y_sel,
                jnp.where(sel_valid[:, None], v_neg, 0.0),
                jnp.where(sel_valid, r_sel, 0.0)[:, None],
                jnp.zeros((MAX_LIDAR_SLOTS, 5), dtype=jnp.float32),
            ], axis=-1)  # (MAX_LIDAR_SLOTS, 10)

            all_nodes = jnp.concatenate([ego_node[None], goal_node[None], nbr_nodes, lidar_nodes], axis=0)
            all_edges = jnp.concatenate([ego_edge[None], goal_edge[None], nbr_edges, lidar_edges], axis=0)
            all_gates = jnp.concatenate([ego_gate[None], goal_gate[None], nbr_gate, lidar_gate], axis=0)
            return all_nodes, all_edges, all_gates

        nodes, edges, gates = jax.vmap(build_single)(
            jnp.arange(n), vel, goal_vec_obs, goal_dist_obs,
            sq["rel_hits"], sq["ranges"], sq["hit_mask"],
            sq["ep"], sq["ev"], sq["dist_ij"], sq["in_obs"], tree,
            sq["c_tilde"], sq["lam_star"], sq["n_occ"], sq["dseg_all"],
        )
        return LocalObsGraph(
            ego_feat=ego_feat,
            node_feat=nodes,
            edge_feat=edges,
            attn_gate=gates,
            agent_pos=pos,
            env_state=state,
        )

    # ------------------------------------------------------------------
    # Stage cost l(x_k, u_k) = l_task + l_LoS (Paper Eq. 25-27)
    # ------------------------------------------------------------------
    def compute_stage_cost_and_constraints(self, state: EnvState, action: jnp.ndarray,
                                           sq: Optional[dict] = None):
        cfg = self.cfg
        if sq is None:
            sq = self._sensor_quantities(state)

        goal_dist = safe_norm(state.pos - state.goal, axis=-1)
        act_sq = jnp.sum(action * action, axis=-1)
        # Pure paper Eq. (25) reported as evaluation metric "Cumulative Task Cost"
        l_task_eval = jnp.mean(cfg.w_p * goal_dist + cfg.w_u * act_sq)
        # Smooth near-goal braking damping (zero at goal equilibrium p=p_goal, v=0)
        near_factor = jnp.exp(-jnp.square(goal_dist / (2.0 * cfg.goal_radius)))
        l_brake = jnp.mean(cfg.w_v_goal * jnp.sum(state.vel * state.vel, axis=-1) * near_factor)
        l_task = l_task_eval + l_brake

        # Cooperative LoS margin cost l_LoS (Eq. 26-27)
        if cfg.use_los_cost:
            tree = state.tree
            c_bar = jnp.minimum(sq["c_tilde"], sq["c_tilde"].T)  # symmetric bidirectional clearance
            psi_dist = jnp.square(
                jnp.maximum(0.0, (sq["dist_ij"] - cfg.r_des) / jnp.maximum(cfg.r_los_max - cfg.r_des, 1e-6))
            )
            psi_occ = jnp.square(
                jnp.maximum(0.0, (cfg.r_buf - c_bar) / jnp.maximum(cfg.r_buf - cfg.r_los_thr, 1e-6))
            )
            edge_term = cfg.w_dist * psi_dist + cfg.w_occ * psi_occ
            num_undirected = jnp.maximum(0.5 * jnp.sum(tree.astype(jnp.float32)), 1.0)
            l_los = (0.5 * jnp.sum(jnp.where(tree, edge_term, 0.0))) / num_undirected
        else:
            l_los = jnp.asarray(0.0, dtype=jnp.float32)

        total_stage_cost = l_task + l_los
        active_heads = sq["heads_4"][:, jnp.asarray(cfg.active_head_indices)]  # (N, M_c)
        return total_stage_cost, l_task_eval, l_los, active_heads, sq["heads_4"]

    # ------------------------------------------------------------------
    # True physical safety & G_LoS connectivity metrics (Paper Sec. V-A)
    # ------------------------------------------------------------------
    def physical_metrics(self, state: EnvState) -> dict:
        cfg = self.cfg
        n = self.num_agents
        pos = state.pos
        # Obstacle collision: dist(p_i, O) < r
        obs_d = jax.vmap(lambda p: point_to_obstacles_dist(p, state.scene, include_boundary=False))(pos)
        agent_obs_col = obs_d < cfg.car_radius
        obs_collision = jnp.any(agent_obs_col)
        # Inter-robot collision: ||p_i - p_j||_2 < 2r
        eye = jnp.eye(n, dtype=bool)
        pair_d = jnp.linalg.norm(pos[:, None, :] - pos[None, :, :] + eye[:, :, None], axis=-1)
        pair_d = jnp.where(eye, 1e6, pair_d)
        agent_pair_col = jnp.any(pair_d < 2.0 * cfg.car_radius, axis=-1)
        pair_collision = jnp.any(agent_pair_col)
        agent_collision = agent_obs_col | agent_pair_col

        # True G_LoS(x_k) connectivity (Paper Eq. 10)
        seg_clr = pairwise_segment_clearance(pos, state.scene)
        e_los = (~eye) & (pair_d <= cfg.r_los_max) & (seg_clr >= cfg.r_los_0)
        los_connected = is_graph_connected(e_los)
        tree_preserved = jnp.all(jnp.where(state.tree, e_los, True))

        goal_dist = jnp.linalg.norm(pos - state.goal, axis=-1)
        at_goal = goal_dist <= cfg.goal_radius
        return dict(
            obs_collision=obs_collision,
            pair_collision=pair_collision,
            any_collision=obs_collision | pair_collision,
            agent_collision=agent_collision,
            los_connected=los_connected,
            tree_preserved=tree_preserved,
            at_goal=at_goal,
            all_at_goal=jnp.all(at_goal),
            all_ever_reached=jnp.all(state.ever_reached | at_goal),
            mean_goal_dist=jnp.mean(goal_dist),
        )

    # ------------------------------------------------------------------
    # Clipped forward-Euler step (Paper Eq. 3-4)
    # ------------------------------------------------------------------
    def step(self, obs_graph: LocalObsGraph, action: jnp.ndarray):
        cfg = self.cfg
        state: EnvState = obs_graph.env_state
        act = jnp.clip(action, -1.0, 1.0)

        sq = self._sensor_quantities(state)
        stage_cost, l_task_eval, l_los, active_heads, heads_4 = (
            self.compute_stage_cost_and_constraints(state, act, sq)
        )
        phys = self.physical_metrics(state)

        # Dynamics update Eq. (3)
        raw_pos = state.pos + cfg.dt * state.vel
        next_pos = jnp.clip(raw_pos, cfg.car_radius * 0.5, state.scene.area_size - cfg.car_radius * 0.5)
        raw_vel = jnp.clip(state.vel + cfg.dt * (cfg.a_max * act), -cfg.v_max, cfg.v_max)
        # Zero outward normal velocity if workspace box projection clamped the coordinate
        hit_low = raw_pos <= cfg.car_radius * 0.5
        hit_high = raw_pos >= state.scene.area_size - cfg.car_radius * 0.5
        next_vel = jnp.where(hit_low, jnp.maximum(raw_vel, 0.0),
                             jnp.where(hit_high, jnp.minimum(raw_vel, 0.0), raw_vel))

        next_dist = jnp.linalg.norm(next_pos - state.goal, axis=-1)
        next_ever = state.ever_reached | (next_dist <= cfg.goal_radius)
        next_step = state.step_count + 1
        done = next_step >= cfg.max_steps

        next_state = EnvState(
            pos=next_pos,
            vel=next_vel,
            goal=state.goal,
            tree=state.tree,
            scene=state.scene,
            step_count=next_step,
            ever_reached=next_ever,
        )
        next_sq = self._sensor_quantities(next_state)
        next_graph = self.build_obs_graph(next_state, next_sq)
        next_active_heads = next_sq["heads_4"][:, jnp.asarray(cfg.active_head_indices)]

        info = dict(
            stage_cost=stage_cost,
            task_cost=l_task_eval,
            los_cost=l_los,
            heads_4=heads_4,
            next_active_heads=next_active_heads,
            **phys,
        )
        # Reward is -stage_cost for compatibility; LOS-DGPPO directly uses stage_cost = -reward
        return next_graph, -stage_cost, active_heads, done, info

    # ------------------------------------------------------------------
    # Scenario generators (Paper Sec. V-A: 4 benchmark scenarios)
    # ------------------------------------------------------------------
    def _formation_offsets(self, key: jnp.ndarray, spacing: float) -> jnp.ndarray:
        """Compact 2-D lattice formation centered at 0 with small jitter and random rotation."""
        n = self.num_agents
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        gx, gy = np.meshgrid(np.arange(cols) - 0.5 * (cols - 1),
                             np.arange(rows) - 0.5 * (rows - 1))
        base = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)[:n] * spacing
        base = jnp.asarray(base, dtype=jnp.float32)
        k_rot, k_jit = jr.split(key)
        ang = jr.uniform(k_rot, (), minval=0.0, maxval=2.0 * jnp.pi)
        c, s = jnp.cos(ang), jnp.sin(ang)
        rot = jnp.array([[c, -s], [s, c]])
        pts = base @ rot.T + jr.uniform(k_jit, (n, 2), minval=-0.015, maxval=0.015)
        return pts - jnp.mean(pts, axis=0, keepdims=True)

    def _reset_random_clutter(self, key: jnp.ndarray) -> EnvState:
        """Scenario (i) & (iv): Random Clutter with cylindrical pillars & diverging goals."""
        cfg = self.cfg
        L = cfg.area_size
        m_c = max(cfg.n_obs, 1)
        k_ang, k_s, k_g, k_obs, k_perm = jr.split(key, 5)

        # Start and goal team centers on opposite sides along random orientation
        ang = jr.uniform(k_ang, (), minval=0.0, maxval=2.0 * jnp.pi)
        dir_u = jnp.array([jnp.cos(ang), jnp.sin(ang)])
        center_mid = jnp.array([0.5 * L, 0.5 * L]) + jr.uniform(k_ang, (2,), minval=-0.08 * L, maxval=0.08 * L)
        travel_half = 0.28 * L
        c_start = jnp.clip(center_mid - travel_half * dir_u, 0.24 * L, 0.76 * L)
        c_goal = jnp.clip(center_mid + travel_half * dir_u, 0.24 * L, 0.76 * L)

        # Start cluster (<= R_des=0.33 m) and diverging goals preserving lattice feasibility & bounded
        # local neighbor density (Theorem 2 Claim 2) across all team sizes N in {4, 16, 32, 64, 128}.
        is_scaleup = self.num_agents > 4
        if is_scaleup or cfg.n_obs <= 8:
            base_spacing = 0.27 if is_scaleup else 0.20
            start_off = self._formation_offsets(k_s, spacing=base_spacing)
            k_gs, k_gj = jr.split(k_g)
            s_min, s_max = (1.03, 1.12) if is_scaleup else (1.12, 1.28)
            j_lim = 0.016 if is_scaleup else 0.022
            team_scale = jr.uniform(k_gs, (1, 2), minval=s_min, maxval=s_max)
            goal_jitter = jr.uniform(k_gj, (self.num_agents, 2), minval=-j_lim, maxval=j_lim)
            goal_off = start_off * team_scale + goal_jitter
            goal_off = goal_off - jnp.mean(goal_off, axis=0, keepdims=True)
            pos = jnp.clip(c_start[None, :] + start_off, 0.16, L - 0.16)
            goal = jnp.clip(c_goal[None, :] + goal_off, 0.16, L - 0.16)
        else:
            # Dense Clutter evaluation benchmark (N=4, n_obs > 8): laterally stretched goal lattice
            # (<= R_des, 100% LoS-feasible) + centerline-straddling pillars testing symmetry-breaking.
            perp_u = jnp.array([-dir_u[1], dir_u[0]])
            c_mid_d = jnp.array([0.5 * L, 0.5 * L]) + jr.uniform(k_ang, (2,), minval=-0.05 * L, maxval=0.05 * L)
            c_start = jnp.clip(c_mid_d - 0.32 * L * dir_u, 0.21 * L, 0.79 * L)
            c_goal = jnp.clip(c_mid_d + 0.32 * L * dir_u, 0.21 * L, 0.79 * L)
            start_off = self._formation_offsets(k_s, spacing=0.19)
            k_gs, k_gj = jr.split(k_g)
            lon = jnp.sum(start_off * dir_u[None, :], axis=-1, keepdims=True)
            lat = jnp.sum(start_off * perp_u[None, :], axis=-1, keepdims=True)
            lat_scale = jr.uniform(k_gs, (), minval=1.54, maxval=1.68)
            goal_off = lon * 1.08 * dir_u[None, :] + (lat * lat_scale) * perp_u[None, :]
            goal_off = goal_off + jr.uniform(k_gj, (self.num_agents, 2), minval=-0.012, maxval=0.012)
            goal_off = goal_off - jnp.mean(goal_off, axis=0, keepdims=True)
            pos = jnp.clip(c_start[None, :] + start_off, 0.15, L - 0.15)
            goal = jnp.clip(c_goal[None, :] + goal_off, 0.15, L - 0.15)

        # Sample cylindrical obstacles clearing both start and goal formation disks
        team_rad_s = jnp.max(jnp.linalg.norm(pos - c_start[None, :], axis=-1)) + cfg.car_radius + cfg.delta_obs + 0.06
        team_rad_g = jnp.max(jnp.linalg.norm(goal - c_goal[None, :], axis=-1)) + cfg.car_radius + cfg.delta_obs + 0.06

        if is_scaleup or cfg.n_obs <= 8:
            # Exact training & ScaleUp distribution (n_obs=8 for N=4 training)
            k_c, k_r = jr.split(k_obs)
            cand_centers = jr.uniform(k_c, (m_c, 2), minval=0.18, maxval=L - 0.18)
            mid_blocker = 0.5 * (c_start + c_goal) + jr.uniform(k_perm, (2,), minval=-0.10, maxval=0.10)
            cand_centers = cand_centers.at[0].set(mid_blocker)
            radii = jr.uniform(k_r, (m_c,), minval=0.065, maxval=0.11)

            clear_s = jnp.linalg.norm(cand_centers - c_start[None, :], axis=-1) > (team_rad_s + radii)
            clear_g = jnp.linalg.norm(cand_centers - c_goal[None, :], axis=-1) > (team_rad_g + radii)
            valid_c = (clear_s & clear_g) & (jnp.arange(m_c) < cfg.n_obs)
            centers = jnp.where(valid_c[:, None], cand_centers, -100.0)
            final_radii = jnp.where(valid_c, radii, 0.0)
        else:
            # Dense Clutter evaluation benchmark (N=4, n_obs > 8): centerline-straddling pillars
            # along the start-to-goal corridor + non-overlapping scattered clutter (gap >= 0.165 m).
            team_rad_s = jnp.max(jnp.linalg.norm(pos - c_start[None, :], axis=-1)) + cfg.car_radius + cfg.delta_obs + 0.045
            team_rad_g = jnp.max(jnp.linalg.norm(goal - c_goal[None, :], axis=-1)) + cfg.car_radius + cfg.delta_obs + 0.045
            n_pool = max(4 * m_c, 64)
            k_c, k_r, k_ch1, k_ch2 = jr.split(k_obs, 4)
            pool_centers = jr.uniform(k_c, (n_pool, 2), minval=0.15, maxval=L - 0.15)
            pool_radii = jr.uniform(k_r, (n_pool,), minval=0.072, maxval=0.108)

            perp_u = jnp.array([-dir_u[1], dir_u[0]])
            lat_j = jr.uniform(k_ch1, (4,), minval=-0.02, maxval=0.02)
            p0 = 0.50 * (c_start + c_goal) + perp_u * lat_j[0]
            p1 = 0.65 * c_start + 0.35 * c_goal + perp_u * lat_j[1]
            p2 = 0.35 * c_start + 0.65 * c_goal + perp_u * lat_j[2]
            p3 = 0.50 * (c_start + c_goal) + perp_u * jnp.where(jr.bernoulli(k_perm, 0.5), 0.28, -0.28)
            chicane_pts = jnp.clip(jnp.stack([p0, p1, p2, p3], axis=0), 0.18, L - 0.18)
            chicane_rad = jr.uniform(k_ch2, (4,), minval=0.095, maxval=0.118)
            pool_centers = pool_centers.at[:4].set(chicane_pts)
            pool_radii = pool_radii.at[:4].set(chicane_rad)

            min_gap = 0.165  # > 2*(r + delta_obs) = 0.144 m -> always navigable without wall merges

            def accept_step(carry, inp):
                acc_c, acc_r, acc_v, cnt = carry
                c_i, r_i = inp
                ok_sg = (
                    (jnp.linalg.norm(c_i - c_start) > (team_rad_s + r_i + 0.01))
                    & (jnp.linalg.norm(c_i - c_goal) > (team_rad_g + r_i + 0.01))
                )
                dists = jnp.linalg.norm(acc_c - c_i[None, :], axis=-1)
                ok_sep = jnp.all(jnp.where(acc_v, dists > (acc_r + r_i + min_gap), True))
                take = ok_sg & ok_sep & (cnt < m_c)
                slot = jnp.minimum(cnt, m_c - 1)
                new_c = jnp.where(take, acc_c.at[slot].set(c_i), acc_c)
                new_r = jnp.where(take, acc_r.at[slot].set(r_i), acc_r)
                new_v = jnp.where(take, acc_v.at[slot].set(True), acc_v)
                new_cnt = cnt + take.astype(jnp.int32)
                return (new_c, new_r, new_v, new_cnt), None

            init_carry = (
                jnp.full((m_c, 2), -100.0, dtype=jnp.float32),
                jnp.zeros((m_c,), dtype=jnp.float32),
                jnp.zeros((m_c,), dtype=bool),
                jnp.asarray(0, dtype=jnp.int32),
            )
            (centers, final_radii, valid_c, _), _ = jax.lax.scan(
                accept_step, init_carry, (pool_centers, pool_radii)
            )

        scene = ObstacleScene(
            circle_centers=centers,
            circle_radii=final_radii,
            circle_valid=valid_c,
            rect_centers=jnp.full((1, 2), -100.0, dtype=jnp.float32),
            rect_wh=jnp.zeros((1, 2), dtype=jnp.float32),
            rect_theta=jnp.zeros((1,), dtype=jnp.float32),
            rect_valid=jnp.zeros((1,), dtype=bool),
            area_size=jnp.asarray(L, dtype=jnp.float32),
            include_boundary_walls=True,
        )
        return self._finalize_initial_state(pos, goal, scene)

    def _reset_narrow_doorway(self, key: jnp.ndarray) -> EnvState:
        """Scenario (ii): Narrow Doorway with rounded jambs & dual centerline-straddling bollards."""
        cfg = self.cfg
        L = cfg.area_size
        k1, k2, k3, k4, k5, k6 = jr.split(key, 6)

        flip = jr.bernoulli(k1, 0.5)
        wall_x = jr.uniform(k2, (), minval=0.48 * L, maxval=0.52 * L)
        door_y = jr.uniform(k3, (), minval=0.36 * L, maxval=0.64 * L)
        gap_w = jr.uniform(k4, (), minval=0.56, maxval=0.62)
        wall_thick = 0.14
        jamb_r = 0.070  # Proposition-1-compliant rounded doorway jambs

        half_open = 0.5 * gap_w + jamb_r
        low_h = jnp.maximum(door_y - half_open, 0.04)
        high_h = jnp.maximum(L - (door_y + half_open), 0.04)
        rect_centers = jnp.array([
            [wall_x, 0.5 * low_h],
            [wall_x, L - 0.5 * high_h],
        ], dtype=jnp.float32)
        rect_wh = jnp.array([
            [wall_thick, low_h],
            [wall_thick, high_h],
        ], dtype=jnp.float32)
        rect_valid = jnp.array([low_h > 0.05, high_h > 0.05])

        # Dual centerline bollards upstream & downstream of doorway (triggers bifurcation LoS breaks)
        b_y1 = door_y + jr.uniform(k5, (), minval=-0.03, maxval=0.03)
        b_y2 = door_y + jr.uniform(k6, (), minval=-0.03, maxval=0.03)
        circle_centers = jnp.array([
            [wall_x, door_y - half_open],
            [wall_x, door_y + half_open],
            [wall_x - 0.44, b_y1],
            [wall_x + 0.44, b_y2],
        ], dtype=jnp.float32)
        circle_radii = jnp.array([jamb_r, jamb_r, 0.102, 0.102], dtype=jnp.float32)
        circle_valid = jnp.array([True, True, True, True])

        # Compact 2-D random-rotated start & goal formations traversing dual centerline bollards & narrow doorway
        sx = jnp.where(flip, 0.87 * L, 0.13 * L)
        gx = jnp.where(flip, 0.13 * L, 0.87 * L)
        form_off = self._formation_offsets(jr.fold_in(k4, 7), spacing=0.20)
        pos = jnp.clip(jnp.array([sx, door_y])[None, :] + form_off, 0.18, L - 0.18)
        goal = jnp.clip(jnp.array([gx, door_y])[None, :] + form_off, 0.18, L - 0.18)

        scene = ObstacleScene(
            circle_centers=circle_centers,
            circle_radii=circle_radii,
            circle_valid=circle_valid,
            rect_centers=rect_centers,
            rect_wh=rect_wh,
            rect_theta=jnp.zeros((2,), dtype=jnp.float32),
            rect_valid=rect_valid,
            area_size=jnp.asarray(L, dtype=jnp.float32),
            include_boundary_walls=True,
        )
        return self._finalize_initial_state(pos, goal, scene)

    def _reset_l_corridor(self, key: jnp.ndarray) -> EnvState:
        """Scenario (iii): 90-deg Nonconvex L-Corridor with split-depth corner-relay goals (Paper Remark 1)."""
        cfg = self.cfg
        L = cfg.area_size
        k1, k2, k3, k4, k5 = jr.split(key, 5)

        # Inner rectangular block occupies [cx, L] x [0, cy], forming a 90-deg L-corridor
        corridor_w = jr.uniform(k1, (), minval=0.33 * L, maxval=0.36 * L)
        cx = corridor_w
        cy = L - corridor_w
        block_center = jnp.array([0.5 * (cx + L), 0.5 * cy])
        block_wh = jnp.array([L - cx, cy])

        # Rounded inner corner apex + centerline vertical-leg pillar + horizontal-leg pillar
        k_p1, k_p2 = jr.split(k4)
        p1 = jnp.array([0.50 * cx + jr.uniform(k_p1, (), minval=-0.02, maxval=0.02), 0.50 * L])
        p2 = jnp.array([cx + 0.11 * L, cy + 0.25 * corridor_w + jr.uniform(k_p2, (), minval=-0.015, maxval=0.015)])
        circle_centers = jnp.stack([jnp.array([cx, cy]), p1, p2], axis=0)
        circle_radii = jnp.array([0.058, 0.075, 0.058], dtype=jnp.float32)
        circle_valid = jnp.array([True, True, True])

        if self.num_agents == 4:
            # Paper Sec. III-B Remark 1 split-depth corner-relay problem:
            # Robot 0 starts nearest the bend with goal G0 BEFORE the 90-deg corner (y = cy - 0.04),
            # while Robot 3 starts lowest with goal G3 PAST the corner & p2 in the horizontal leg;
            # every goal link is <= 0.325 m < R_des=0.33 m (100% feasible zero-bias equilibrium).
            ks_jit, kg_jit = jr.split(k5)
            base_start = jnp.array([
                [0.60 * cx, 0.29 * L],
                [0.40 * cx, 0.23 * L],
                [0.60 * cx, 0.17 * L],
                [0.40 * cx, 0.11 * L],
            ], dtype=jnp.float32)
            base_goal = jnp.array([
                [0.74 * cx, cy - 0.04],
                [0.68 * cx, cy + 0.34 * corridor_w],
                [cx + 0.02 * L, cy + 0.56 * corridor_w],
                [cx + 0.16 * L, cy + 0.64 * corridor_w],
            ], dtype=jnp.float32)
            pos = jnp.clip(base_start + jr.uniform(ks_jit, (4, 2), minval=-0.008, maxval=0.008), 0.14, L - 0.14)
            goal = jnp.clip(base_goal + jr.uniform(kg_jit, (4, 2), minval=-0.008, maxval=0.008), 0.14, L - 0.14)
        else:
            start_off = self._formation_offsets(k2, spacing=0.18)
            goal_scale = jr.uniform(k3, (1, 2), minval=1.06, maxval=1.16)
            goal_off = start_off * goal_scale
            goal_off = goal_off - jnp.mean(goal_off, axis=0, keepdims=True)
            c_start = jnp.array([0.48 * cx, 0.20 * L])
            c_goal = jnp.array([L - 0.18 * L, 0.5 * (cy + L)])
            pos = jnp.clip(c_start[None, :] + start_off, 0.15, L - 0.15)
            goal = jnp.clip(c_goal[None, :] + goal_off, 0.15, L - 0.15)

        # Randomly mirror horizontally/vertically across all 4 L-orientations
        flip_x = jr.bernoulli(k2, 0.5)
        flip_y = jr.bernoulli(k3, 0.5)

        def mirror(pts):
            px = jnp.where(flip_x, L - pts[..., 0], pts[..., 0])
            py = jnp.where(flip_y, L - pts[..., 1], pts[..., 1])
            return jnp.stack([px, py], axis=-1)

        pos = mirror(pos)
        goal = mirror(goal)
        bc = mirror(block_center)
        cc = mirror(circle_centers)

        scene = ObstacleScene(
            circle_centers=cc,
            circle_radii=circle_radii,
            circle_valid=circle_valid,
            rect_centers=bc[None, :],
            rect_wh=block_wh[None, :],
            rect_theta=jnp.zeros((1,), dtype=jnp.float32),
            rect_valid=jnp.ones((1,), dtype=bool),
            area_size=jnp.asarray(L, dtype=jnp.float32),
            include_boundary_walls=True,
        )
        return self._finalize_initial_state(pos, goal, scene)

    def _finalize_initial_state(self, pos: jnp.ndarray, goal: jnp.ndarray,
                                scene: ObstacleScene) -> EnvState:
        cfg = self.cfg
        n = self.num_agents
        eye = jnp.eye(n, dtype=bool)
        dist = jnp.linalg.norm(pos[:, None, :] - pos[None, :, :] + eye[:, :, None], axis=-1)
        seg_clr = pairwise_segment_clearance(pos, scene)
        valid_los = (~eye) & (dist <= cfg.r_los_max) & (seg_clr >= cfg.r_los_thr)
        tree = bounded_degree_euclidean_mst(pos, valid_los, max_degree=cfg.max_tree_degree)
        at_goal = jnp.linalg.norm(pos - goal, axis=-1) <= cfg.goal_radius
        return EnvState(
            pos=pos,
            vel=jnp.zeros_like(pos),
            goal=goal,
            tree=tree,
            scene=scene,
            step_count=jnp.asarray(0, dtype=jnp.int32),
            ever_reached=at_goal,
        )

    def reset(self, key: jnp.ndarray) -> LocalObsGraph:
        sc = self.cfg.scenario
        if sc in ("RandomClutter", "ScaleUp"):
            state = self._reset_random_clutter(key)
        elif sc == "NarrowDoorway":
            state = self._reset_narrow_doorway(key)
        elif sc == "LCorridor":
            state = self._reset_l_corridor(key)
        else:
            raise ValueError(f"Unknown scenario: {sc}")
        return self.build_obs_graph(state)
