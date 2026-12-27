"""Vectorized JAX Environment for Communication-Free Heterogeneous Visual
Leader-Follower Navigation with Global LoS Connectivity (Het-LoS-DGPPO).

Strictly implements the complete pure-RL + DGCBF method (zero online safety filter):
  1. Proposition 1: Instantaneous body-frame anonymous visual alpha-beta observer
     (random unknown initial heading psi_{i,0} in SO(2), noisy single-step gyro
     dpsi_{i,k}, noisy camera detections ||w_p|| <= w_p_max, permutation-sorted
     anonymous neighbor slots, and dual-side 2D LiDAR link occlusion geometry).
  2. Theorem 1 (with Blind Spot 1 & 2 fixes): Zero-communication hysteretic
     Exclusive-RWPC + R2-Leaf dynamic topology automaton producing dynamic roles
     (is_leader, is_parent, is_escort, has_escort) with strict dual threshold ordering.
  3. Module 3 (Leader 0 ONLY): Parallel GPU clearance-penalized geodesic field
     producing body-frame near/far dual lookahead waypoints (wp1, wp2);
     Ordinary Followers 1..N-1 receive ZERO goal/waypoint information (gate = 0).
  4. 5-Head Output-Feedback + Root-Bottleneck DGCBF signals:
     h^(1) static obstacle, h^(2) inter-robot collision, h^(3) dynamic protected
     link range, h^(4) dynamic protected link occlusion, and h^(5) CTDE privileged
     min-max global root connectivity bottleneck h_i^{root}(x_k).
"""

import sys
from pathlib import Path
from typing import Any, NamedTuple, Optional
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

# Reuse exact 2D obstacle raycasting & segment-clearance primitives from los_dgppo
_LOS_DGPPO_ROOT = str(Path(__file__).resolve().parents[3] / "los_dgppo")
if _LOS_DGPPO_ROOT not in sys.path:
    sys.path.insert(0, _LOS_DGPPO_ROOT)

from los_dgppo.env.geometry import (  # noqa: E402
    ObstacleScene,
    lidar_scan,
    pairwise_segment_clearance,
    point_to_obstacles_dist,
    point_to_segment_projection,
    safe_norm,
)

# Fixed per-robot local token capacities (O(1) per-robot inference across team sizes)
MAX_CIRCLES = 16
MAX_RECTS = 4
GRID_N = 32
MAX_NBR_SLOTS = 8
MAX_LIDAR_SLOTS = 14
# Token layout: [0: ego, 1: wp1, 2: wp2, 3..3+MAX_NBR: neighbors, rest: LiDAR]
TOTAL_TOKENS = 3 + MAX_NBR_SLOTS + MAX_LIDAR_SLOTS  # 25 tokens
EGO_DIM = 8
NODE_DIM = 11
EDGE_DIM = 13


class HetObsGraph(NamedTuple):
    ego_feat: jnp.ndarray    # (N, 8)  strictly in instantaneous body frame F_{i,k}^{body}
    node_feat: jnp.ndarray   # (N, M, 11)
    edge_feat: jnp.ndarray   # (N, M, 13)
    attn_gate: jnp.ndarray   # (N, M)
    agent_pos: jnp.ndarray   # (N, 2)  used ONLY by centralized CTDE cost critic V^l, NEVER by Actor/V^h!
    goal_pos: jnp.ndarray    # (2,)    used ONLY by centralized CTDE cost critic V^l, NEVER by Actor/V^h!
    priv_geo: jnp.ndarray    # (N,)    used ONLY by centralized CTDE cost critic V^l, NEVER by Actor/V^h!
    env_state: Any = None

    def strip_env_state(self) -> "HetObsGraph":
        return self._replace(env_state=None)


class HetEnvState(NamedTuple):
    pos: jnp.ndarray          # (N, 2) world positions
    vel: jnp.ndarray          # (N, 2) world velocities
    psi: jnp.ndarray          # (N,)   body headings in [-pi, pi] (no shared compass!)
    goal: jnp.ndarray         # (2,)   operator goal known ONLY to Leader 0
    geodesic: jnp.ndarray     # (GRID_N, GRID_N) Leader 0's map geodesic cost-to-go field
    scene: ObstacleScene      # static obstacles (MAX_CIRCLES, MAX_RECTS)
    # Local onboard observer & topology automaton states (each row i is strictly private to robot i!)
    r_hat: jnp.ndarray        # (N, N, 2) i's body-frame relative position estimate of j
    v_hat: jnp.ndarray        # (N, N, 2) i's body-frame relative velocity estimate of j
    was_vis: jnp.ndarray      # (N, N) bool
    coast_steps: jnp.ndarray  # (N, N) int32
    pi_parent: jnp.ndarray    # (N,) int32 local parent index (pi[0] == 0)
    may_depend: jnp.ndarray   # (N, N) bool hysteretic escort latch (on BOTH Leader 0 & Followers!)
    u_prev_body: jnp.ndarray  # (N, 2) previous executed body-frame acceleration
    dpsi_meas: jnp.ndarray    # (N,) noisy single-step gyro yaw increment
    flow_trace: jnp.ndarray   # (N, 2) body-frame exponentially-smoothed upstream velocity memory
    heads: jnp.ndarray        # (N, M_c) active DGCBF constraint heads at current observation
    e_los: jnp.ndarray        # (N, N) bool ground-truth physical LoS adjacency at current step
    dist_true: jnp.ndarray    # (N, N) ground-truth pairwise Euclidean distances at current step
    c_min_lid: jnp.ndarray    # (N, N) onboard LiDAR link clearance at current step
    step_count: jnp.ndarray   # int32
    ever_team_goal: jnp.ndarray  # bool scalar


class HetEnvConfig(NamedTuple):
    scenario: str = "MixedCurriculum"  # MixedCurriculum | DenseForest | DoubleBend | CulDeSacT
    num_agents: int = 4
    area_size: float = 4.0
    max_steps: int = 320
    dt: float = 0.05
    v_max: float = 0.68
    a_max: float = 4.20
    # Physical LEAP_ROS scale (car diameter 0.20 m)
    car_radius: float = 0.10
    r_sense: float = 2.00
    r_lidar: float = 2.00
    n_rays: int = 64
    # Dual threshold ordering (Blind Spot 2 theorem coupling):
    #   Clearance: r_los_0 (0.025) < r_los_thr (0.065) < r_peel_los (0.125) < r_cap_los (0.160) < r_buf (0.24)
    #   Distance : r_cap (0.96) < r_peel (1.12) < r_des (1.22) < r_los_max_tilde (1.64) < r_los_max (1.72)
    r_los_0: float = 0.025
    r_los_thr: float = 0.065
    r_peel_los: float = 0.125
    r_cap_los: float = 0.160
    r_buf: float = 0.240
    r_cap: float = 0.96
    r_peel: float = 1.12
    r_des: float = 1.22
    r_los_max: float = 1.72
    delta_obs: float = 0.045
    delta_col: float = 0.050
    delta_ray: float = 0.010
    goal_radius: float = 0.22
    team_gather_rad: float = 1.15
    # Sensor noise & observer gains (Proposition 1: rho(A_obs) ~= 0.592 < 1)
    w_p_max: float = 0.012
    w_gyro_max: float = 0.015
    obs_alpha: float = 0.65
    obs_beta: float = 0.30
    # Inter-robot cylinder body occlusion switch
    use_body_occlusion: bool = True
    # Local graph & stage cost weights
    k_ego_rays: int = 8
    r_cut_0: float = 1.05
    w_lead_goal: float = 1.15
    w_team_follow: float = 0.85
    w_u: float = 0.008
    w_v_goal: float = 0.20
    w_dist: float = 0.35
    w_occ: float = 0.55
    # Ablation switches
    use_exclusive_rwpc: bool = True
    use_root_bottleneck_head: bool = True
    use_los_cost: bool = True


def compute_prop1_bounds(cfg: HetEnvConfig, steps: int = 300) -> tuple[float, float]:
    dt = cfg.dt
    A = np.array([[1.0 - cfg.obs_alpha, (1.0 - cfg.obs_alpha) * dt],
                  [-cfg.obs_beta / dt, 1.0 - cfg.obs_beta]])
    Bu = np.array([0.5 * (1.0 - cfg.obs_alpha) * dt**2, (1.0 - 0.5 * cfg.obs_beta) * dt])
    Bw = np.array([-cfg.obs_alpha, -cfg.obs_beta / dt])
    w_tot = cfg.w_p_max + cfg.w_gyro_max * dt * cfg.r_sense
    er, ev, Ak = 0.0, 0.0, np.eye(2)
    for _ in range(steps):
        bu, bw = Ak @ Bu, Ak @ Bw
        er += cfg.a_max * abs(bu[0]) + w_tot * abs(bw[0])
        ev += cfg.a_max * abs(bu[1]) + w_tot * abs(bw[1])
        Ak = Ak @ A
    return float(er), float(ev)


def compute_geodesic_field_jax(goal: jnp.ndarray, scene: ObstacleScene) -> jnp.ndarray:
    """Fast pure-JAX 24x24 clearance-penalized geodesic field on Leader 0's map."""
    L = scene.area_size
    res = L / float(GRID_N)
    coords = (jnp.arange(GRID_N, dtype=jnp.float32) + 0.5) * res
    gx_mat, gy_mat = jnp.meshgrid(coords, coords, indexing="ij")  # (G, G)
    pts = jnp.stack([gx_mat, gy_mat], axis=-1).reshape(-1, 2)     # (G*G, 2)

    clrs = jax.vmap(lambda p: point_to_obstacles_dist(p, scene, include_boundary=True))(pts)
    clrs = clrs.reshape(GRID_N, GRID_N)
    passable = clrs >= 0.14
    # Clearance cost penalty: steers Leader's reference corridor away from narrow wall scrapes
    cell_w = 1.0 + 2.6 * jnp.clip((0.48 - clrs) / 0.48, 0.0, 1.0)
    cell_w = jnp.where(passable, cell_w, 1e4)

    g_idx = jnp.clip(jnp.floor(goal / res).astype(jnp.int32), 0, GRID_N - 1)
    J = jnp.full((GRID_N, GRID_N), 1e5, dtype=jnp.float32).at[g_idx[0], g_idx[1]].set(0.0)

    shifts = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
              (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]

    def relax_step(_, cur_J):
        padded = jnp.pad(cur_J, 1, mode="constant", constant_values=1e5)
        best = cur_J
        for dx, dy, slen in shifts:
            nbr_J = padded[1 + dx:1 + dx + GRID_N, 1 + dy:1 + dy + GRID_N]
            cand = nbr_J + slen * res * cell_w
            best = jnp.minimum(best, cand)
        return best

    return jax.lax.fori_loop(0, 80, relax_step, J)


def extract_dual_waypoints_world(pos0: jnp.ndarray, goal: jnp.ndarray,
                                 geodesic: jnp.ndarray, area_size: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Trace steepest geodesic descent from Leader pos0 for near (~0.55m) & far (~1.30m) waypoints."""
    res = area_size / float(GRID_N)
    cur_idx = jnp.clip(jnp.floor(pos0 / res).astype(jnp.int32), 0, GRID_N - 1)
    padded = jnp.pad(geodesic, 1, mode="constant", constant_values=1e6)
    offsets = jnp.array([
        [0, 0], [-1, 0], [1, 0], [0, -1], [0, 1],
        [-1, -1], [-1, 1], [1, -1], [1, 1],
    ], dtype=jnp.int32)

    def step_grid(idx, _):
        cand_idx = idx[None, :] + offsets  # (9, 2)
        vals = padded[cand_idx[:, 0] + 1, cand_idx[:, 1] + 1]
        best_k = jnp.argmin(vals)
        nxt = jnp.clip(cand_idx[best_k], 0, GRID_N - 1)
        pt = (nxt.astype(jnp.float32) + 0.5) * res
        return nxt, pt

    _, trace_pts = jax.lax.scan(step_grid, cur_idx, None, length=12)
    d_goal = safe_norm(goal - pos0)
    wp1 = jnp.where(d_goal <= 0.60, goal, trace_pts[3])
    wp2 = jnp.where(d_goal <= 1.35, goal, trace_pts[9])
    return wp1, wp2


def compute_global_root_bottleneck(H_edge: jnp.ndarray) -> jnp.ndarray:
    """CTDE training-only 5-line (min, max) bottleneck path relaxation to Leader 0.
    H_edge: (N, N) pairwise link violation (<= 0 iff physically LoS-connected).
    Returns h_root: (N,) where h_root[i] <= 0 iff robot i has a valid multi-hop LoS path to 0!
    """
    n = H_edge.shape[0]
    h_root = H_edge[:, 0]
    for _ in range(max(n - 2, 1)):
        via_j = jnp.maximum(H_edge, h_root[None, :])
        h_root = jnp.minimum(h_root, jnp.min(via_j, axis=1))
    return h_root.at[0].set(-1.0)


class HetLosEnv:
    """Pure-JAX GPU-vectorizable environment for Het-LoS-DGPPO."""

    def __init__(self, cfg: HetEnvConfig):
        self.cfg = cfg
        self.num_agents = cfg.num_agents
        self.max_episode_steps = cfg.max_steps
        self.action_dim = 2
        self.ego_dim = EGO_DIM
        self.node_dim = NODE_DIM
        self.edge_dim = EDGE_DIM
        self.n_cost = 5 if cfg.use_root_bottleneck_head else 4
        self.e_r, self.e_v = compute_prop1_bounds(cfg)
        self.d_cont = float(cfg.v_max * cfg.dt + 0.5 * cfg.a_max * (cfg.dt ** 2))
        self.r_los_max_tilde = float(cfg.r_los_max - 2.0 * self.d_cont)
        self.r_cut_end = float(cfg.r_sense - 2.0 * self.d_cont)

    def _sigma_cut(self, d: jnp.ndarray, r0: float, r1: float) -> jnp.ndarray:
        t = jnp.clip((d - r0) / jnp.maximum(r1 - r0, 1e-6), 0.0, 1.0)
        return 0.5 * (1.0 + jnp.cos(jnp.pi * t))

    @staticmethod
    def _rot_neg(psi: jnp.ndarray) -> jnp.ndarray:
        """Rotation matrix R(-psi) = R(psi)^T: world -> robot instantaneous body frame."""
        c, s = jnp.cos(psi), jnp.sin(psi)
        return jnp.array([[c, s], [-s, c]])

    def _true_los_and_inter_body_occlusion(self, pos: jnp.ndarray, scene: ObstacleScene):
        """Compute ground-truth pairwise distances, static obstacle clearance,
        and non-endpoint teammate cylinder occlusion clearance.
        """
        cfg = self.cfg
        n = self.num_agents
        eye = jnp.eye(n, dtype=bool)
        diff = pos[None, :, :] - pos[:, None, :]  # [i, j] = p_j - p_i
        dist_ij = safe_norm(diff + eye[:, :, None] * 1e-6, axis=-1)
        dist_ij = jnp.where(eye, 1e6, dist_ij)

        static_clr = pairwise_segment_clearance(pos, scene)  # (N, N)

        # Check if a third robot k != i, j blocks segment [p_i, p_j]
        if cfg.use_body_occlusion and n > 2:
            idx = jnp.arange(n)

            def pair_body_clr(i, j):
                seg_v = pos[j] - pos[i]
                rel_k = pos - pos[i][None, :]
                lam_k, dk = point_to_segment_projection(rel_k, seg_v)
                is_other = (idx != i) & (idx != j) & (lam_k > 0.05) & (lam_k < 0.95)
                clr_k = jnp.where(is_other, dk - cfg.car_radius * 0.85, 1e6)
                return jnp.min(clr_k)

            body_clr = jax.vmap(lambda i: jax.vmap(lambda j: pair_body_clr(i, j))(idx))(idx)
        else:
            body_clr = jnp.full((n, n), 1e6, dtype=jnp.float32)

        # Camera visibility requires in-range, clear of static walls, and not fully blocked by third robot
        vis_cam = (~eye) & (dist_ij <= cfg.r_sense) & (static_clr >= cfg.r_los_0) & (body_clr >= 0.0)
        # Physical root-LoS graph edge validity
        e_los = (~eye) & (dist_ij <= cfg.r_los_max) & (static_clr >= cfg.r_los_0)
        return diff, dist_ij, static_clr, body_clr, vis_cam, e_los

    def _lidar_body_and_dual_occlusion(self, pos: jnp.ndarray, psi: jnp.ndarray,
                                       scene: ObstacleScene, r_hat: jnp.ndarray, active_nbr: jnp.ndarray):
        """Cast 2D LiDAR in world, rotate hits into each robot's body frame F_{i,k}^{body},
        and compute dual-side (c_left, c_right, c_min, lam_star, n_occ_unit) for each tracked slot.
        """
        cfg = self.cfg
        rel_hits_w, ranges, hit_mask = lidar_scan(pos, scene, cfg.n_rays, cfg.r_lidar)

        def per_robot(psi_i, y_w, rng_i, valid_y, r_hat_i, act_i):
            R_T = self._rot_neg(psi_i)
            y_b = y_w @ R_T.T  # (N_ray, 2) in F_{i,k}^{body}!
            has_hit = jnp.any(valid_y)

            def per_slot(seg_b, is_act):
                d_link = jnp.maximum(safe_norm(seg_b), 1e-6)
                e_par = seg_b / d_link
                e_left = jnp.array([-e_par[1], e_par[0]])

                lam_all, dseg_all = point_to_segment_projection(y_b, seg_b)
                side = jnp.sum(y_b * e_left[None, :], axis=-1)  # >0 left, <=0 right

                d_valid = jnp.where(valid_y, dseg_all, 1e6)
                d_left = jnp.where(valid_y & (side > 0.0), dseg_all, 1e6)
                d_right = jnp.where(valid_y & (side <= 0.0), dseg_all, 1e6)

                b_star = jnp.argmin(d_valid)
                c_min = jnp.where(is_act & has_hit, jnp.minimum(d_valid[b_star], cfg.r_lidar), cfg.r_lidar)
                c_l = jnp.where(is_act & jnp.any(valid_y & (side > 0.0)), jnp.minimum(jnp.min(d_left), cfg.r_lidar), cfg.r_lidar)
                c_r = jnp.where(is_act & jnp.any(valid_y & (side <= 0.0)), jnp.minimum(jnp.min(d_right), cfg.r_lidar), cfg.r_lidar)
                lam_s = jnp.where(is_act & has_hit, lam_all[b_star], 0.5)

                # Unit normal pointing FROM closest obstacle point INTO the link segment!
                vec_into = lam_s * seg_b - y_b[b_star]
                n_norm = jnp.maximum(safe_norm(vec_into), 1e-6)
                n_unit = jnp.where((is_act & has_hit)[None], vec_into / n_norm, jnp.zeros((2,), dtype=jnp.float32))
                return c_min, c_l, c_r, lam_s, n_unit, d_valid

            c_min, c_l, c_r, lam_s, n_unit, d_all = jax.vmap(per_slot)(r_hat_i, act_i)
            return y_b, c_min, c_l, c_r, lam_s, n_unit, d_all

        return jax.vmap(per_robot)(psi, rel_hits_w, ranges, hit_mask, r_hat, active_nbr), (ranges, hit_mask)

    def _seg_clr_from_lidar_pts(self, y_b: jnp.ndarray, valid_y: jnp.ndarray,
                                seg_a: jnp.ndarray, seg_b: jnp.ndarray) -> jnp.ndarray:
        """Single-robot LiDAR star-polygon clearance check for segment [seg_a, seg_b] (W3 check)."""
        _, dseg = point_to_segment_projection(y_b - seg_a[None, :], seg_b - seg_a)
        d_masked = jnp.where(valid_y, dseg, self.cfg.r_lidar)
        return jnp.min(d_masked)

    def _observer_and_topology_step(self, state: HetEnvState, key: jnp.ndarray):
        """Run Proposition 1 body-frame observer + Theorem 1 hysteretic Exclusive-RWPC + R2-Leaf."""
        cfg = self.cfg
        n = self.num_agents
        dt = cfg.dt
        eye = jnp.eye(n, dtype=bool)
        idx_all = jnp.arange(n)

        diff_w, dist_true, static_clr, _, vis_cam, e_los = self._true_los_and_inter_body_occlusion(state.pos, state.scene)

        # 1. Noisy body-frame camera position measurements y_{ij,k} in F_{i,k}^{body}
        k_ang, k_rad = jr.split(key)
        ang_n = jr.uniform(k_ang, (n, n), minval=0.0, maxval=2.0 * jnp.pi)
        rad_n = cfg.w_p_max * jnp.sqrt(jr.uniform(k_rad, (n, n), minval=0.0, maxval=1.0))
        noise_b = jnp.stack([rad_n * jnp.cos(ang_n), rad_n * jnp.sin(ang_n)], axis=-1)

        def to_body_all(psi_i, diff_i):
            R_T = self._rot_neg(psi_i)
            return diff_i @ R_T.T

        r_true_b = jax.vmap(to_body_all)(state.psi, diff_w)  # (N, N, 2)
        y_meas_b = r_true_b + noise_b

        # 2. Proposition 1 Instantaneous Body-Frame Observer Update (with single-step gyro rotation!)
        def obs_per_robot(dpsi_i, u_prev_i, r_h_i, v_h_i, was_v_i, coast_i, y_i, vis_i):
            R_dpsi = self._rot_neg(dpsi_i)  # R(-dpsi_meas)
            r_pred = (r_h_i + v_h_i * dt - 0.5 * u_prev_i[None, :] * (dt ** 2)) @ R_dpsi.T
            v_pred = (v_h_i - u_prev_i[None, :] * dt) @ R_dpsi.T

            innov = y_i - r_pred
            r_upd = jnp.where(was_v_i[:, None], r_pred + cfg.obs_alpha * innov, y_i)
            v_upd = jnp.where(was_v_i[:, None], v_pred + (cfg.obs_beta / dt) * innov,
                              jnp.where((coast_i > 0)[:, None] & (coast_i <= 10)[:, None],
                                        0.5 * v_pred + 0.5 * (innov / dt), 0.0))

            r_nxt = jnp.where(vis_i[:, None], r_upd, r_pred)
            v_nxt = jnp.where(vis_i[:, None], v_upd, 0.88 * v_pred)
            coast_nxt = jnp.where(vis_i, 0, jnp.minimum(coast_i + 1, 100))
            return r_nxt, v_nxt, vis_i, coast_nxt

        r_hat, v_hat, vis_now, coast_steps = jax.vmap(obs_per_robot)(
            state.dpsi_meas, state.u_prev_body, state.r_hat, state.v_hat,
            state.was_vis, state.coast_steps, y_meas_b, vis_cam
        )
        active_track = (~eye) & (vis_now | (coast_steps <= 10))

        # 3. Body-frame LiDAR & dual-side link occlusion geometry
        (y_lidar_b, c_min, c_left, c_right, lam_star, n_occ, dseg_all), (ranges, hit_mask) = (
            self._lidar_body_and_dual_occlusion(state.pos, state.psi, state.scene, r_hat, active_track)
        )
        d_hat = safe_norm(r_hat + eye[:, :, None] * 1e-6, axis=-1)
        d_hat = jnp.where(eye, 1e6, d_hat)

        # 4. Theorem 1 Zero-Communication Hysteretic Exclusive-RWPC + R2-Leaf Automaton
        e_post = float((1.0 - cfg.obs_alpha) * self.e_r + cfg.obs_alpha * cfg.w_p_max)
        if cfg.use_exclusive_rwpc:
            # Pairwise triangle clearance matrix from observer i's LiDAR: clr_tri[i, v, u] = clr([r_hat[i,v], r_hat[i,u]])
            def robot_tri_clr(y_b_i, hit_i, rh_i):
                return jax.vmap(
                    lambda rv: jax.vmap(lambda ru: self._seg_clr_from_lidar_pts(y_b_i, hit_i, rv, ru))(rh_i)
                )(rh_i)

            tri_clr = jax.vmap(robot_tri_clr)(y_lidar_b, hit_mask, r_hat)  # (N, N, N)

            # Local third-body occlusion check on witness-parent segment [r_hat[i,v], r_hat[i,u]]
            def robot_tri_body_clear(rh_i, act_i):
                def pair_bc(v, u):
                    seg = rh_i[u] - rh_i[v]
                    rel_k = rh_i - rh_i[v][None, :]
                    lam_k, dk = point_to_segment_projection(rel_k, seg)
                    is_third = act_i & (idx_all != v) & (idx_all != u) & (lam_k > 0.04) & (lam_k < 0.96)
                    min_b = jnp.min(jnp.where(is_third, dk, 1e6))
                    return min_b >= (cfg.car_radius * 0.85 + 2.5 * e_post)

                return jax.vmap(lambda v: jax.vmap(lambda u: pair_bc(v, u))(idx_all))(idx_all)

            tri_body_ok = jax.vmap(robot_tri_body_clear)(r_hat, active_track)  # (N, N, N) bool

            # --- Follower parent pointer update (i = 1..N-1) ---
            d_i0 = d_hat[:, 0]
            c_i0 = c_min[:, 0]
            cond_R1 = (idx_all > 0) & vis_now[:, 0] & (d_i0 <= cfg.r_cap) & (c_i0 >= cfg.r_cap_los)

            pi_prev = state.pi_parent
            is_leaf = ~jnp.any(state.may_depend & (~eye), axis=-1)
            d_ip = d_hat[idx_all, pi_prev]
            c_ip = c_min[idx_all, pi_prev]
            p_vis = vis_now[idx_all, pi_prev]

            # Strict R2-Leaf: ONLY leaves (robots with zero active escorts) may peel to another follower!
            need_peel = (idx_all > 0) & (~cond_R1) & is_leaf & p_vis & (
                (d_ip >= cfg.r_peel) | (c_ip <= cfg.r_peel_los)
            )

            # Candidate witness v in {1..N-1} relative to current visible parent p = pi_prev[i]
            r_ip = r_hat[idx_all, pi_prev]  # (N, 2)
            d_vp = safe_norm(r_ip[:, None, :] - r_hat, axis=-1)  # (N, N)
            c_vp = tri_clr[idx_all[:, None], idx_all[None, :], pi_prev[:, None]]  # (N, N)
            b_vp = tri_body_ok[idx_all[:, None], idx_all[None, :], pi_prev[:, None]]  # (N, N)

            is_cand_v = (idx_all[None, :] > 0) & (~eye) & (idx_all[None, :] != pi_prev[:, None])
            cond_W1 = is_cand_v & vis_now & (d_hat <= cfg.r_des) & (c_min >= cfg.r_cap_los)
            # Witness v must sit strictly inside p's inner R1 ball (so v itself NEVER triggers need_peel!)
            cond_W2 = d_vp <= (cfg.r_cap - 2.2 * e_post)
            cond_W3 = (c_vp >= (cfg.r_cap_los + 1.8 * e_post + cfg.delta_ray)) & b_vp
            valid_w = cond_W1 & cond_W2 & cond_W3
            has_w = jnp.any(valid_w, axis=-1)
            v_star = jnp.argmin(jnp.where(valid_w, d_hat, 1e6), axis=-1)

            # Cycle-free parent coasting expiry (coast_steps > 5, strictly < may_depend's 7-step latch!):
            # Only re-anchors to Leader 0 or a directly root-verified witness (whose pi_next == 0)!
            parent_expired = (idx_all > 0) & (coast_steps[idx_all, pi_prev] > 5)
            d_v0_all = safe_norm(r_hat[:, 0:1, :] - r_hat, axis=-1)
            c_v0_all = tri_clr[:, :, 0]
            b_v0_all = tri_body_ok[:, :, 0]
            root_verified_w = (
                (idx_all[None, :] > 0) & (~eye) & vis_now[:, 0:1] & vis_now
                & (d_hat <= cfg.r_des) & (c_min >= cfg.r_cap_los)
                & (d_v0_all <= cfg.r_cap - 2.2 * e_post)
                & (c_v0_all >= cfg.r_cap_los + 1.8 * e_post + cfg.delta_ray)
                & b_v0_all
            )
            has_root_w = jnp.any(root_verified_w, axis=-1)
            root_w_star = jnp.argmin(jnp.where(root_verified_w, d_hat, 1e6), axis=-1)
            emerg_target = jnp.where(vis_now[:, 0], 0, jnp.where(has_root_w, root_w_star, 0))

            pi_next = jnp.where(
                cond_R1, 0,
                jnp.where(need_peel & has_w, v_star,
                          jnp.where(parent_expired, emerg_target, pi_prev))
            )
            pi_next = pi_next.at[0].set(0)

            # --- Follower hysteretic exclusive escort set G_{u,k} (u = 1..N-1) ---
            p_now = pi_next
            d_up = d_hat[idx_all, p_now]
            c_up = c_min[idx_all, p_now]
            u_near_p = vis_now[idx_all, p_now] & (d_up <= cfg.r_cap + 2.5 * e_post) & (c_up >= cfg.r_cap_los - 2.0 * e_post)

            r_up = r_hat[idx_all, p_now]
            d_jp = safe_norm(r_up[:, None, :] - r_hat, axis=-1)
            c_jp = tri_clr[idx_all[:, None], idx_all[None, :], p_now[:, None]]
            # Guaranteed superset of valid_w[j, u] under both distance stretch AND corner occlusion!
            peel_trigger_j = (
                ((d_jp >= cfg.r_peel - 2.5 * e_post) & (d_jp > d_up[:, None] - 0.04))
                | (c_jp <= cfg.r_peel_los + 2.5 * e_post + cfg.delta_ray)
            )
            j_in_peel = (
                u_near_p[:, None]
                & vis_now
                & (idx_all[None, :] > 0)
                & (~eye)
                & (idx_all[None, :] != p_now[:, None])
                & peel_trigger_j
                & (d_hat <= cfg.r_des + 2.5 * e_post)
                & (c_min >= cfg.r_cap_los - 2.0 * e_post)
            )

            d_j0_from_u = safe_norm(r_hat[:, 0:1, :] - r_hat, axis=-1)
            c_j0_from_u = tri_clr[:, :, 0]
            b_j0_from_u = tri_body_ok[:, :, 0]
            j_recap = (
                vis_now[:, 0:1] & vis_now & b_j0_from_u
                & (d_j0_from_u <= cfg.r_cap - 2.5 * e_post)
                & (c_j0_from_u >= cfg.r_cap_los + 1.8 * e_post + cfg.delta_ray)
            )

            # Exclusive intermediate bridge check: does visible follower w bridge (u, j)?
            d_wj = safe_norm(r_hat[:, :, None, :] - r_hat[:, None, :, :], axis=-1)  # (N_u, N_j, N_w)
            valid_bridge_w = (
                vis_now[:, None, :]
                & (idx_all[None, None, :] > 0)
                & (idx_all[None, None, :] != idx_all[:, None, None])
                & (idx_all[None, None, :] != idx_all[None, :, None])
                & (idx_all[None, None, :] != p_now[:, None, None])
                & (d_wj < d_hat[:, :, None] - 3.5 * e_post)
                & (d_hat[:, None, :] <= cfg.r_cap - 2.2 * e_post)
                & (c_min[:, None, :] >= cfg.r_cap_los + 1.8 * e_post + cfg.delta_ray)
                & (jnp.swapaxes(tri_clr, 1, 2) >= cfg.r_cap_los)
            )
            closer_bridge = jnp.any(valid_bridge_w, axis=-1)  # (N_u, N_j)

            # Hold latch for coast_steps <= 7 (strictly > parent_expired's 5 steps -> zero premature leaf release!)
            f_may_dep = (state.may_depend | (j_in_peel & (~closer_bridge))) & (~j_recap) & (~closer_bridge)
            f_may_dep = f_may_dep & (coast_steps <= 7) & (~eye) & (idx_all[None, :] > 0) & (idx_all[None, :] != p_now[:, None])

            # --- Leader 0 hysteretic escort set G_{0,k} (Blind Spot 1 fix!) ---
            d_0j = d_hat[0]   # (N,)
            c_0j = c_min[0]   # (N,)
            vis_0 = vis_now[0] & (idx_all > 0)
            recap_0 = vis_0 & (d_0j <= cfg.r_cap + 2.0 * e_post) & (c_0j >= cfg.r_cap_los - 2.0 * e_post)
            peel_conf_0 = (d_0j >= cfg.r_peel + 1.5 * e_post) | (c_0j <= cfg.r_peel_los - 1.5 * e_post)

            d_jv_0 = safe_norm(r_hat[0, :, None, :] - r_hat[0, None, :, :], axis=-1)  # (N_j, N_v)
            bridge_0 = (
                vis_0[None, :]
                & (idx_all[:, None] != idx_all[None, :])
                & (d_0j[None, :] <= cfg.r_cap - 2.2 * e_post)
                & (c_0j[None, :] >= cfg.r_cap_los + 1.5 * e_post)
                & (d_jv_0 <= cfg.r_des)
                & (tri_clr[0].T >= cfg.r_cap_los)
            )
            has_bridge_0 = jnp.any(bridge_0, axis=-1)
            dep_0 = (state.may_depend[0] | recap_0) & (~(peel_conf_0 & has_bridge_0))
            dep_0 = dep_0 & (coast_steps[0] <= 7) & (idx_all > 0)
            any_vis_0 = jnp.any(vis_0)
            closest_0 = jnp.argmin(jnp.where(vis_0, d_0j, 1e6))
            dep_0 = jnp.where((~jnp.any(dep_0)) & any_vis_0, dep_0.at[closest_0].set(True), dep_0)

            may_depend_next = f_may_dep.at[0].set(dep_0)
        else:
            # Ablation w/o Exclusive-RWPC: fallback greedy parent & visible escort
            pi_next = jnp.argmin(jnp.where(vis_now & (~eye), d_hat, 1e6), axis=-1).at[0].set(0)
            may_depend_next = jnp.zeros((n, n), dtype=bool).at[0].set(vis_now[0] & (idx_all > 0))

        parent_mask = (idx_all[:, None] > 0) & (idx_all[None, :] == pi_next[:, None])
        escort_mask = may_depend_next & active_track
        prot_mask = parent_mask | escort_mask

        # Update body-frame upstream velocity memory trace (short-horizon temporal flow cue for followers!)
        def upd_flow(i, dpsi_i, old_tr, v_self_w, psi_i, p_idx):
            R_T = self._rot_neg(psi_i)
            v_self_b = R_T @ v_self_w
            R_dpsi = self._rot_neg(dpsi_i)
            rot_old = R_dpsi @ old_tr
            v_parent_abs = jnp.where(i > 0, v_self_b + v_hat[i, p_idx], v_self_b)
            return 0.65 * rot_old + 0.35 * v_parent_abs

        flow_next = jax.vmap(upd_flow)(idx_all, state.dpsi_meas, state.flow_trace, state.vel, state.psi, pi_next)

        # 5. Five dimensionless DGCBF constraint heads h_i^{(1:5)}
        # Head 1: static obstacle avoidance (shrink by continuous-time bound)
        d_obs = jnp.min(jnp.where(hit_mask, ranges, cfg.r_lidar), axis=-1)
        r_obs_thr = cfg.car_radius + cfg.delta_obs
        h1 = (r_obs_thr - d_obs) / r_obs_thr

        # Head 2: inter-robot collision avoidance (shrink by 2*e_post visible observation bound)
        d_col = jnp.min(jnp.where(vis_now, jnp.maximum(d_hat - 2.0 * e_post, 0.0), cfg.r_sense), axis=-1)
        r_col_thr = 2.0 * cfg.car_radius + cfg.delta_col
        h2 = (r_col_thr - d_col) / r_col_thr

        # Head 3: dynamic protected-link range barrier (Proposition 1 + Theorem 2 shrunk cap)
        r_rng_cap = self.r_los_max_tilde - e_post
        d_prot = jnp.where(active_track, d_hat, cfg.r_sense)
        has_prot = jnp.any(prot_mask, axis=-1)
        h3 = jnp.where(has_prot, jnp.max(jnp.where(prot_mask, (d_prot - r_rng_cap) / r_rng_cap, -1.0), axis=-1), -1.0)

        # Head 4: dynamic protected-link LiDAR occlusion barrier (uses active_track static LiDAR clearance)
        r_occ_cap = cfg.r_los_thr + e_post + cfg.delta_ray
        c_prot = jnp.where(active_track, c_min, jnp.where(prot_mask, 0.0, cfg.r_lidar))
        h4 = jnp.where(has_prot, jnp.max(jnp.where(prot_mask, (r_occ_cap - c_prot) / r_occ_cap, -1.0), axis=-1), -1.0)

        # Head 5 (CTDE Privileged Global Root-Connectivity Min-Max Bottleneck!)
        h_edge_true = jnp.maximum(
            (dist_true - self.r_los_max_tilde) / self.r_los_max_tilde,
            (cfg.r_los_thr - static_clr) / cfg.r_los_thr,
        )
        h_edge_true = jnp.where(eye, -1.0, h_edge_true)
        h5_root = compute_global_root_bottleneck(h_edge_true)

        all_5 = jnp.clip(jnp.stack([h1, h2, h3, h4, h5_root], axis=-1), -1.5, 1.5)
        heads = all_5[:, :self.n_cost]

        return dict(
            r_hat=r_hat, v_hat=v_hat, d_hat=d_hat, vis_now=vis_now,
            coast_steps=coast_steps, active_track=active_track,
            pi_next=pi_next, may_depend_next=may_depend_next,
            parent_mask=parent_mask, escort_mask=escort_mask, prot_mask=prot_mask,
            flow_next=flow_next, y_lidar_b=y_lidar_b, ranges=ranges, hit_mask=hit_mask,
            c_min=c_min, c_left=c_left, c_right=c_right, lam_star=lam_star, n_occ=n_occ,
            dseg_all=dseg_all, dist_true=dist_true, static_clr=static_clr, e_los=e_los,
            heads=heads, h5_root=h5_root,
        )

    def build_obs_graph(self, state: HetEnvState, sq: dict) -> HetObsGraph:
        """Build strictly anonymous, body-frame local star graph HetObsGraph for each robot i."""
        cfg = self.cfg
        n = self.num_agents
        idx_all = jnp.arange(n)

        # Leader 0's dual lookahead waypoints in Leader 0's body frame (ZERO for followers!)
        wp1_w, wp2_w = extract_dual_waypoints_world(state.pos[0], state.goal, state.geodesic, state.scene.area_size)
        R0_T = self._rot_neg(state.psi[0])
        wp1_b0 = R0_T @ (wp1_w - state.pos[0])
        wp2_b0 = R0_T @ (wp2_w - state.pos[0])

        def build_single(i, pos_i, vel_i, psi_i, flow_i, r_h, v_h, d_h, vis_i, coast_i, act_i,
                         par_m, esc_m, prot_m, c_l, c_r, lam_i, nocc_i, y_lid, rng_lid, hit_lid, dseg_i):
            R_T = self._rot_neg(psi_i)
            v_b = R_T @ vel_i
            is_lead_self = (i == 0)
            has_esc = jnp.any(esc_m).astype(jnp.float32)
            sees_lead = jnp.where(is_lead_self, 1.0, vis_i[0].astype(jnp.float32))

            wp1_i = jnp.where(is_lead_self, wp1_b0, jnp.zeros((2,), dtype=jnp.float32))
            wp2_i = jnp.where(is_lead_self, wp2_b0, jnp.zeros((2,), dtype=jnp.float32))
            d_wp1 = safe_norm(wp1_i)
            d_wp2 = safe_norm(wp2_i)

            # Ego feature (8-D): Leader gets [v_b(2), wp1(2), wp2(2), has_esc, 1.0];
            #                    Follower gets [v_b(2), flow_trace(2), 0, 0, has_esc, sees_lead] (ZERO goal!)
            ego_feat = jnp.where(
                is_lead_self,
                jnp.array([v_b[0], v_b[1], wp1_i[0], wp1_i[1], wp2_i[0], wp2_i[1], has_esc, 1.0]),
                jnp.array([v_b[0], v_b[1], flow_i[0], flow_i[1], 0.0, 0.0, has_esc, sees_lead]),
            )

            # Token 0: Ego
            ego_node = jnp.array([0.0, 0.0, v_b[0], v_b[1], 1.0, 0.0, 0.0, 0.0, 0.0, has_esc, sees_lead])
            ego_edge = jnp.zeros((EDGE_DIM,), dtype=jnp.float32)
            ego_gate = jnp.asarray(1.0, dtype=jnp.float32)

            # Tokens 1 & 2: Near/Far Waypoint tokens (ACTIVE ONLY FOR LEADER 0! Gate = 0.0 for all followers!)
            wp1_node = jnp.array([wp1_i[0], wp1_i[1], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            wp2_node = jnp.array([wp2_i[0], wp2_i[1], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            wp1_edge = jnp.array([wp1_i[0], wp1_i[1], -v_b[0], -v_b[1], d_wp1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            wp2_edge = jnp.array([wp2_i[0], wp2_i[1], -v_b[0], -v_b[1], d_wp2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            wp_gate = jnp.where(is_lead_self, 1.0, 0.0).astype(jnp.float32)

            # Tokens 3 .. 3+MAX_NBR_SLOTS-1: Anonymous Neighbor Slots sorted strictly by role & estimated distance!
            is_self = (idx_all == i)
            is_j_leader = (idx_all == 0)
            is_key = act_i & (is_j_leader | par_m | esc_m)
            # Sort key edges first (by d_h), then other active neighbors (by d_h), never using true index!
            prio = jnp.where(is_self, 1e9,
                             jnp.where(is_key, -100.0 + d_h,
                                       jnp.where(act_i, d_h, 1e6 + d_h)))
            order = jnp.argsort(prio)
            s_ids = jnp.arange(MAX_NBR_SLOTS)
            valid_s = s_ids < (n - 1)
            j_idx = order[jnp.minimum(s_ids, jnp.maximum(n - 2, 0))]

            s_act = valid_s & act_i[j_idx]
            s_vis = valid_s & vis_i[j_idx]
            s_coast = s_act & (~s_vis)
            s_lead = (s_act & (j_idx == 0)).astype(jnp.float32)
            s_par = (s_act & par_m[j_idx]).astype(jnp.float32)
            s_esc = (s_act & esc_m[j_idx]).astype(jnp.float32)
            s_key = jnp.maximum(s_lead, jnp.maximum(s_par, s_esc))

            rh_s = jnp.where(s_act[:, None], r_h[j_idx], 0.0)
            vh_s = jnp.where(s_act[:, None], v_h[j_idx], 0.0)
            vabs_s = jnp.where(s_act[:, None], v_b[None, :] + v_h[j_idx], 0.0)
            dh_s = jnp.where(s_act, d_h[j_idx], 0.0)
            cl_s = jnp.where(s_vis, c_l[j_idx], 0.0)
            cr_s = jnp.where(s_vis, c_r[j_idx], 0.0)
            lam_s = jnp.where(s_vis, lam_i[j_idx], 0.0)
            nocc_s = jnp.where(s_vis[:, None], nocc_i[j_idx], 0.0)

            cut_s = self._sigma_cut(dh_s, cfg.r_cut_0, self.r_cut_end)
            nbr_gate = jnp.where(s_act, s_key + (1.0 - s_key) * cut_s, 0.0)

            nbr_nodes = jnp.concatenate([
                rh_s, vabs_s,
                jnp.zeros((MAX_NBR_SLOTS, 2), dtype=jnp.float32),
                s_act[:, None].astype(jnp.float32),
                jnp.zeros((MAX_NBR_SLOTS, 1), dtype=jnp.float32),
                s_coast[:, None].astype(jnp.float32),
                s_lead[:, None],
                (s_par + s_esc)[:, None],
            ], axis=-1)  # (MAX_NBR_SLOTS, 11)

            nbr_edges = jnp.concatenate([
                rh_s, vh_s, dh_s[:, None],
                s_lead[:, None], s_par[:, None], s_esc[:, None],
                cl_s[:, None], cr_s[:, None], lam_s[:, None], nocc_s,
            ], axis=-1)  # (MAX_NBR_SLOTS, 13)

            # LiDAR Obstacle Tokens: 8 closest to robot + 2 closest to each active protected link!
            ego_rank = jnp.argsort(jnp.where(hit_lid, rng_lid, 1e6))
            k_ego_m = jnp.zeros((cfg.n_rays,), dtype=bool).at[ego_rank[:cfg.k_ego_rays]].set(True) & hit_lid
            obs_prot = prot_m & vis_i & (~is_self)

            def prot_rays(dseg_j, on_j):
                r_id = jnp.argsort(dseg_j)[:2]
                return jnp.zeros((cfg.n_rays,), dtype=bool).at[r_id].set(True) & hit_lid & on_j

            seg_m = jax.vmap(prot_rays)(dseg_i, obs_prot)
            union_m = k_ego_m | jnp.any(seg_m, axis=0)
            ray_ord = jnp.argsort(jnp.where(union_m, rng_lid, 1e6 + rng_lid))[:MAX_LIDAR_SLOTS]
            sel_v = union_m[ray_ord]
            y_sel = jnp.where(sel_v[:, None], y_lid[ray_ord], 0.0)
            r_sel = jnp.where(sel_v, rng_lid[ray_ord], cfg.r_lidar)
            lid_gate = jnp.where(sel_v, self._sigma_cut(r_sel, cfg.r_lidar - 2.0 * self.d_cont, cfg.r_lidar), 0.0)

            lid_nodes = jnp.concatenate([
                y_sel, jnp.zeros((MAX_LIDAR_SLOTS, 5), dtype=jnp.float32),
                sel_v[:, None].astype(jnp.float32), jnp.zeros((MAX_LIDAR_SLOTS, 3), dtype=jnp.float32),
            ], axis=-1)  # (MAX_LIDAR_SLOTS, 11)

            v_neg = jnp.broadcast_to(-v_b, (MAX_LIDAR_SLOTS, 2))
            lid_edges = jnp.concatenate([
                y_sel, jnp.where(sel_v[:, None], v_neg, 0.0),
                jnp.where(sel_v, r_sel, 0.0)[:, None],
                jnp.zeros((MAX_LIDAR_SLOTS, 8), dtype=jnp.float32),
            ], axis=-1)  # (MAX_LIDAR_SLOTS, 13)

            nodes = jnp.concatenate([ego_node[None], wp1_node[None], wp2_node[None], nbr_nodes, lid_nodes], axis=0)
            edges = jnp.concatenate([ego_edge[None], wp1_edge[None], wp2_edge[None], nbr_edges, lid_edges], axis=0)
            gates = jnp.concatenate([ego_gate[None], wp_gate[None], wp_gate[None], nbr_gate, lid_gate], axis=0)
            return ego_feat, nodes, edges, gates

        ego_f, nodes_f, edges_f, gates_f = jax.vmap(build_single)(
            idx_all, state.pos, state.vel, state.psi, sq["flow_next"],
            sq["r_hat"], sq["v_hat"], sq["d_hat"], sq["vis_now"], sq["coast_steps"], sq["active_track"],
            sq["parent_mask"], sq["escort_mask"], sq["prot_mask"],
            sq["c_left"], sq["c_right"], sq["lam_star"], sq["n_occ"],
            sq["y_lidar_b"], sq["ranges"], sq["hit_mask"], sq["dseg_all"],
        )
        res = state.scene.area_size / float(GRID_N)
        g_cells = jnp.clip(jnp.floor(state.pos / res).astype(jnp.int32), 0, GRID_N - 1)
        priv_geo = jnp.minimum(state.geodesic[g_cells[:, 0], g_cells[:, 1]], 10.0) / state.scene.area_size

        return HetObsGraph(
            ego_feat=ego_f,
            node_feat=nodes_f,
            edge_feat=edges_f,
            attn_gate=gates_f,
            agent_pos=state.pos,
            goal_pos=state.goal,
            priv_geo=priv_geo,
            env_state=state,
        )

    def _stage_cost_and_metrics(self, state: HetEnvState, action_body: jnp.ndarray):
        cfg = self.cfg
        n = self.num_agents
        pos, vel = state.pos, state.vel
        idx_all = jnp.arange(n)
        eye = jnp.eye(n, dtype=bool)

        # Geodesic cost-to-go lookup for Leader 0 + followers' chain cohesion & goal convergence
        res = state.scene.area_size / float(GRID_N)
        g_cells = jnp.clip(jnp.floor(pos / res).astype(jnp.int32), 0, GRID_N - 1)
        geo_dists = jnp.minimum(state.geodesic[g_cells[:, 0], g_cells[:, 1]], 8.0)
        eucl_goal_d = safe_norm(pos - state.goal[None, :], axis=-1)

        # Dimensionless O(1) progress & cohesion costs normalized by arena / link scale
        L_scale = state.scene.area_size
        lead_cost = (0.65 * geo_dists[0] + 0.50 * eucl_goal_d[0]) / L_scale
        # Followers task cost (CTDE): compact chain tracking without penalizing close slit passing (<0.48m)
        par_idx = state.pi_parent
        d_to_par = safe_norm(pos - pos[par_idx], axis=-1)[1:]
        chain_track_cost = jnp.mean(0.40 * d_to_par + 0.60 * jnp.square(jnp.maximum(0.0, d_to_par - 0.48))) / cfg.r_des
        follower_goal_cost = jnp.mean(jnp.maximum(0.0, geo_dists[1:] - 0.55)) / L_scale

        act_sq = jnp.mean(jnp.sum(action_body * action_body, axis=-1))
        # Per-agent goal braking: Leader brakes at goal; followers brake ONLY after catching up near goal!
        near_goal_0 = jnp.exp(-jnp.square(eucl_goal_d[0] / (1.8 * cfg.goal_radius)))
        near_goal_f = near_goal_0 * jnp.exp(-jnp.square(jnp.maximum(0.0, geo_dists[1:] - 0.55) / 0.30))
        near_w = jnp.concatenate([near_goal_0[None], near_goal_f], axis=0)
        l_brake = cfg.w_v_goal * jnp.mean(jnp.sum(vel * vel, axis=-1) * near_w)

        # True physical safety & global root-LoS connectivity evaluation
        obs_d = jax.vmap(lambda p: point_to_obstacles_dist(p, state.scene, include_boundary=True))(pos)
        obs_col = jnp.any(obs_d < cfg.car_radius)
        pair_col = jnp.any(state.dist_true < 2.0 * cfg.car_radius)
        any_col = obs_col | pair_col

        # Global root connectivity via BFS from Leader 0 over true physical LoS edges e_los
        reach = jnp.zeros((n,), dtype=bool).at[0].set(True)
        reach = jax.lax.fori_loop(0, n - 1, lambda _, s: s | jnp.any(s[:, None] & state.e_los, axis=0), reach)
        root_connected = jnp.all(reach)

        # Directed cycle check on follower parent pointers pi_parent[1..N-1]
        cur_p = par_idx
        for _ in range(n):
            cur_p = cur_p[cur_p]
        cycle_free = jnp.all(cur_p == 0)

        lead_at_goal = eucl_goal_d[0] <= cfg.goal_radius
        max_chain_d = jnp.max(d_to_par)
        team_at_goal = lead_at_goal & (max_chain_d <= cfg.team_gather_rad) & root_connected

        l_task = (
            cfg.w_lead_goal * lead_cost
            + cfg.w_team_follow * (0.55 * follower_goal_cost + 0.45 * chain_track_cost)
            + cfg.w_u * act_sq
            + l_brake
            - 0.08 * team_at_goal.astype(jnp.float32)
        )

        # Preventive LoS buffer cost on active protected edges
        if cfg.use_los_cost:
            parent_mask = (idx_all[:, None] > 0) & (idx_all[None, :] == par_idx[:, None])
            active_track = (~eye) & (state.was_vis | (state.coast_steps <= 10))
            prot_m = parent_mask | (state.may_depend & active_track)
            prot_sym = prot_m | prot_m.T
            c_sym = jnp.minimum(state.c_min_lid, state.c_min_lid.T)
            psi_d = jnp.square(jnp.maximum(0.0, (state.dist_true - cfg.r_des) / jnp.maximum(self.r_los_max_tilde - cfg.r_des, 1e-6)))
            psi_c = jnp.square(jnp.maximum(0.0, (cfg.r_buf - c_sym) / jnp.maximum(cfg.r_buf - cfg.r_los_thr, 1e-6)))
            n_edges = jnp.maximum(0.5 * jnp.sum(prot_sym.astype(jnp.float32)), 1.0)
            l_los = (0.5 * jnp.sum(jnp.where(prot_sym, cfg.w_dist * psi_d + cfg.w_occ * psi_c, 0.0))) / n_edges
        else:
            l_los = jnp.asarray(0.0, dtype=jnp.float32)

        metrics = dict(
            stage_cost=l_task + l_los,
            task_cost=l_task,
            los_cost=l_los,
            any_collision=any_col,
            los_connected=root_connected,
            cycle_free=cycle_free,
            all_at_goal=team_at_goal,
            lead_goal_dist=eucl_goal_d[0],
        )
        return l_task + l_los, metrics

    def _commit_sq(self, base_state: HetEnvState, sq: dict) -> HetEnvState:
        return base_state._replace(
            r_hat=sq["r_hat"],
            v_hat=sq["v_hat"],
            was_vis=sq["vis_now"],
            coast_steps=sq["coast_steps"],
            pi_parent=sq["pi_next"],
            may_depend=sq["may_depend_next"],
            flow_trace=sq["flow_next"],
            heads=sq["heads"],
            e_los=sq["e_los"],
            dist_true=sq["dist_true"],
            c_min_lid=sq["c_min"],
        )

    def step(self, obs_graph: HetObsGraph, action_body: jnp.ndarray, key: jnp.ndarray):
        cfg = self.cfg
        state: HetEnvState = obs_graph.env_state
        act_b = jnp.clip(action_body, -1.0, 1.0)
        u_body = cfg.a_max * act_b
        # Circular Euclidean acceleration cap ||u||_2 <= a_max (SO(2)-invariant!)
        u_norm = safe_norm(u_body, axis=-1, keepdims=True)
        u_body = u_body * jnp.minimum(1.0, cfg.a_max / jnp.maximum(u_norm, 1e-6))

        k_gyro, k_obs_nxt = jr.split(key)
        stage_cost, phys = self._stage_cost_and_metrics(state, act_b)

        # Rotate body-frame control u_body -> world-frame u_world = R(psi_i) u_body
        def to_world(psi_i, ub):
            c, s = jnp.cos(psi_i), jnp.sin(psi_i)
            return jnp.array([c * ub[0] - s * ub[1], s * ub[0] + c * ub[1]])

        u_world = jax.vmap(to_world)(state.psi, u_body)

        # 2-substep continuous-time Euler-kinematic integration with circular speed limit ||v||_2 <= v_max
        dt_sub = 0.5 * cfg.dt
        pos, vel = state.pos, state.vel
        sub_col = jnp.asarray(False)
        sub_disconn = jnp.asarray(False)
        for _ in range(2):
            pos = pos + vel * dt_sub + 0.5 * u_world * (dt_sub ** 2)
            pos = jnp.clip(pos, cfg.car_radius * 0.6, cfg.area_size - cfg.car_radius * 0.6)
            vel = vel + u_world * dt_sub
            v_n = safe_norm(vel, axis=-1, keepdims=True)
            vel = vel * jnp.minimum(1.0, cfg.v_max / jnp.maximum(v_n, 1e-6))

            od = jax.vmap(lambda p: point_to_obstacles_dist(p, state.scene, include_boundary=True))(pos)
            _, dt_ij, _, _, _, e_sub = self._true_los_and_inter_body_occlusion(pos, state.scene)
            sub_col = sub_col | jnp.any(od < cfg.car_radius) | jnp.any(dt_ij < 2.0 * cfg.car_radius)
            rch = jnp.zeros((self.num_agents,), dtype=bool).at[0].set(True)
            rch = jax.lax.fori_loop(0, self.num_agents - 1, lambda _, s: s | jnp.any(s[:, None] & e_sub, axis=0), rch)
            sub_disconn = sub_disconn | (~jnp.all(rch))

        # Body heading natural rotation + noisy single-step gyro measurement
        spds = safe_norm(vel, axis=-1)
        des_psi = jnp.arctan2(vel[:, 1], vel[:, 0])
        diff_psi = (des_psi - state.psi + jnp.pi) % (2.0 * jnp.pi) - jnp.pi
        omega_true = jnp.where(spds > 0.05, jnp.clip(2.6 * diff_psi, -1.8, 1.8), 0.0)
        dpsi_true = omega_true * cfg.dt
        next_psi = (state.psi + dpsi_true + jnp.pi) % (2.0 * jnp.pi) - jnp.pi
        gyro_noise = jr.uniform(k_gyro, (self.num_agents,), minval=-cfg.w_gyro_max, maxval=cfg.w_gyro_max) * cfg.dt

        any_col = phys["any_collision"] | sub_col
        root_ok = phys["los_connected"] & (~sub_disconn)
        ever_goal = state.ever_team_goal | phys["all_at_goal"]

        pre_next = state._replace(
            pos=pos, vel=vel, psi=next_psi,
            u_prev_body=u_body, dpsi_meas=dpsi_true + gyro_noise,
            step_count=state.step_count + 1, ever_team_goal=ever_goal,
        )
        next_sq = self._observer_and_topology_step(pre_next, k_obs_nxt)
        next_state = self._commit_sq(pre_next, next_sq)
        next_graph = self.build_obs_graph(next_state, next_sq)

        info = dict(
            stage_cost=stage_cost,
            task_cost=phys["task_cost"],
            los_cost=phys["los_cost"],
            next_active_heads=next_state.heads,
            any_collision=any_col,
            los_connected=root_ok,
            cycle_free=phys["cycle_free"],
            all_at_goal=phys["all_at_goal"],
            all_ever_reached=ever_goal,
            lead_goal_dist=phys["lead_goal_dist"],
        )
        done = next_state.step_count >= cfg.max_steps
        return next_graph, -stage_cost, state.heads, done, info

    # -------------------------------------------------------------------------
    # Scenario Generators (Fixed static shapes: MAX_CIRCLES=16, MAX_RECTS=4)
    # -------------------------------------------------------------------------
    def _init_state_from_geom(self, key: jnp.ndarray, pos: jnp.ndarray, goal: jnp.ndarray,
                              scene: ObstacleScene) -> HetObsGraph:
        n = self.num_agents
        k_psi, k_obs = jr.split(key)
        psi = jr.uniform(k_psi, (n,), minval=-jnp.pi, maxval=jnp.pi)
        geodesic = compute_geodesic_field_jax(goal, scene)

        diff_w = pos[None, :, :] - pos[:, None, :]
        r_true_b = jax.vmap(lambda p_i, d_i: d_i @ self._rot_neg(p_i).T)(psi, diff_w)
        eye = jnp.eye(n, dtype=bool)
        idx_all = jnp.arange(n)
        init_dep = jnp.zeros((n, n), dtype=bool).at[0].set(idx_all > 0)

        st_raw = HetEnvState(
            pos=pos, vel=jnp.zeros_like(pos), psi=psi, goal=goal,
            geodesic=geodesic, scene=scene,
            r_hat=r_true_b, v_hat=jnp.zeros_like(r_true_b),
            was_vis=~eye, coast_steps=jnp.zeros((n, n), dtype=jnp.int32),
            pi_parent=jnp.zeros((n,), dtype=jnp.int32),
            may_depend=init_dep, u_prev_body=jnp.zeros((n, 2), dtype=jnp.float32),
            dpsi_meas=jnp.zeros((n,), dtype=jnp.float32),
            flow_trace=jnp.zeros((n, 2), dtype=jnp.float32),
            heads=jnp.full((n, self.n_cost), -1.0, dtype=jnp.float32),
            e_los=~eye,
            dist_true=jnp.ones((n, n), dtype=jnp.float32),
            c_min_lid=jnp.full((n, n), self.cfg.r_lidar, dtype=jnp.float32),
            step_count=jnp.asarray(0, dtype=jnp.int32),
            ever_team_goal=jnp.asarray(False),
        )
        sq0 = self._observer_and_topology_step(st_raw, k_obs)
        st0 = self._commit_sq(st_raw, sq0)
        return self.build_obs_graph(st0, sq0)

    def _gen_dense_forest(self, key: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, ObstacleScene]:
        cfg = self.cfg
        L = cfg.area_size
        k1, k2, k2b, k3, k4 = jr.split(key, 5)
        ang = jr.uniform(k1, (), minval=0.0, maxval=2.0 * jnp.pi)
        dir_u = jnp.array([jnp.cos(ang), jnp.sin(ang)])
        perp_u = jnp.array([-dir_u[1], dir_u[0]])

        c_mid = jnp.array([0.5 * L, 0.5 * L])
        c_start = jnp.clip(c_mid - 0.31 * L * dir_u, 0.65, L - 0.65)
        goal = jnp.clip(c_mid + 0.34 * L * dir_u + jr.uniform(k2, (2,), minval=-0.32, maxval=0.32), 0.42, L - 0.42)

        # Non-collinear fan arc behind Leader 0 (all followers unobstructed & spacing >= 0.40 m)
        n = self.num_agents
        offs = [jnp.array([0.22, 0.0])]
        for idx in range(1, n):
            th_f = jnp.pi + ((idx - 1) - 0.5 * (n - 2)) * 0.68
            offs.append(jnp.array([0.22 + 0.46 * jnp.cos(th_f), 0.46 * jnp.sin(th_f)]))
        offs_arr = jnp.stack(offs, axis=0)
        pos = c_start[None, :] + offs_arr[:, 0:1] * dir_u[None, :] + offs_arr[:, 1:2] * perp_u[None, :]
        pos = jnp.clip(pos + jr.uniform(k2b, (n, 2), minval=-0.025, maxval=0.025), 0.30, L - 0.30)

        # Rejection-scan 13 non-overlapping pillars (gap >= 0.52 m) clearing start & goal
        pool_c = jr.uniform(k3, (64, 2), minval=0.35, maxval=L - 0.35)
        pool_r = jr.uniform(k4, (64,), minval=0.13, maxval=0.18)
        # Seed 3 centerline chicane pillars to force active weaving & symmetry breaking
        p_m0 = 0.50 * (c_start + goal)
        p_m1 = 0.66 * c_start + 0.34 * goal + 0.22 * perp_u
        p_m2 = 0.34 * c_start + 0.66 * goal - 0.22 * perp_u
        pool_c = pool_c.at[:3].set(jnp.stack([p_m0, p_m1, p_m2], axis=0))

        def acc_fn(carry, inp):
            ac, ar, av, cnt = carry
            ci, ri = inp
            ok_s = jnp.all(safe_norm(pos - ci[None, :], axis=-1) > (ri + 0.38)) & (safe_norm(c_start - ci) > (ri + 0.62))
            ok_g = safe_norm(goal - ci) > (ri + 0.42)
            ds = safe_norm(ac - ci[None, :], axis=-1)
            ok_sep = jnp.all(jnp.where(av, ds > (ar + ri + 0.52), True))
            take = ok_s & ok_g & ok_sep & (cnt < 13)
            sl = jnp.minimum(cnt, MAX_CIRCLES - 1)
            return (
                jnp.where(take, ac.at[sl].set(ci), ac),
                jnp.where(take, ar.at[sl].set(ri), ar),
                jnp.where(take, av.at[sl].set(True), av),
                cnt + take.astype(jnp.int32),
            ), None

        init_c = (
            jnp.full((MAX_CIRCLES, 2), -100.0, dtype=jnp.float32),
            jnp.zeros((MAX_CIRCLES,), dtype=jnp.float32),
            jnp.zeros((MAX_CIRCLES,), dtype=bool),
            jnp.asarray(0, dtype=jnp.int32),
        )
        (cc, cr, cv, _), _ = jax.lax.scan(acc_fn, init_c, (pool_c, pool_r))
        scene = ObstacleScene(
            circle_centers=cc, circle_radii=cr, circle_valid=cv,
            rect_centers=jnp.full((MAX_RECTS, 2), -100.0, dtype=jnp.float32),
            rect_wh=jnp.zeros((MAX_RECTS, 2), dtype=jnp.float32),
            rect_theta=jnp.zeros((MAX_RECTS,), dtype=jnp.float32),
            rect_valid=jnp.zeros((MAX_RECTS,), dtype=bool),
            area_size=jnp.asarray(L, dtype=jnp.float32),
            include_boundary_walls=True,
        )
        return pos, goal, scene

    def _gen_double_bend(self, key: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, ObstacleScene]:
        cfg = self.cfg
        L = cfg.area_size
        k1, k2, k3, k4 = jr.split(key, 4)
        flip_x = jr.bernoulli(k1, 0.5)
        flip_y = jr.bernoulli(k2, 0.5)

        # Overlapping S-corridor baffles inside [0, 4]^2
        b1_c = jnp.array([1.35, 1.42])
        b1_wh = jnp.array([2.70, 0.24])
        b2_c = jnp.array([2.65, 2.58])
        b2_wh = jnp.array([2.70, 0.24])

        # Non-collinear fan inside R_cap = 0.96 m of Leader 0 in lower corridor (zero initial body occlusion!)
        base_pos = jnp.array([
            [1.68, 0.68],
            [1.24, 0.46],
            [1.18, 0.88],
            [0.88, 0.66],
        ], dtype=jnp.float32)[:self.num_agents]
        base_goal = jnp.array([0.85, 3.38], dtype=jnp.float32) + jr.uniform(k3, (2,), minval=-0.18, maxval=0.18)

        def mir(p):
            px = jnp.where(flip_x, L - p[..., 0], p[..., 0])
            py = jnp.where(flip_y, L - p[..., 1], p[..., 1])
            return jnp.stack([px, py], axis=-1)

        pos = mir(base_pos) + jr.uniform(k4, (self.num_agents, 2), minval=-0.03, maxval=0.03)
        goal = mir(base_goal)
        rc = jnp.full((MAX_RECTS, 2), -100.0, dtype=jnp.float32).at[0].set(mir(b1_c)).at[1].set(mir(b2_c))
        rw = jnp.zeros((MAX_RECTS, 2), dtype=jnp.float32).at[0].set(b1_wh).at[1].set(b2_wh)
        rv = jnp.zeros((MAX_RECTS,), dtype=bool).at[0].set(True).at[1].set(True)
        # Rounded tip caps on both baffle tips (Proposition-compliant curvature rho_min!)
        t1 = mir(jnp.array([2.70, 1.42]))
        t2 = mir(jnp.array([1.30, 2.58]))
        cc = jnp.full((MAX_CIRCLES, 2), -100.0, dtype=jnp.float32).at[0].set(t1).at[1].set(t2)
        cr = jnp.zeros((MAX_CIRCLES,), dtype=jnp.float32).at[0].set(0.125).at[1].set(0.125)
        cv = jnp.zeros((MAX_CIRCLES,), dtype=bool).at[0].set(True).at[1].set(True)

        scene = ObstacleScene(
            circle_centers=cc, circle_radii=cr, circle_valid=cv,
            rect_centers=rc, rect_wh=rw, rect_theta=jnp.zeros((MAX_RECTS,), dtype=jnp.float32),
            rect_valid=rv, area_size=jnp.asarray(L, dtype=jnp.float32), include_boundary_walls=True,
        )
        return pos, goal, scene

    def _gen_culdesac_t(self, key: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, ObstacleScene]:
        """Blind T-Junction / U-shaped Cul-de-Sac blocking direct start-to-goal line."""
        cfg = self.cfg
        L = cfg.area_size
        k1, k2, k3 = jr.split(key, 3)
        go_left = jr.bernoulli(k1, 0.5)

        # Stem walls + central T-blocker creating a deep pocket trap if going straight
        rc = jnp.full((MAX_RECTS, 2), -100.0, dtype=jnp.float32)
        rw = jnp.zeros((MAX_RECTS, 2), dtype=jnp.float32)
        rc = rc.at[0].set(jnp.array([0.72, 1.55])).at[1].set(jnp.array([3.28, 1.55])).at[2].set(jnp.array([2.00, 2.78]))
        rw = rw.at[0].set(jnp.array([1.44, 0.24])).at[1].set(jnp.array([1.44, 0.24])).at[2].set(jnp.array([1.84, 0.24]))
        rv = jnp.array([True, True, True, False])

        # Smooth rounded tip caps on all 4 baffle corners (stem tips + T-blocker tips)
        cc = jnp.full((MAX_CIRCLES, 2), -100.0, dtype=jnp.float32)
        cr = jnp.zeros((MAX_CIRCLES,), dtype=jnp.float32)
        cc = cc.at[0].set(jnp.array([1.08, 2.78])).at[1].set(jnp.array([2.92, 2.78]))
        cc = cc.at[2].set(jnp.array([1.44, 1.55])).at[3].set(jnp.array([2.56, 1.55]))
        cr = cr.at[:4].set(0.125)
        cv = jnp.zeros((MAX_CIRCLES,), dtype=bool).at[:4].set(True)

        pos = jnp.array([
            [2.00, 1.05],
            [1.64, 0.72],
            [2.36, 0.72],
            [2.00, 0.52],
        ], dtype=jnp.float32)[:self.num_agents] + jr.uniform(k2, (self.num_agents, 2), minval=-0.025, maxval=0.025)
        gx = jnp.where(go_left, 1.45, 2.55)
        goal = jnp.array([gx, 3.48], dtype=jnp.float32) + jr.uniform(k3, (2,), minval=-0.12, maxval=0.12)

        scene = ObstacleScene(
            circle_centers=cc, circle_radii=cr, circle_valid=cv,
            rect_centers=rc, rect_wh=rw, rect_theta=jnp.zeros((MAX_RECTS,), dtype=jnp.float32),
            rect_valid=rv, area_size=jnp.asarray(L, dtype=jnp.float32), include_boundary_walls=True,
        )
        return pos, goal, scene

    def reset(self, key: jnp.ndarray) -> HetObsGraph:
        k_sel, k_sc, k_st = jr.split(key, 3)
        sc_name = self.cfg.scenario
        if sc_name == "DenseForest":
            pos, goal, scene = self._gen_dense_forest(k_sc)
        elif sc_name == "DoubleBend":
            pos, goal, scene = self._gen_double_bend(k_sc)
        elif sc_name == "CulDeSacT":
            pos, goal, scene = self._gen_culdesac_t(k_sc)
        else:
            # MixedCurriculum: 45% DenseForest, 35% DoubleBend, 20% CulDeSacT
            u = jr.uniform(k_sel, ())
            branch = jnp.where(u < 0.45, 0, jnp.where(u < 0.80, 1, 2))
            pos, goal, scene = jax.lax.switch(
                branch,
                [self._gen_dense_forest, self._gen_double_bend, self._gen_culdesac_t],
                k_sc,
            )
        return self._init_state_from_geom(k_st, pos, goal, scene)
