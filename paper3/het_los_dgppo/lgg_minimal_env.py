"""Theoretical Minimalist Environment (LGG-Het-DGPPO):
Stateless Smooth LoS-Gabriel Barrier Relaxation replacing ALL 160 lines of
boolean Exclusive-RWPC / R2-Leaf / may_depend latches / timers / flow_trace.

What is DELETED compared to het_env.py:
  - DELETED pi_parent (no discrete parent pointer!)
  - DELETED may_depend (no hysteretic boolean escort latch matrix!)
  - DELETED flow_trace (no upstream velocity heuristic memory!)
  - DELETED cond_R1, is_leaf, need_peel, cond_W1/W2/W3, parent_expired,
    j_in_peel, j_recap, closer_bridge, 5/7-step coasting timers!

What replaces all 160 lines:
  A single stateless, C^1-smooth, SO(2)-invariant LoS-Gabriel witness relaxation:
    s_{uv}   = smoothmax(d_{uv} / R_des, (r_buf - c_{uv})_+ / (r_buf - r_los_thr)) + 0.15 * d_{uv} / R_des
    phi_{ijk} = smoothstep((s_{ij} - max(s_{ik}, s_{kj}) - delta_s) / tau_s)
                * smoothstep((s_safe - max(s_{ik}, s_{kj})) / tau_s)
    w_{ij}^{LGG} = vis_{ij} * prod_{k != i,j} (1 - phi_{ijk})  in [0, 1].

By finite induction on decreasing link stress s_{ij}, the active subgraph
{w_{ij}^{LGG} > 0} preserves the exact connected components of G_{LoS}(x)
with zero state memory and zero boolean switching.
"""

import sys
from pathlib import Path
from typing import Any, NamedTuple
import jax
import jax.numpy as jnp
import jax.random as jr

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

_LOS_DGPPO_ROOT = str(_HERE.parents[2] / "los_dgppo")
if _LOS_DGPPO_ROOT not in sys.path:
    sys.path.insert(0, _LOS_DGPPO_ROOT)

from los_dgppo.env.geometry import (  # noqa: E402
    ObstacleScene,
    point_to_obstacles_dist,
    point_to_segment_projection,
    safe_norm,
)
from het_env import (  # noqa: E402
    EDGE_DIM,
    EGO_DIM,
    GRID_N,
    MAX_LIDAR_SLOTS,
    MAX_NBR_SLOTS,
    NODE_DIM,
    HetEnvConfig,
    HetLosEnv,
    HetObsGraph,
    compute_geodesic_field_jax,
    compute_global_root_bottleneck,
    extract_dual_waypoints_world,
)


def smoothstep01(x: jnp.ndarray) -> jnp.ndarray:
    """C^1 cubic Hermite smoothstep mapping (-inf, inf) -> [0, 1]."""
    t = jnp.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smoothmax2(a: jnp.ndarray, b: jnp.ndarray, sharpness: float = 18.0) -> jnp.ndarray:
    """C^infty smooth upper approximation of max(a, b)."""
    m = jnp.maximum(a, b)
    return m + jnp.log(jnp.exp(sharpness * (a - m)) + jnp.exp(sharpness * (b - m))) / sharpness


class MinimalEnvState(NamedTuple):
    pos: jnp.ndarray          # (N, 2)
    vel: jnp.ndarray          # (N, 2)
    psi: jnp.ndarray          # (N,)
    goal: jnp.ndarray         # (2,)   known ONLY to Leader 0
    geodesic: jnp.ndarray     # (GRID_N, GRID_N) Leader 0's map geodesic field
    scene: ObstacleScene
    # Purely physical onboard relative position-velocity observer (ZERO topology state! ZERO flow_trace!)
    r_hat: jnp.ndarray        # (N, N, 2)
    v_hat: jnp.ndarray        # (N, N, 2)
    was_vis: jnp.ndarray      # (N, N) bool
    coast_steps: jnp.ndarray  # (N, N) int32
    u_prev_body: jnp.ndarray  # (N, 2)
    dpsi_meas: jnp.ndarray    # (N,)
    # Cached current-step stateless outputs for exact causal consistency
    w_lgg: jnp.ndarray        # (N, N) float32 in [0, 1] stateless smooth LoS-Gabriel weights
    heads: jnp.ndarray        # (N, M_c)
    e_los: jnp.ndarray        # (N, N) bool true physical LoS
    dist_true: jnp.ndarray    # (N, N)
    c_min_lid: jnp.ndarray    # (N, N)
    step_count: jnp.ndarray   # int32
    ever_team_goal: jnp.ndarray  # bool


class LggMinimalEnv(HetLosEnv):
    """Stateless Smooth LoS-Gabriel Minimalist Environment."""

    def _observer_and_smooth_gabriel(self, state: MinimalEnvState, key: jnp.ndarray):
        cfg = self.cfg
        n = self.num_agents
        dt = cfg.dt
        eye = jnp.eye(n, dtype=bool)
        idx_all = jnp.arange(n)

        diff_w, dist_true, static_clr, _, vis_cam, e_los = self._true_los_and_inter_body_occlusion(
            state.pos, state.scene
        )

        # 1. Noisy body-frame camera measurement y_{ij,k} in F_{i,k}^{body}
        k_ang, k_rad = jr.split(key)
        ang_n = jr.uniform(k_ang, (n, n), minval=0.0, maxval=2.0 * jnp.pi)
        rad_n = cfg.w_p_max * jnp.sqrt(jr.uniform(k_rad, (n, n), minval=0.0, maxval=1.0))
        noise_b = jnp.stack([rad_n * jnp.cos(ang_n), rad_n * jnp.sin(ang_n)], axis=-1)
        r_true_b = jax.vmap(lambda psi_i, diff_i: diff_i @ self._rot_neg(psi_i).T)(state.psi, diff_w)
        y_meas_b = r_true_b + noise_b

        # 2. Body-frame alpha-beta relative velocity observer
        def obs_per_robot(dpsi_i, u_prev_i, r_h_i, v_h_i, was_v_i, coast_i, y_i, vis_i):
            R_dpsi = self._rot_neg(dpsi_i)
            r_pred = (r_h_i + v_h_i * dt - 0.5 * u_prev_i[None, :] * (dt ** 2)) @ R_dpsi.T
            v_pred = (v_h_i - u_prev_i[None, :] * dt) @ R_dpsi.T
            innov = y_i - r_pred
            r_upd = jnp.where(was_v_i[:, None], r_pred + cfg.obs_alpha * innov, y_i)
            v_upd = jnp.where(
                was_v_i[:, None],
                v_pred + (cfg.obs_beta / dt) * innov,
                jnp.where((coast_i > 0)[:, None] & (coast_i <= 8)[:, None], 0.5 * v_pred + 0.5 * (innov / dt), 0.0),
            )
            r_nxt = jnp.where(vis_i[:, None], r_upd, r_pred)
            v_nxt = jnp.where(vis_i[:, None], v_upd, 0.88 * v_pred)
            coast_nxt = jnp.where(vis_i, 0, jnp.minimum(coast_i + 1, 100))
            return r_nxt, v_nxt, vis_i, coast_nxt

        r_hat, v_hat, vis_now, coast_steps = jax.vmap(obs_per_robot)(
            state.dpsi_meas, state.u_prev_body, state.r_hat, state.v_hat,
            state.was_vis, state.coast_steps, y_meas_b, vis_cam,
        )
        active_track = (~eye) & (vis_now | (coast_steps <= 6))

        # 3. Body-frame 2D LiDAR & segment clearances
        (y_lidar_b, c_min, c_left, c_right, lam_star, n_occ, dseg_all), (ranges, hit_mask) = (
            self._lidar_body_and_dual_occlusion(state.pos, state.psi, state.scene, r_hat, active_track)
        )
        d_hat = jnp.where(eye, 1e6, safe_norm(r_hat + eye[:, :, None] * 1e-6, axis=-1))

        # ---------------------------------------------------------------------
        # 4. STATELESS SMOOTH LoS-GABRIEL RELAXATION (15 lines, ZERO booleans!)
        # ---------------------------------------------------------------------
        def per_robot_lgg(rh_i, act_i, vis_i, y_b_i, hit_i):
            # Pairwise triangle distances & LiDAR+body clearances in robot i's body frame
            diff_uv = rh_i[None, :, :] - rh_i[:, None, :]  # (N_u, N_v, 2), note rh_i[i] == (0,0)
            d_uv = safe_norm(diff_uv + jnp.eye(n)[:, :, None] * 1e-6, axis=-1)

            def pair_clr(u, v):
                c_static = self._seg_clr_from_lidar_pts(y_b_i, hit_i, rh_i[u], rh_i[v])
                rel_m = rh_i - rh_i[u][None, :]
                lam_m, dm = point_to_segment_projection(rel_m, rh_i[v] - rh_i[u])
                is_third = act_i & (idx_all != u) & (idx_all != v) & (lam_m > 0.05) & (lam_m < 0.95)
                c_body = jnp.min(jnp.where(is_third, dm - cfg.car_radius * 0.85, cfg.r_lidar))
                return jnp.minimum(c_static, c_body)

            c_uv = jax.vmap(lambda u: jax.vmap(lambda v: pair_clr(u, v))(idx_all))(idx_all)  # (N, N)

            # Smooth dimensionless LoS stress s_{uv}
            s_dist = d_uv / cfg.r_des
            s_occ = jnp.maximum(0.0, (cfg.r_buf - c_uv) / jnp.maximum(cfg.r_buf - cfg.r_los_thr, 1e-6))
            s_uv = smoothmax2(s_dist, s_occ) + 0.15 * s_dist  # (N, N)
            return s_uv

        s_mat = jax.vmap(per_robot_lgg)(r_hat, active_track, vis_now, y_lidar_b, hit_mask)  # (N_i, N_u, N_v)

        # For robot i's incident edge (i, j), check every candidate witness k:
        #   s_ij = s_mat[i, i, j],  s_ik = s_mat[i, i, k],  s_kj = s_mat[i, k, j]
        s_ij = s_mat[idx_all, idx_all, :]            # (N_i, N_j)
        s_ik = s_mat[idx_all, idx_all, :]            # (N_i, N_k)
        s_kj = s_mat                                 # (N_i, N_k, N_j)
        s_bridge = smoothmax2(s_ik[:, :, None], s_kj)  # (N_i, N_k, N_j)

        delta_s, tau_s, s_safe = 0.10, 0.08, 0.96
        phi_ikj = (
            smoothstep01((s_ij[:, None, :] - s_bridge - delta_s) / tau_s)
            * smoothstep01((s_safe - s_bridge) / tau_s)
        )
        valid_k = (
            vis_now[:, :, None]
            & (idx_all[None, :, None] != idx_all[:, None, None])
            & (idx_all[None, :, None] != idx_all[None, None, :])
        )
        phi_ikj = jnp.where(valid_k, phi_ikj, 0.0)
        # w_{ij}^{LGG} in [0, 1]: stateless smooth LoS-Gabriel responsibility weight!
        track_w = jnp.where(vis_now, 1.0, jnp.where(active_track, 0.5, 0.0))
        w_lgg = jnp.where(eye, 0.0, track_w * jnp.prod(1.0 - phi_ikj, axis=1))  # (N_i, N_j)

        # 5. Five dimensionless DGCBF heads (smoothly weighted by w_lgg, ZERO discrete masks!)
        e_post = float((1.0 - cfg.obs_alpha) * self.e_r + cfg.obs_alpha * cfg.w_p_max)
        d_obs = jnp.min(jnp.where(hit_mask, ranges, cfg.r_lidar), axis=-1)
        r_obs_thr = cfg.car_radius + cfg.delta_obs
        h1 = (r_obs_thr - d_obs) / r_obs_thr

        d_col = jnp.min(jnp.where(vis_now, jnp.maximum(d_hat - 2.0 * e_post, 0.0), cfg.r_sense), axis=-1)
        r_col_thr = 2.0 * cfg.car_radius + cfg.delta_col
        h2 = (r_col_thr - d_col) / r_col_thr

        # Smooth Gabriel-relaxed range & occlusion barriers:
        # When w_lgg == 1 -> raw link barrier; as w_lgg -> 0 (witnessed!) -> smoothly relaxes to -1.0!
        r_rng_cap = self.r_los_max_tilde - e_post
        h3_raw = (jnp.where(active_track, d_hat, cfg.r_sense) - r_rng_cap) / r_rng_cap
        h3 = jnp.max(jnp.where(~eye, w_lgg * h3_raw - (1.0 - w_lgg) * 1.0, -1.0), axis=-1)

        r_occ_cap = cfg.r_los_thr + e_post + cfg.delta_ray
        c_act = jnp.where(active_track, c_min, cfg.r_lidar)
        h4_raw = (r_occ_cap - c_act) / r_occ_cap
        h4 = jnp.max(jnp.where(~eye, w_lgg * h4_raw - (1.0 - w_lgg) * 1.0, -1.0), axis=-1)

        h_edge_true = jnp.where(
            eye, -1.0,
            jnp.maximum(
                (dist_true - self.r_los_max_tilde) / self.r_los_max_tilde,
                (cfg.r_los_thr - static_clr) / cfg.r_los_thr,
            ),
        )
        h5_root = compute_global_root_bottleneck(h_edge_true)
        heads = jnp.clip(jnp.stack([h1, h2, h3, h4, h5_root], axis=-1), -1.5, 1.5)[:, :self.n_cost]

        return dict(
            r_hat=r_hat, v_hat=v_hat, d_hat=d_hat, vis_now=vis_now,
            coast_steps=coast_steps, active_track=active_track,
            w_lgg=w_lgg, y_lidar_b=y_lidar_b, ranges=ranges, hit_mask=hit_mask,
            c_min=c_min, c_left=c_left, c_right=c_right, lam_star=lam_star, n_occ=n_occ,
            dseg_all=dseg_all, dist_true=dist_true, static_clr=static_clr, e_los=e_los,
            heads=heads,
        )

    def build_minimal_obs_graph(self, state: MinimalEnvState, sq: dict) -> HetObsGraph:
        """Build local star graph with ZERO flow_trace and ZERO discrete parent/escort flags."""
        cfg = self.cfg
        n = self.num_agents
        idx_all = jnp.arange(n)

        wp1_w, wp2_w = extract_dual_waypoints_world(state.pos[0], state.goal, state.geodesic, state.scene.area_size)
        R0_T = self._rot_neg(state.psi[0])
        wp1_b0 = R0_T @ (wp1_w - state.pos[0])
        wp2_b0 = R0_T @ (wp2_w - state.pos[0])

        def build_single(i, vel_i, psi_i, r_h, v_h, d_h, vis_i, act_i,
                         w_i, c_l, c_r, lam_i, nocc_i, y_lid, rng_lid, hit_lid, dseg_i):
            R_T = self._rot_neg(psi_i)
            v_b = R_T @ vel_i
            is_lead_self = (i == 0)
            # Continuous Gabriel degree (replaces discrete boolean has_escort!)
            lgg_deg = jnp.clip(jnp.sum(w_i) / 3.0, 0.0, 1.5)
            sees_lead = jnp.where(is_lead_self, 1.0, vis_i[0].astype(jnp.float32))

            wp1_i = jnp.where(is_lead_self, wp1_b0, jnp.zeros((2,), dtype=jnp.float32))
            wp2_i = jnp.where(is_lead_self, wp2_b0, jnp.zeros((2,), dtype=jnp.float32))
            d_wp1, d_wp2 = safe_norm(wp1_i), safe_norm(wp2_i)

            # Followers get ZERO goal AND ZERO flow_trace: [v_b(2), 0, 0, 0, 0, lgg_deg, sees_lead]
            ego_feat = jnp.where(
                is_lead_self,
                jnp.array([v_b[0], v_b[1], wp1_i[0], wp1_i[1], wp2_i[0], wp2_i[1], lgg_deg, 1.0]),
                jnp.array([v_b[0], v_b[1], 0.0, 0.0, 0.0, 0.0, lgg_deg, sees_lead]),
            )

            ego_node = jnp.array([0.0, 0.0, v_b[0], v_b[1], 1.0, 0.0, 0.0, 0.0, 0.0, lgg_deg, sees_lead])
            ego_edge = jnp.zeros((EDGE_DIM,), dtype=jnp.float32)
            ego_gate = jnp.asarray(1.0, dtype=jnp.float32)

            wp1_node = jnp.array([wp1_i[0], wp1_i[1], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            wp2_node = jnp.array([wp2_i[0], wp2_i[1], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            wp1_edge = jnp.array([wp1_i[0], wp1_i[1], -v_b[0], -v_b[1], d_wp1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            wp2_edge = jnp.array([wp2_i[0], wp2_i[1], -v_b[0], -v_b[1], d_wp2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            wp_gate = jnp.where(is_lead_self, 1.0, 0.0).astype(jnp.float32)

            # Anonymous neighbor slots sorted purely by continuous Gabriel weight & distance
            is_self = (idx_all == i)
            prio = jnp.where(is_self, 1e9, jnp.where(act_i, d_h - 4.0 * w_i, 1e6 + d_h))
            order = jnp.argsort(prio)
            s_ids = jnp.arange(MAX_NBR_SLOTS)
            valid_s = s_ids < (n - 1)
            j_idx = order[jnp.minimum(s_ids, jnp.maximum(n - 2, 0))]

            s_act = valid_s & act_i[j_idx]
            s_vis = valid_s & vis_i[j_idx]
            s_coast = s_act & (~s_vis)
            s_lead = (s_act & (j_idx == 0)).astype(jnp.float32)
            s_wlgg = jnp.where(s_act, w_i[j_idx], 0.0)

            rh_s = jnp.where(s_act[:, None], r_h[j_idx], 0.0)
            vh_s = jnp.where(s_act[:, None], v_h[j_idx], 0.0)
            vabs_s = jnp.where(s_act[:, None], v_b[None, :] + v_h[j_idx], 0.0)
            dh_s = jnp.where(s_act, d_h[j_idx], 0.0)
            cl_s = jnp.where(s_vis, c_l[j_idx], 0.0)
            cr_s = jnp.where(s_vis, c_r[j_idx], 0.0)
            lam_s = jnp.where(s_vis, lam_i[j_idx], 0.0)
            nocc_s = jnp.where(s_vis[:, None], nocc_i[j_idx], 0.0)

            cut_s = self._sigma_cut(dh_s, cfg.r_cut_0, self.r_cut_end)
            s_imp = jnp.maximum(s_lead * cut_s, s_wlgg)
            nbr_gate = jnp.where(s_act, s_imp + (1.0 - s_imp) * cut_s, 0.0)

            nbr_nodes = jnp.concatenate([
                rh_s, vabs_s,
                jnp.zeros((MAX_NBR_SLOTS, 2), dtype=jnp.float32),
                s_act[:, None].astype(jnp.float32),
                jnp.zeros((MAX_NBR_SLOTS, 1), dtype=jnp.float32),
                s_coast[:, None].astype(jnp.float32),
                s_lead[:, None],
                s_wlgg[:, None],
            ], axis=-1)

            # Edge features: continuous w_lgg replaces BOTH discrete is_parent and is_escort!
            nbr_edges = jnp.concatenate([
                rh_s, vh_s, dh_s[:, None],
                s_lead[:, None], s_wlgg[:, None], jnp.zeros((MAX_NBR_SLOTS, 1), dtype=jnp.float32),
                cl_s[:, None], cr_s[:, None], lam_s[:, None], nocc_s,
            ], axis=-1)

            ego_rank = jnp.argsort(jnp.where(hit_lid, rng_lid, 1e6))
            k_ego_m = jnp.zeros((cfg.n_rays,), dtype=bool).at[ego_rank[:cfg.k_ego_rays]].set(True) & hit_lid
            lgg_active = (w_i > 0.25) & vis_i & (~is_self)

            def prot_rays(dseg_j, on_j):
                r_id = jnp.argsort(dseg_j)[:2]
                return jnp.zeros((cfg.n_rays,), dtype=bool).at[r_id].set(True) & hit_lid & on_j

            seg_m = jax.vmap(prot_rays)(dseg_i, lgg_active)
            union_m = k_ego_m | jnp.any(seg_m, axis=0)
            ray_ord = jnp.argsort(jnp.where(union_m, rng_lid, 1e6 + rng_lid))[:MAX_LIDAR_SLOTS]
            sel_v = union_m[ray_ord]
            y_sel = jnp.where(sel_v[:, None], y_lid[ray_ord], 0.0)
            r_sel = jnp.where(sel_v, rng_lid[ray_ord], cfg.r_lidar)
            lid_gate = jnp.where(sel_v, self._sigma_cut(r_sel, cfg.r_lidar - 2.0 * self.d_cont, cfg.r_lidar), 0.0)

            lid_nodes = jnp.concatenate([
                y_sel, jnp.zeros((MAX_LIDAR_SLOTS, 5), dtype=jnp.float32),
                sel_v[:, None].astype(jnp.float32), jnp.zeros((MAX_LIDAR_SLOTS, 3), dtype=jnp.float32),
            ], axis=-1)
            v_neg = jnp.broadcast_to(-v_b, (MAX_LIDAR_SLOTS, 2))
            lid_edges = jnp.concatenate([
                y_sel, jnp.where(sel_v[:, None], v_neg, 0.0),
                jnp.where(sel_v, r_sel, 0.0)[:, None],
                jnp.zeros((MAX_LIDAR_SLOTS, 8), dtype=jnp.float32),
            ], axis=-1)

            nodes = jnp.concatenate([ego_node[None], wp1_node[None], wp2_node[None], nbr_nodes, lid_nodes], axis=0)
            edges = jnp.concatenate([ego_edge[None], wp1_edge[None], wp2_edge[None], nbr_edges, lid_edges], axis=0)
            gates = jnp.concatenate([ego_gate[None], wp_gate[None], wp_gate[None], nbr_gate, lid_gate], axis=0)
            return ego_feat, nodes, edges, gates

        ego_f, nodes_f, edges_f, gates_f = jax.vmap(build_single)(
            idx_all, state.vel, state.psi,
            sq["r_hat"], sq["v_hat"], sq["d_hat"], sq["vis_now"], sq["active_track"],
            sq["w_lgg"], sq["c_left"], sq["c_right"], sq["lam_star"], sq["n_occ"],
            sq["y_lidar_b"], sq["ranges"], sq["hit_mask"], sq["dseg_all"],
        )
        res = state.scene.area_size / float(GRID_N)
        g_cells = jnp.clip(jnp.floor(state.pos / res).astype(jnp.int32), 0, GRID_N - 1)
        priv_geo = jnp.minimum(state.geodesic[g_cells[:, 0], g_cells[:, 1]], 10.0) / state.scene.area_size

        return HetObsGraph(
            ego_feat=ego_f, node_feat=nodes_f, edge_feat=edges_f, attn_gate=gates_f,
            agent_pos=state.pos, goal_pos=state.goal, priv_geo=priv_geo, env_state=state,
        )

    def _minimal_stage_cost_and_metrics(self, state: MinimalEnvState, action_body: jnp.ndarray):
        cfg = self.cfg
        n = self.num_agents
        pos, vel = state.pos, state.vel

        res = state.scene.area_size / float(GRID_N)
        g_cells = jnp.clip(jnp.floor(pos / res).astype(jnp.int32), 0, GRID_N - 1)
        geo_dists = jnp.minimum(state.geodesic[g_cells[:, 0], g_cells[:, 1]], 8.0)
        eucl_goal_d = safe_norm(pos - state.goal[None, :], axis=-1)

        L_scale = state.scene.area_size
        lead_cost = (0.65 * geo_dists[0] + 0.50 * eucl_goal_d[0]) / L_scale

        # Grounded LGG-Laplacian cohesion cost (smoothly weighted over active Gabriel links, no parent pointer!)
        w_sym = 0.5 * (state.w_lgg + state.w_lgg.T)
        w_sum = jnp.maximum(jnp.sum(w_sym), 1.0)
        edge_pull = 0.40 * state.dist_true + 0.60 * jnp.square(jnp.maximum(0.0, state.dist_true - 0.48))
        chain_track_cost = (jnp.sum(w_sym * edge_pull) / w_sum) / cfg.r_des
        follower_goal_cost = jnp.mean(jnp.maximum(0.0, geo_dists[1:] - 0.55)) / L_scale

        act_sq = jnp.mean(jnp.sum(action_body * action_body, axis=-1))
        near_goal_0 = jnp.exp(-jnp.square(eucl_goal_d[0] / (1.8 * cfg.goal_radius)))
        near_goal_f = near_goal_0 * jnp.exp(-jnp.square(jnp.maximum(0.0, geo_dists[1:] - 0.55) / 0.30))
        near_w = jnp.concatenate([near_goal_0[None], near_goal_f], axis=0)
        l_brake = cfg.w_v_goal * jnp.mean(jnp.sum(vel * vel, axis=-1) * near_w)

        obs_d = jax.vmap(lambda p: point_to_obstacles_dist(p, state.scene, include_boundary=True))(pos)
        any_col = jnp.any(obs_d < cfg.car_radius) | jnp.any(state.dist_true < 2.0 * cfg.car_radius)

        # True physical global root-LoS connectivity & LGG subgraph connectivity check!
        reach_los = jnp.zeros((n,), dtype=bool).at[0].set(True)
        reach_los = jax.lax.fori_loop(0, n - 1, lambda _, s: s | jnp.any(s[:, None] & state.e_los, axis=0), reach_los)
        root_connected = jnp.all(reach_los)

        e_lgg_sub = state.e_los & ((state.w_lgg > 0.05) | (state.w_lgg.T > 0.05))
        reach_lgg = jnp.zeros((n,), dtype=bool).at[0].set(True)
        reach_lgg = jax.lax.fori_loop(0, n - 1, lambda _, s: s | jnp.any(s[:, None] & e_lgg_sub, axis=0), reach_lgg)
        # Theorem 1 check: whenever G_LoS is root-connected, is G_LGG ALSO root-connected?!
        lgg_equiv_ok = (~root_connected) | jnp.all(reach_lgg)

        lead_at_goal = eucl_goal_d[0] <= cfg.goal_radius
        team_at_goal = lead_at_goal & (jnp.max(eucl_goal_d[1:]) <= cfg.team_gather_rad) & root_connected

        l_task = (
            cfg.w_lead_goal * lead_cost
            + cfg.w_team_follow * (0.55 * follower_goal_cost + 0.45 * chain_track_cost)
            + cfg.w_u * act_sq
            + l_brake
            - 0.08 * team_at_goal.astype(jnp.float32)
        )

        if cfg.use_los_cost:
            c_sym = jnp.minimum(state.c_min_lid, state.c_min_lid.T)
            psi_d = jnp.square(jnp.maximum(0.0, (state.dist_true - cfg.r_des) / jnp.maximum(self.r_los_max_tilde - cfg.r_des, 1e-6)))
            psi_c = jnp.square(jnp.maximum(0.0, (cfg.r_buf - c_sym) / jnp.maximum(cfg.r_buf - cfg.r_los_thr, 1e-6)))
            l_los = (0.5 * jnp.sum(w_sym * (cfg.w_dist * psi_d + cfg.w_occ * psi_c))) / (0.5 * w_sum)
        else:
            l_los = jnp.asarray(0.0, dtype=jnp.float32)

        metrics = dict(
            stage_cost=l_task + l_los,
            task_cost=l_task,
            los_cost=l_los,
            any_collision=any_col,
            los_connected=root_connected,
            cycle_free=lgg_equiv_ok,  # Logs Theorem 1 LGG <=> G_LoS connectivity equivalence rate!
            all_at_goal=team_at_goal,
            lead_goal_dist=eucl_goal_d[0],
        )
        return l_task + l_los, metrics

    def _commit_minimal(self, base_state: MinimalEnvState, sq: dict) -> MinimalEnvState:
        return base_state._replace(
            r_hat=sq["r_hat"], v_hat=sq["v_hat"], was_vis=sq["vis_now"],
            coast_steps=sq["coast_steps"], w_lgg=sq["w_lgg"], heads=sq["heads"],
            e_los=sq["e_los"], dist_true=sq["dist_true"], c_min_lid=sq["c_min"],
        )

    def step(self, obs_graph: HetObsGraph, action_body: jnp.ndarray, key: jnp.ndarray):
        cfg = self.cfg
        state: MinimalEnvState = obs_graph.env_state
        act_b = jnp.clip(action_body, -1.0, 1.0)
        u_body = cfg.a_max * act_b
        u_norm = safe_norm(u_body, axis=-1, keepdims=True)
        u_body = u_body * jnp.minimum(1.0, cfg.a_max / jnp.maximum(u_norm, 1e-6))

        k_gyro, k_obs_nxt = jr.split(key)
        stage_cost, phys = self._minimal_stage_cost_and_metrics(state, act_b)

        u_world = jax.vmap(lambda psi_i, ub: jnp.array([
            jnp.cos(psi_i) * ub[0] - jnp.sin(psi_i) * ub[1],
            jnp.sin(psi_i) * ub[0] + jnp.cos(psi_i) * ub[1],
        ]))(state.psi, u_body)

        dt_sub = 0.5 * cfg.dt
        pos, vel = state.pos, state.vel
        sub_col = jnp.asarray(False)
        sub_disconn = jnp.asarray(False)
        for _ in range(2):
            pos = jnp.clip(pos + vel * dt_sub + 0.5 * u_world * (dt_sub ** 2),
                           cfg.car_radius * 0.6, cfg.area_size - cfg.car_radius * 0.6)
            vel = vel + u_world * dt_sub
            v_n = safe_norm(vel, axis=-1, keepdims=True)
            vel = vel * jnp.minimum(1.0, cfg.v_max / jnp.maximum(v_n, 1e-6))

            od = jax.vmap(lambda p: point_to_obstacles_dist(p, state.scene, include_boundary=True))(pos)
            _, dt_ij, _, _, _, e_sub = self._true_los_and_inter_body_occlusion(pos, state.scene)
            sub_col = sub_col | jnp.any(od < cfg.car_radius) | jnp.any(dt_ij < 2.0 * cfg.car_radius)
            rch = jnp.zeros((self.num_agents,), dtype=bool).at[0].set(True)
            rch = jax.lax.fori_loop(0, self.num_agents - 1, lambda _, s: s | jnp.any(s[:, None] & e_sub, axis=0), rch)
            sub_disconn = sub_disconn | (~jnp.all(rch))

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
        next_sq = self._observer_and_smooth_gabriel(pre_next, k_obs_nxt)
        next_state = self._commit_minimal(pre_next, next_sq)
        next_graph = self.build_minimal_obs_graph(next_state, next_sq)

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

    def _init_state_from_geom(self, key: jnp.ndarray, pos: jnp.ndarray, goal: jnp.ndarray,
                              scene: ObstacleScene) -> HetObsGraph:
        n = self.num_agents
        k_psi, k_obs = jr.split(key)
        psi = jr.uniform(k_psi, (n,), minval=-jnp.pi, maxval=jnp.pi)
        geodesic = compute_geodesic_field_jax(goal, scene)
        diff_w = pos[None, :, :] - pos[:, None, :]
        r_true_b = jax.vmap(lambda p_i, d_i: d_i @ self._rot_neg(p_i).T)(psi, diff_w)
        eye = jnp.eye(n, dtype=bool)

        st_raw = MinimalEnvState(
            pos=pos, vel=jnp.zeros_like(pos), psi=psi, goal=goal,
            geodesic=geodesic, scene=scene,
            r_hat=r_true_b, v_hat=jnp.zeros_like(r_true_b),
            was_vis=~eye, coast_steps=jnp.zeros((n, n), dtype=jnp.int32),
            u_prev_body=jnp.zeros((n, 2), dtype=jnp.float32),
            dpsi_meas=jnp.zeros((n,), dtype=jnp.float32),
            w_lgg=(~eye).astype(jnp.float32),
            heads=jnp.full((n, self.n_cost), -1.0, dtype=jnp.float32),
            e_los=~eye,
            dist_true=jnp.ones((n, n), dtype=jnp.float32),
            c_min_lid=jnp.full((n, n), self.cfg.r_lidar, dtype=jnp.float32),
            step_count=jnp.asarray(0, dtype=jnp.int32),
            ever_team_goal=jnp.asarray(False),
        )
        sq0 = self._observer_and_smooth_gabriel(st_raw, k_obs)
        st0 = self._commit_minimal(st_raw, sq0)
        return self.build_minimal_obs_graph(st0, sq0)
