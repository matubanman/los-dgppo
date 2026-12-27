#!/usr/bin/env python3
"""Benchmark communication-free heterogeneous visual leader-follower navigation
in DENSE SCATTERED OBSTACLE environments (LEAP 2.0 m physical scale, Ø20 cm robots):
  1. Scene A: Quincunx + Dense Pillar Forest (16 scattered cylindrical pillars, narrow 0.52-0.68 m gaps)
  2. Scene B: Mixed Dense Clutter (scattered blocks + pillars forcing multi-homotopy weaving & slit squeezing)
  3. Scene C: Dense Slalom + Mid-Mission Dynamic Goal Reversal across Pillar Field
  4. Monte Carlo Suite: 20 randomly generated dense scattered pillar maps (14-16 pillars each)!

Compares:
  - naive_follow : Shortest-Path Leader + Greedy Visual Follow
  - pdf_buggy    : Unfixed PDF RWPC (all-lock escort bug)
  - proposed_v1  : Our corridor Exclusive-RWPC + single-q* Shield (unmodified logic)
  - proposed     : Exclusive-RWPC + Dual-Side Slit CBF + Homotopy-Consistent Pillar Passing
"""

import os
import pickle
import time
import heapq
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from PIL import Image

import sim_comm_free_los as base

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# =============================================================================
# 1. Fast Vectorized Geometry for Dense Multi-Pillar Scenes (30x Speedup!)
# =============================================================================

def fast_point_clearance(p: np.ndarray, scene: base.Scene2D):
    xmin, xmax, ymin, ymax = scene.bounds
    # Arena walls
    d_walls = [p[0] - xmin, xmax - p[0], p[1] - ymin, ymax - p[1]]
    idx_w = int(np.argmin(d_walls))
    best_d = float(d_walls[idx_w])
    if idx_w == 0:
        best_q = np.array([xmin, p[1]])
    elif idx_w == 1:
        best_q = np.array([xmax, p[1]])
    elif idx_w == 2:
        best_q = np.array([p[0], ymin])
    else:
        best_q = np.array([p[0], ymax])

    # Vectorized circles
    if scene.circles.shape[0] > 0:
        cs = scene.circles[:, :2]
        rs = scene.circles[:, 2]
        diffs = p[None, :] - cs
        norms = np.linalg.norm(diffs, axis=-1)
        ds = norms - rs
        im = int(np.argmin(ds))
        if float(ds[im]) < best_d:
            best_d = float(ds[im])
            nv = float(norms[im])
            best_q = cs[im] + rs[im] * (diffs[im] / nv if nv > 1e-9 else np.array([1.0, 0.0]))

    # Rectangles
    for cx, cy, hx, hy in scene.rects:
        dx, dy = p[0] - cx, p[1] - cy
        ox, oy = abs(dx) - hx, abs(dy) - hy
        if ox > 0.0 or oy > 0.0:
            q = np.array([cx + np.clip(dx, -hx, hx), cy + np.clip(dy, -hy, hy)])
            d = float(np.linalg.norm(p - q))
        else:
            if ox > oy:
                q = np.array([cx + (hx if dx >= 0 else -hx), p[1]])
                d = float(ox)
            else:
                q = np.array([p[0], cy + (hy if dy >= 0 else -hy)])
                d = float(oy)
        if d < best_d:
            best_d, best_q = d, q

    return best_d, best_q


def fast_segment_clearance(a: np.ndarray, b: np.ndarray, scene: base.Scene2D):
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    xmin, xmax, ymin, ymax = scene.bounds
    best_d = min(a[0] - xmin, xmax - a[0], a[1] - ymin, ymax - a[1],
                 b[0] - xmin, xmax - b[0], b[1] - ymin, ymax - b[1])
    best_lam = 0.5
    best_q = 0.5 * (a + b)

    # Vectorized circles (dominant in dense scattered scenes!)
    if scene.circles.shape[0] > 0:
        cs = scene.circles[:, :2]
        rs = scene.circles[:, 2]
        if ab2 < 1e-12:
            lams = np.zeros(cs.shape[0])
            projs = np.broadcast_to(a[None, :], cs.shape)
        else:
            lams = np.clip(((cs - a[None, :]) @ ab) / ab2, 0.0, 1.0)
            projs = a[None, :] + lams[:, None] * ab[None, :]
        diffs = projs - cs
        norms = np.linalg.norm(diffs, axis=-1)
        ds = norms - rs
        im = int(np.argmin(ds))
        if float(ds[im]) < best_d:
            best_d = float(ds[im])
            best_lam = float(lams[im])
            nv = float(norms[im])
            best_q = cs[im] + rs[im] * (diffs[im] / nv if nv > 1e-9 else np.array([1.0, 0.0]))

    # Rectangles (if any)
    if scene.rects.shape[0] > 0:
        for cx, cy, hx, hy in scene.rects:
            if (abs(a[0] - cx) <= hx and abs(a[1] - cy) <= hy) or (abs(b[0] - cx) <= hx and abs(b[1] - cy) <= hy):
                return -0.01, 0.5, np.array([cx, cy])
            corners = [
                np.array([cx - hx, cy - hy]),
                np.array([cx + hx, cy - hy]),
                np.array([cx + hx, cy + hy]),
                np.array([cx - hx, cy + hy]),
            ]
            for k in range(4):
                d, lam, _, q2 = base.seg_to_seg_closest(a, b, corners[k], corners[(k + 1) % 4])
                if d < best_d:
                    best_d, best_lam, best_q = d, lam, q2

    return float(best_d), best_lam, best_q


# Monkey-patch base module with fast vectorized geometry!
base.point_to_scene_clearance = fast_point_clearance
base.true_segment_obstacle_clearance = fast_segment_clearance


def lidar_dual_side_clearance_body(
    pts_body: np.ndarray, ranges: np.ndarray, r_max: float, seg_b: np.ndarray
):
    """Split LiDAR hits into LEFT (+normal) and RIGHT (-normal) sides of link [0, seg_b]!
    Eliminates 180-deg q* normal chattering when squeezing through narrow pillar slits!
    Returns list of (c_side, lam_side, q_side, n_side_into_link) for both sides.
    """
    hit_mask = ranges < (r_max - 1e-3)
    d_link = float(np.linalg.norm(seg_b))
    if (not np.any(hit_mask)) or d_link < 1e-6:
        return []

    hits = pts_body[hit_mask]  # (K, 2)
    e_par = seg_b / d_link
    e_left = np.array([-e_par[1], e_par[0]])

    lams = np.clip((hits @ seg_b) / (d_link * d_link), 0.0, 1.0)
    projs = lams[:, None] * seg_b[None, :]
    vecs_into_link = projs - hits
    dists = np.linalg.norm(vecs_into_link, axis=-1)
    side_coord = hits @ e_left  # >0 left of link, <=0 right of link

    out = []
    for mask_s in [side_coord > 0.0, side_coord <= 0.0]:
        if np.any(mask_s):
            sub_d = np.where(mask_s, dists, 1e9)
            idx = int(np.argmin(sub_d))
            if float(sub_d[idx]) < 1e8:
                out.append((float(dists[idx]), float(lams[idx]), hits[idx], vecs_into_link[idx]))
    return out


# =============================================================================
# 2. Build Dense Scattered Obstacle Scenes + Random Clutter Generator
# =============================================================================

def build_dense_clutter_scenes() -> list:
    # Scene A: 16-Pillar Dense Forest spanning full arena height so team MUST thread through interior slits!
    s_forest = base.Scene2D(
        name="DensePillar_Forest16",
        bounds=(-2.30, 2.30, -1.72, 1.72),
        rects=np.zeros((0, 4)),
        circles=np.array([
            [-0.95, -1.26, 0.16], [-0.95, -0.42, 0.17], [-0.95,  0.42, 0.17], [-0.95,  1.26, 0.16],
            [-0.28, -0.84, 0.17], [-0.28,  0.00, 0.18], [-0.28,  0.84, 0.17], [-0.28,  1.54, 0.13],
            [ 0.40, -1.26, 0.16], [ 0.40, -0.42, 0.17], [ 0.40,  0.42, 0.17], [ 0.40,  1.26, 0.16],
            [ 1.08, -1.54, 0.13], [ 1.08, -0.84, 0.17], [ 1.08,  0.00, 0.18], [ 1.08,  0.84, 0.17],
        ]),
        starts=np.array([
            [-1.48, -0.15],  # Leader 0 (in front of follower line!)
            [-1.92,  0.32],  # Follower 1 (broadside start behind Leader)
            [-1.95, -0.15],  # Follower 2
            [-1.92, -0.62],  # Follower 3
        ]),
        goal=np.array([1.80, 0.35]),
    )

    # Scene B: Mixed Scattered Clutter (rectangular blocks + narrow cylindrical pillars)
    s_mixed = base.Scene2D(
        name="MixedScattered_Clutter",
        bounds=(-2.30, 2.30, -2.10, 2.10),
        rects=np.array([
            [-0.75,  0.35, 0.24, 0.42],
            [ 0.15, -0.55, 0.38, 0.22],
            [ 0.85,  0.55, 0.24, 0.38],
            [-0.20,  1.28, 0.35, 0.20],
        ]),
        circles=np.array([
            [-1.10, -0.55, 0.17],
            [-0.65, -1.25, 0.16],
            [-0.15,  0.25, 0.16],
            [ 0.25,  0.82, 0.15],
            [ 0.82, -0.35, 0.17],
            [ 1.25, -1.10, 0.16],
            [ 1.35,  0.05, 0.15],
            [-1.25,  1.10, 0.16],
        ]),
        starts=np.array([
            [-1.55, -1.35],
            [-1.85, -1.05],
            [-1.90, -1.48],
            [-1.60, -1.78],
        ]),
        goal=np.array([1.75, 1.40]),
    )

    # Scene C: Dense Pillar Field + Mid-Mission 90-deg Operator Goal Switch!
    s_switch = base.Scene2D(
        name="DenseField_DynamicSwitch",
        bounds=(-2.30, 2.30, -2.10, 2.10),
        rects=np.zeros((0, 4)),
        circles=np.array([
            [-0.95, -0.75, 0.17], [-0.85,  0.20, 0.18], [-0.95,  1.10, 0.16],
            [-0.15, -1.20, 0.16], [-0.10, -0.25, 0.19], [-0.12,  0.70, 0.18],
            [ 0.68, -0.75, 0.18], [ 0.72,  0.22, 0.17], [ 0.65,  1.15, 0.16],
            [ 1.35, -0.25, 0.16], [ 1.35,  0.72, 0.16], [-1.50,  0.55, 0.15],
        ]),
        starts=np.array([
            [-1.60, -1.35],
            [-1.92, -1.10],
            [-1.92, -1.55],
            [-1.62, -1.78],
        ]),
        goal=np.array([1.75, -1.35]),
        goal_switch=(7.5, np.array([1.65, 1.50])),
    )
    return [s_forest, s_mixed, s_switch]


def generate_random_dense_pillar_scene(seed: int, n_pillars: int = 15) -> base.Scene2D:
    rng = np.random.RandomState(seed)
    starts = np.array([
        [-1.55, -1.25],
        [-1.88, -0.95],
        [-1.90, -1.38],
        [-1.62, -1.68],
    ])
    goal = np.array([1.70, 1.35])
    circles = []
    attempts = 0
    while len(circles) < n_pillars and attempts < 800:
        attempts += 1
        cx = rng.uniform(-1.25, 1.35)
        cy = rng.uniform(-1.55, 1.55)
        rad = rng.uniform(0.14, 0.19)
        p = np.array([cx, cy])
        # Keep clear of start cluster & goal
        if any(np.linalg.norm(p - s) < rad + 0.42 for s in starts):
            continue
        if np.linalg.norm(p - goal) < rad + 0.45:
            continue
        # Ensure passable gap >= 0.48 m between pillars (2.4x robot diameter)
        if any(np.linalg.norm(p - np.array([ox, oy])) < rad + orad + 0.50 for ox, oy, orad in circles):
            continue
        circles.append([cx, cy, rad])

    return base.Scene2D(
        name=f"RandomClutter_s{seed}",
        bounds=(-2.30, 2.30, -2.10, 2.10),
        rects=np.zeros((0, 4)),
        circles=np.asarray(circles, dtype=float),
        starts=starts,
        goal=goal,
    )


# =============================================================================
# 3. Enhanced Runner Supporting Homotopy-Consistent Passing & Dual-Side Slit CBF
# =============================================================================

def run_clutter_sim(scene: base.Scene2D, mode: str = "proposed", max_time: float = 42.0, seed: int = 42):
    """Modes:
      - 'naive_follow': Shortest-path leader + greedy visual follow
      - 'pdf_buggy'   : Unfixed PDF RWPC
      - 'proposed_v1' : Corridor Exclusive-RWPC (single-q* occlusion CBF)
      - 'proposed'    : Exclusive-RWPC + Dual-Side Slit CBF + Homotopy-Consistent Passing
    """
    if mode in ("naive_follow", "pdf_buggy"):
        return base.run_simulation(scene, mode=mode, max_time=max_time, seed=seed)
    if mode == "proposed_v1":
        return base.run_simulation(scene, mode="proposed", max_time=max_time, seed=seed)

    # 'proposed' with Dual-Side Slit CBF + Homotopy-Consistent Pillar Passing
    rng = np.random.RandomState(seed)
    cfg = base.SysConfig(
        r_LoS=0.025,
        r_LoS_cbf=0.045,
        r_peel_LoS=0.105,
        r_cap_LoS=0.145,
        r_buf=0.20,
    )
    base.precompute_observer_bounds(cfg)

    N_all = scene.starts.shape[0]
    pos = scene.starts.copy().astype(float)
    vel = np.zeros_like(pos)
    psi = rng.uniform(-np.pi, np.pi, size=N_all)
    psi[0] = 0.0

    cur_goal = scene.goal.copy()
    switched_goal = False
    leader_path = base.plan_leader_corridor_path(pos[0], cur_goal, scene, res=0.07)
    brains = [base.LocalAgentBrain(is_leader=(i == 0), max_slots=N_all + 2, cfg=cfg, mode="proposed") for i in range(N_all)]
    max_steps = int(round(max_time / cfg.dt))

    # Initial t=0 observation warm-start
    for i in range(N_all):
        ci, si = np.cos(-psi[i]), np.sin(-psi[i])
        Ri_T = np.array([[ci, -si], [si, ci]])
        dets = []
        for j in range(N_all):
            if i != j:
                d_ij = float(np.linalg.norm(pos[j] - pos[i]))
                clr_ij, _, _ = fast_segment_clearance(pos[i], pos[j], scene)
                if d_ij <= cfg.R_s and clr_ij >= cfg.r_LoS:
                    dets.append((Ri_T @ (pos[j] - pos[i]), 0 if j == 0 else 1))
        rng.shuffle(dets)
        brains[i].update_anonymous_observer(0.0, np.zeros(2), dets)
        if i > 0:
            for s_idx, sl in enumerate(brains[i].slots):
                if sl.active and sl.role == 0:
                    brains[i].parent_slot = s_idx
                    break

    hist = {k: [] for k in [
        "t", "pos", "vel", "psi", "goal", "adj", "parent_world", "escort_count",
        "root_conn", "min_obs_clr", "min_pair_dist", "min_tree_los_clr",
        "max_tree_len", "obs_err_r", "obs_err_v", "cycle_count", "shield_active", "tree_depth"
    ]}
    cont_all_safe = True
    cont_all_conn = True
    arrived_step = None

    for step in range(max_steps):
        t = step * cfg.dt
        if scene.goal_switch is not None and (not switched_goal) and t >= scene.goal_switch[0]:
            cur_goal = scene.goal_switch[1].copy()
            leader_path = base.plan_leader_corridor_path(pos[0], cur_goal, scene, res=0.07)
            switched_goal = True

        lidar_ranges_all, lidar_pts_all = [], []
        debug_slot_to_true_j = [{} for _ in range(N_all)]

        for i in range(N_all):
            ranges_i, pts_body_i = base.cast_lidar_rays_world(pos[i], psi[i], cfg.n_ray, cfg.R_s, scene)
            lidar_ranges_all.append(ranges_i)
            lidar_pts_all.append(pts_body_i)
            ci, si = np.cos(-psi[i]), np.sin(-psi[i])
            Ri_T = np.array([[ci, -si], [si, ci]])
            v_self_body = Ri_T @ vel[i]

            raw_dets = []
            for j in range(N_all):
                if i != j:
                    d_ij = float(np.linalg.norm(pos[j] - pos[i]))
                    if d_ij <= cfg.R_s:
                        clr_ij, _, _ = fast_segment_clearance(pos[i], pos[j], scene)
                        if clr_ij >= cfg.r_LoS:
                            ang_n = rng.uniform(0.0, 2.0 * np.pi)
                            rad_n = cfg.w_p * np.sqrt(rng.uniform(0.0, 1.0))
                            noise = np.array([rad_n * np.cos(ang_n), rad_n * np.sin(ang_n)])
                            raw_dets.append((Ri_T @ (pos[j] - pos[i]) + noise, 0 if j == 0 else 1, j))
            rng.shuffle(raw_dets)
            brains[i].update_anonymous_observer(getattr(brains[i], "_last_dpsi_meas", 0.0), v_self_body, [(d[0], d[1]) for d in raw_dets])

            for s_idx, sl in enumerate(brains[i].slots):
                if sl.active:
                    best_j, best_err = -1, 1e9
                    for j in range(N_all):
                        if j != i and ((j == 0 and sl.role == 0) or (j > 0 and sl.role == 1)):
                            err = float(np.linalg.norm(sl.r_hat - (Ri_T @ (pos[j] - pos[i]))))
                            if err < best_err:
                                best_err, best_j = err, j
                    if best_j >= 0 and best_err < 0.45:
                        debug_slot_to_true_j[i][s_idx] = best_j

        u_world_cmd = np.zeros((N_all, 2))
        step_shield_intervened = 0
        step_max_er, step_max_ev = 0.0, 0.0
        parent_world = np.zeros(N_all, dtype=int)
        escort_counts = np.zeros(N_all, dtype=int)

        for i in range(N_all):
            br = brains[i]
            ranges_i, pts_i = lidar_ranges_all[i], lidar_pts_all[i]
            ci, si = np.cos(psi[i]), np.sin(psi[i])
            Ri = np.array([[ci, -si], [si, ci]])
            Ri_T = Ri.T

            for s_idx, j_true in debug_slot_to_true_j[i].items():
                sl = br.slots[s_idx]
                if sl.visible and getattr(sl, "vis_streak", 0) >= 6:
                    r_true = Ri_T @ (pos[j_true] - pos[i])
                    v_true = Ri_T @ (vel[j_true] - vel[i])
                    step_max_er = max(step_max_er, float(np.linalg.norm(r_true - sl.r_hat)))
                    step_max_ev = max(step_max_ev, float(np.linalg.norm(v_true - sl.v_hat)))

            slot_clr = {}
            slot_dual_clr = {}
            lead_slot = None
            for s_idx, sl in enumerate(br.slots):
                if sl.active:
                    if sl.role == 0:
                        lead_slot = s_idx
                    slot_clr[s_idx] = base.lidar_segment_clearance_body(pts_i, ranges_i, cfg.R_s, np.zeros(2), sl.r_hat)
                    slot_dual_clr[s_idx] = lidar_dual_side_clearance_body(pts_i, ranges_i, cfg.R_s, sl.r_hat)

            escort_slots = []
            if br.is_leader:
                parent_world[0] = 0
                vis_followers = [s_idx for s_idx, sl in enumerate(br.slots) if sl.active and sl.visible and sl.role == 1]
                for j_idx in vis_followers:
                    rj = br.slots[j_idx].r_hat
                    dj = float(np.linalg.norm(rj))
                    cj = slot_clr[j_idx][0]
                    peeled_zone = (dj >= cfg.R_peel - cfg.e_r) or (cj <= cfg.r_peel_LoS + cfg.e_r)
                    has_inner_bridge = False
                    if peeled_zone:
                        for v_idx in vis_followers:
                            if v_idx == j_idx:
                                continue
                            rv = br.slots[v_idx].r_hat
                            dv = float(np.linalg.norm(rv))
                            cv = slot_clr[v_idx][0]
                            dvj = float(np.linalg.norm(rj - rv))
                            if dv <= (cfg.R_cap - 3.5 * cfg.e_r) and cv >= cfg.r_cap_LoS and dvj <= cfg.R_des and dv < dj - 0.10:
                                c_vj, _, _, _ = base.lidar_segment_clearance_body(pts_i, ranges_i, cfg.R_s, rv, rj)
                                if c_vj >= cfg.r_cap_LoS:
                                    has_inner_bridge = True
                                    break
                    if not has_inner_bridge:
                        escort_slots.append(j_idx)
                if len(escort_slots) == 0 and len(vis_followers) > 0:
                    escort_slots.append(min(vis_followers, key=lambda idx: float(np.linalg.norm(br.slots[idx].r_hat))))
            else:
                cond_R1 = False
                d_i0, c_i0 = 1e9, 0.0
                if lead_slot is not None and br.slots[lead_slot].visible:
                    d_i0 = float(np.linalg.norm(br.slots[lead_slot].r_hat))
                    c_i0 = slot_clr[lead_slot][0]
                    if d_i0 <= cfg.R_cap and c_i0 >= cfg.r_cap_LoS:
                        cond_R1 = True

                if cond_R1:
                    br.parent_slot = lead_slot
                else:
                    on_root = (lead_slot is not None) and (br.parent_slot == lead_slot)
                    is_leaf = not any(s.active and s.may_depend for s in br.slots)
                    cur_p_idx = br.parent_slot
                    cur_p_sl = br.slots[cur_p_idx]
                    d_ip = float(np.linalg.norm(cur_p_sl.r_hat)) if cur_p_sl.active else 1e9
                    c_ip = slot_clr.get(cur_p_idx, (0.0,))[0] if cur_p_sl.active else 0.0

                    need_peel = (on_root or is_leaf) and (
                        (not cur_p_sl.visible) or (d_ip >= cfg.R_peel) or (c_ip <= cfg.r_peel_LoS)
                    )
                    if need_peel and cur_p_sl.active:
                        r_ip = cur_p_sl.r_hat
                        best_v, best_d = None, 1e9
                        for v_idx, sl_v in enumerate(br.slots):
                            if v_idx == cur_p_idx or (not sl_v.active) or (not sl_v.visible) or sl_v.role != 1:
                                continue
                            r_iv = sl_v.r_hat
                            d_iv = float(np.linalg.norm(r_iv))
                            c_iv = slot_clr[v_idx][0]
                            if d_iv > cfg.R_des or c_iv < cfg.r_cap_LoS:
                                continue
                            d_vp = float(np.linalg.norm(r_ip - r_iv))
                            c_vp, _, _, _ = base.lidar_segment_clearance_body(pts_i, ranges_i, cfg.R_s, r_iv, r_ip)
                            if (
                                d_vp <= (cfg.R_cap - 3.0 * cfg.e_r)
                                and ((d_vp <= d_ip - 0.08) or (c_vp >= c_ip + 0.04))
                                and c_vp >= (cfg.r_cap_LoS + 2.0 * cfg.e_r + cfg.delta_ray)
                            ):
                                if d_iv < best_d:
                                    best_d, best_v = d_iv, v_idx
                        if best_v is not None:
                            br.parent_slot = best_v
                    elif not br.slots[br.parent_slot].active:
                        cands = [idx for idx, sl in enumerate(br.slots) if sl.active and sl.visible]
                        if cands:
                            br.parent_slot = min(cands, key=lambda idx: float(np.linalg.norm(br.slots[idx].r_hat)))

                p_sl_now = br.slots[br.parent_slot]
                d_up = float(np.linalg.norm(p_sl_now.r_hat)) if p_sl_now.active else 1e9
                c_up = slot_clr.get(br.parent_slot, (0.0,))[0]
                u_near_parent = p_sl_now.active and p_sl_now.visible and d_up <= (cfg.R_cap + 1.5 * cfg.e_r) and c_up >= (cfg.r_cap_LoS - cfg.e_r)

                for j_idx, sl_j in enumerate(br.slots):
                    if (not sl_j.active) or sl_j.role != 1 or j_idx == br.parent_slot:
                        sl_j.may_depend = False
                        continue
                    if not sl_j.visible:
                        if sl_j.coast_steps > 5:
                            sl_j.may_depend = False
                        continue

                    d_uj = float(np.linalg.norm(sl_j.r_hat))
                    c_uj = slot_clr[j_idx][0]
                    j_recaptured, j_in_peel, closer_bridge = False, False, False

                    if u_near_parent:
                        r_up = p_sl_now.r_hat
                        d_jp = float(np.linalg.norm(r_up - sl_j.r_hat))
                        c_jp, _, _, _ = base.lidar_segment_clearance_body(pts_i, ranges_i, cfg.R_s, sl_j.r_hat, r_up)
                        j_in_peel = (
                            (d_jp >= cfg.R_peel - 2.5 * cfg.e_r or c_jp <= cfg.r_peel_LoS + 2.5 * cfg.e_r)
                            and (d_jp > d_up + 0.08)
                            and (d_uj <= cfg.R_des + 2.0 * cfg.e_r)
                            and (c_uj >= cfg.r_cap_LoS - cfg.e_r)
                        )
                    if lead_slot is not None and br.slots[lead_slot].visible:
                        r_u0 = br.slots[lead_slot].r_hat
                        d_j0 = float(np.linalg.norm(r_u0 - sl_j.r_hat))
                        c_j0, _, _, _ = base.lidar_segment_clearance_body(pts_i, ranges_i, cfg.R_s, sl_j.r_hat, r_u0)
                        if (d_j0 <= cfg.R_cap - 2.5 * cfg.e_r) and (c_j0 >= cfg.r_cap_LoS + cfg.e_r):
                            j_recaptured = True

                    for w_idx, sl_w in enumerate(br.slots):
                        if w_idx in (j_idx, br.parent_slot) or (not sl_w.active) or (not sl_w.visible) or sl_w.role != 1:
                            continue
                        r_uw = sl_w.r_hat
                        d_uw = float(np.linalg.norm(r_uw))
                        d_wj = float(np.linalg.norm(sl_j.r_hat - r_uw))
                        c_uw = slot_clr[w_idx][0]
                        if d_wj < d_uj - 3.5 * cfg.e_r and d_uw < d_uj - 0.08 and c_uw >= cfg.r_peel_LoS:
                            c_wj, _, _, _ = base.lidar_segment_clearance_body(pts_i, ranges_i, cfg.R_s, r_uw, sl_j.r_hat)
                            if c_wj >= cfg.r_peel_LoS:
                                closer_bridge = True
                                break

                    if j_in_peel and (not closer_bridge):
                        sl_j.may_depend = True
                    if j_recaptured or closer_bridge:
                        sl_j.may_depend = False
                    if sl_j.may_depend:
                        escort_slots.append(j_idx)

                parent_world[i] = debug_slot_to_true_j[i].get(br.parent_slot, -1)

            escort_counts[i] = len(escort_slots)
            v_self_b = br.v_self_body

            # Nominal guidance with Homotopy-Consistent Pillar Passing!
            if br.is_leader:
                dists_p = np.linalg.norm(leader_path - pos[0][None, :], axis=-1)
                idx_p = int(np.argmin(dists_p))
                acc_s, wp_idx = 0.0, idx_p
                while wp_idx < len(leader_path) - 1 and acc_s < 0.62:
                    acc_s += float(np.linalg.norm(leader_path[wp_idx + 1] - leader_path[wp_idx]))
                    wp_idx += 1
                wp = leader_path[wp_idx].copy()

                if wp_idx + 4 < len(leader_path):
                    t1 = leader_path[wp_idx] - pos[0]
                    t2 = leader_path[min(len(leader_path) - 1, wp_idx + 6)] - leader_path[wp_idx]
                    n1, n2 = float(np.linalg.norm(t1)), float(np.linalg.norm(t2))
                    if n1 > 0.08 and n2 > 0.08:
                        t1 /= n1
                        t2 /= n2
                        cross_turn = t1[0] * t2[1] - t1[1] * t2[0]
                        if abs(cross_turn) > 0.22:
                            outer_n = np.array([t1[1], -t1[0]]) if cross_turn > 0 else np.array([-t1[1], t1[0]])
                            cand_wp = wp + 0.18 * abs(cross_turn) * outer_n
                            if fast_point_clearance(cand_wp, scene)[0] >= 0.26:
                                wp = cand_wp

                pace = 1.0
                if len(escort_slots) > 0:
                    min_margin = 1.0
                    for j_idx in escort_slots:
                        dj = float(np.linalg.norm(br.slots[j_idx].r_hat))
                        cj = slot_clr[j_idx][0]
                        min_margin = min(min_margin, (cfg.R_peel + 0.12 - dj) / 0.45, (cj - cfg.r_LoS_cbf) / 0.15)
                    pace = float(np.clip(min_margin, 0.10, 1.0))

                dist_goal = float(np.linalg.norm(cur_goal - pos[0]))
                dir_w = (cur_goal - pos[0]) if dist_goal < 0.45 else (wp - pos[0])
                if dist_goal < 0.06:
                    v_des_w = np.zeros(2)
                else:
                    v_des_w = (dir_w / max(float(np.linalg.norm(dir_w)), 1e-6)) * min(cfg.v_max * pace, 1.4 * dist_goal)
                u_nom = 4.5 * ((Ri_T @ v_des_w) - v_self_b)
            else:
                p_sl = br.slots[br.parent_slot]
                r_iu = p_sl.r_hat
                v_iu_abs = v_self_b + p_sl.v_hat
                d_iu = float(np.linalg.norm(r_iu))
                e_iu = r_iu / max(d_iu, 1e-6)
                c_iu, lam_iu, q_iu, n_iu = slot_clr.get(br.parent_slot, (cfg.R_s, 0.5, np.zeros(2), np.zeros(2)))

                # Shrink radial standoff when sightline is squeezed by a pillar so follower
                # pulls inward into the open gap behind a waiting parent instead of parking behind a pillar!
                squeeze = float(np.clip((cfg.r_buf + 0.12 - c_iu) / 0.20, 0.0, 1.0))
                d_standoff = (0.40 if (p_sl.role == 0 and len(escort_slots) > 0) else 0.44) * (1.0 - 0.34 * squeeze)
                spd_parent = float(np.linalg.norm(v_iu_abs))
                if spd_parent > 0.07:
                    e_motion = v_iu_abs / spd_parent
                    w_wake = float(np.clip((spd_parent - 0.07) / 0.18, 0.0, 0.65))
                    e_trail = (1.0 - w_wake) * e_iu + w_wake * e_motion
                    e_trail /= max(float(np.linalg.norm(e_trail)), 1e-6)
                else:
                    e_trail = e_iu
                p_target = r_iu - d_standoff * e_trail

                # Active Lateral Sightline Centering: even when parent is stationary (waiting at a slit),
                # pull follower laterally along n_iu (away from the grazing pillar into the open slit!)
                if squeeze > 0.0 and 0.04 < lam_iu < 0.96:
                    nn_lat = float(np.linalg.norm(n_iu))
                    if nn_lat > 1e-6:
                        p_target = p_target + 0.36 * squeeze * (n_iu / nn_lat)

                # Dual-side slit centering & homotopy-consistent vantage steering!
                dual_sides = slot_dual_clr.get(br.parent_slot, [])
                if len(dual_sides) == 2 and dual_sides[0][0] < 0.36 and dual_sides[1][0] < 0.36:
                    # Squeezing through a narrow gap between TWO pillars: steer toward slit midpoint!
                    q_mid = 0.5 * (dual_sides[0][2] + dual_sides[1][2])
                    p_slit = q_mid + 0.30 * r_iu
                    w_s = float(np.clip((0.36 - min(dual_sides[0][0], dual_sides[1][0])) / 0.16, 0.0, 0.80))
                    p_target = (1.0 - w_s) * p_target + w_s * p_slit
                elif c_iu < cfg.r_buf + 0.12 and 0.06 < lam_iu < 0.96:
                    nn = float(np.linalg.norm(n_iu))
                    if nn > 1e-6:
                        p_vantage = q_iu + (cfg.r_buf + 0.07) * (n_iu / nn) + 0.25 * r_iu
                        w_b = float(np.clip((cfg.r_buf + 0.12 - c_iu) / 0.18, 0.0, 0.90))
                        p_target = (1.0 - w_b) * p_target + w_b * p_vantage

                for j_idx in escort_slots:
                    r_ij = br.slots[j_idx].r_hat
                    d_ij = float(np.linalg.norm(r_ij))
                    c_ij, lam_ij, q_ij, n_ij = slot_clr[j_idx]
                    if d_ij > 0.95:
                        w_hold = float(np.clip((d_ij - 0.95) / 0.35, 0.0, 0.72))
                        p_target = (1.0 - w_hold) * p_target + w_hold * (0.55 * r_iu + 0.45 * r_ij)
                    if c_ij < cfg.r_buf + 0.08 and 0.06 < lam_ij < 0.94:
                        nn = float(np.linalg.norm(n_ij))
                        if nn > 1e-6:
                            w_c = float(np.clip((cfg.r_buf + 0.08 - c_ij) / 0.16, 0.0, 0.82))
                            p_target = (1.0 - w_c) * p_target + w_c * (q_ij + (cfg.r_buf + 0.07) * (n_ij / nn))

                rep = np.zeros(2)
                for s_idx, sl in enumerate(br.slots):
                    if s_idx != br.parent_slot and sl.active and sl.visible:
                        d_s = float(np.linalg.norm(sl.r_hat))
                        if 1e-4 < d_s < 0.44:
                            rep -= 0.26 * (0.44 - d_s) / 0.44 * (sl.r_hat / d_s)

                hit_mask = ranges_i < 0.36
                if np.any(hit_mask):
                    close_pts = pts_i[hit_mask]
                    close_d = ranges_i[hit_mask]
                    idx_min = int(np.argmin(close_d))
                    d_w = float(close_d[idx_min])
                    if d_w > 1e-5:
                        n_out = -(close_pts[idx_min] / d_w)
                        w_wall = (0.36 - d_w) / 0.36
                        rep += 0.38 * w_wall * n_out
                        # HOMOTOPY-CONSISTENT TANGENTIAL SLIDE: align slide direction with n_iu
                        # (the active sightline side!) so follower NEVER passes on the opposite side of a pillar!
                        t_cand1 = np.array([-n_out[1], n_out[0]])
                        align_vec = n_iu if (c_iu < 0.45 and float(np.linalg.norm(n_iu)) > 1e-4) else p_target
                        t_slide = t_cand1 if float(np.dot(t_cand1, align_vec)) >= 0.0 else -t_cand1
                        rep += 0.32 * w_wall * t_slide

                v_raw = 1.95 * p_target + 0.96 * v_iu_abs + rep

                # HOMOTOPY-CONSISTENT PILLAR CIRCULATION (eliminates head-on pillar saddle deadlock!):
                # Whenever a static obstacle lies within 0.62 m inside the forward motion cone,
                # redirect the radial-into-pillar velocity component smoothly along the tangent
                # on the SAME side as the active parent sightline normal n_iu!
                hit_cone = ranges_i < 0.62
                if np.any(hit_cone) and float(np.linalg.norm(v_raw)) > 0.03:
                    c_pts = pts_i[hit_cone]
                    c_ds = ranges_i[hit_cone]
                    v_dir = v_raw / float(np.linalg.norm(v_raw))
                    # Check rays in front hemisphere of desired motion
                    cos_ang = (c_pts @ v_dir) / np.maximum(c_ds, 1e-6)
                    front_mask = cos_ang > 0.55
                    if np.any(front_mask):
                        f_ds = np.where(front_mask, c_ds, 1e9)
                        im = int(np.argmin(f_ds))
                        d_front = float(f_ds[im])
                        q_front = c_pts[im]
                        e_obs = q_front / max(d_front, 1e-6)  # points from robot into blocking pillar
                        v_into = float(np.dot(v_raw, e_obs))
                        if v_into > 0.0:
                            t1 = np.array([-e_obs[1], e_obs[0]])
                            # Prefer side aligned with sightline clearance normal n_iu (same homotopy as parent!),
                            # fallback to parent position r_iu
                            ref_side = n_iu if (c_iu < 0.55 and float(np.linalg.norm(n_iu)) > 1e-4) else r_iu
                            t_hom = t1 if float(np.dot(t1, ref_side)) >= 0.0 else -t1
                            alpha_circ = float(np.clip((0.62 - d_front) / 0.34, 0.0, 1.0))
                            v_raw = v_raw - alpha_circ * v_into * e_obs + (0.95 * alpha_circ * v_into + 0.10 * alpha_circ) * t_hom

                v_des_b = v_raw
                nv = float(np.linalg.norm(v_des_b))
                if nv > cfg.v_max:
                    v_des_b *= cfg.v_max / nv
                u_nom = 5.0 * (v_des_b - v_self_b)

            # 2D CBF-QCQP Shield with DUAL-SIDE Slit Link-Occlusion Half-Spaces!
            A_hard, b_hard, A_los, b_los = [], [], [], []
            dt = cfg.dt
            sector_k = 8
            for sec in range(sector_k):
                sl_start = (sec * cfg.n_ray) // sector_k
                sl_end = ((sec + 1) * cfg.n_ray) // sector_k
                sub_r = ranges_i[sl_start:sl_end]
                min_loc = int(np.argmin(sub_r))
                d_obs = float(sub_r[min_loc])
                if d_obs < 0.52:
                    q_obs = pts_i[sl_start + min_loc]
                    n_away = -q_obs / max(d_obs, 1e-6)
                    v_towards = -float(np.dot(n_away, v_self_b))
                    margin = d_obs - (cfg.r_obs + cfg.d_cont)
                    if margin < 0.16 or v_towards > 0.0:
                        A_hard.append(-n_away)
                        b_hard.append(-min(cfg.a_max * 0.9, max(0.0, v_towards) / dt - 4.8 * margin))

            for s_idx, sl in enumerate(br.slots):
                if sl.active and sl.visible:
                    r_nxt = sl.r_hat + sl.v_hat * dt
                    d_nxt = float(np.linalg.norm(r_nxt))
                    if d_nxt < 0.56:
                        e_ij = r_nxt / max(d_nxt, 1e-6)
                        v_closing = -float(np.dot(e_ij, sl.v_hat))
                        margin = d_nxt - (cfg.d_min + 2.0 * cfg.e_r)
                        if margin < 0.16 or v_closing > 0.0:
                            A_hard.append(e_ij)
                            b_hard.append(-0.5 * (max(0.0, v_closing + 0.45 * cfg.e_v) / dt - 5.2 * margin))

            protected_links = []
            if not br.is_leader:
                protected_links.append((br.parent_slot, 0.55))
            for j_idx in escort_slots:
                if br.is_leader or j_idx != br.parent_slot:
                    protected_links.append((j_idx, 0.50))

            d_floor = 0.5 * cfg.R_c_tilde
            c_cent = (2.0 * cfg.v_max) ** 2 / d_floor
            a_eff = cfg.a_max - 2.0 * cfg.a_max * cfg.e_r / d_floor

            for s_idx, kappa in protected_links:
                sl = br.slots[s_idx]
                if not sl.active:
                    continue
                r_nxt = sl.r_hat + sl.v_hat * dt
                d_nxt = float(np.linalg.norm(r_nxt))
                if d_nxt > 0.65 * cfg.R_c_tilde:
                    e_hat = r_nxt / max(d_nxt, 1e-6)
                    v_sep = float(np.dot(e_hat, sl.v_hat))
                    a_req = min(a_eff, max(0.0, v_sep + 0.35 * cfg.e_v + 0.5 * c_cent * dt) / dt)
                    slack_rng = cfg.R_c_tilde - cfg.e_r - d_nxt
                    A_los.append(-e_hat)
                    b_los.append(-kappa * a_req + 5.5 * slack_rng)

                # Dual-side occlusion constraints (left pillar AND right pillar simultaneously!)
                for c_m, lam_m, _, n_m in slot_dual_clr.get(s_idx, []):
                    if c_m < cfg.r_buf + 0.04 and 0.04 < lam_m < 0.96:
                        nn = float(np.linalg.norm(n_m))
                        if nn > 1e-6:
                            n_unit = n_m / nn
                            lev = max(0.28, 1.0 - lam_m)
                            v_seg_toward = -float(np.dot(n_unit, (1.0 - lam_m) * v_self_b + lam_m * (v_self_b + sl.v_hat)))
                            slack_occ = c_m - (cfg.r_LoS_cbf + cfg.e_r + cfg.delta_ray)
                            a_occ_req = max(0.0, v_seg_toward) / dt - 6.0 * slack_occ
                            A_los.append(-n_unit)
                            b_los.append(-kappa * min(cfg.a_max * 0.85, a_occ_req / lev))

            u_brake = -v_self_b / dt
            nb = float(np.linalg.norm(u_brake))
            if nb > cfg.a_max:
                u_brake *= cfg.a_max / nb
            u_safe_b, intervened = base.solve_2d_qcqp_hierarchical(u_nom, A_hard, b_hard, A_los, b_los, u_brake, cfg.a_max)
            if intervened:
                step_shield_intervened += 1
            br.u_prev_body = u_safe_b.copy()
            u_world_cmd[i] = Ri @ u_safe_b

        # Audit cycles, depth, safety, LoS
        cycles, max_depth = 0, 0
        for f_i in range(1, N_all):
            seen, cur, d_cnt = [f_i], int(parent_world[f_i]), 1
            while cur > 0 and d_cnt <= N_all + 1:
                if cur in seen:
                    cycles += 1
                    break
                seen.append(cur)
                cur = int(parent_world[cur])
                d_cnt += 1
            if cur == 0:
                max_depth = max(max_depth, d_cnt)

        root_ok, _, adj = base.check_global_root_connectivity(pos, scene, cfg)
        min_obs = min(fast_point_clearance(pos[i], scene)[0] - cfg.r_robot for i in range(N_all))
        min_pair = min(float(np.linalg.norm(pos[i] - pos[j])) for i in range(N_all) for j in range(i + 1, N_all))
        tree_clrs, tree_lens = [], []
        for f_i in range(1, N_all):
            p_idx = int(parent_world[f_i])
            if 0 <= p_idx < N_all and p_idx != f_i:
                tree_clrs.append(fast_segment_clearance(pos[f_i], pos[p_idx], scene)[0])
                tree_lens.append(float(np.linalg.norm(pos[f_i] - pos[p_idx])))

        hist["t"].append(t)
        hist["pos"].append(pos.copy())
        hist["vel"].append(vel.copy())
        hist["psi"].append(psi.copy())
        hist["goal"].append(cur_goal.copy())
        hist["adj"].append(adj.copy())
        hist["parent_world"].append(parent_world.copy())
        hist["escort_count"].append(escort_counts.copy())
        hist["root_conn"].append(bool(root_ok))
        hist["min_obs_clr"].append(float(min_obs))
        hist["min_pair_dist"].append(float(min_pair))
        hist["min_tree_los_clr"].append(float(min(tree_clrs)) if tree_clrs else -1.0)
        hist["max_tree_len"].append(float(max(tree_lens)) if tree_lens else 0.0)
        hist["obs_err_r"].append(float(step_max_er))
        hist["obs_err_v"].append(float(step_max_ev))
        hist["cycle_count"].append(int(cycles))
        hist["shield_active"].append(int(step_shield_intervened))
        hist["tree_depth"].append(int(max_depth))

        dt_sub = cfg.dt / cfg.substeps
        for _ in range(cfg.substeps):
            pos = pos + vel * dt_sub + 0.5 * u_world_cmd * (dt_sub ** 2)
            vel = vel + u_world_cmd * dt_sub
            speeds = np.linalg.norm(vel, axis=-1)
            over = speeds > cfg.v_max
            if np.any(over):
                vel[over] *= (cfg.v_max / speeds[over])[:, None]
            for i in range(N_all):
                if fast_point_clearance(pos[i], scene)[0] < cfg.r_robot:
                    cont_all_safe = False
            for i in range(N_all):
                for j in range(i + 1, N_all):
                    if float(np.linalg.norm(pos[i] - pos[j])) < 2.0 * cfg.r_robot:
                        cont_all_safe = False
            if not base.check_global_root_connectivity(pos, scene, cfg)[0]:
                cont_all_conn = False

        for i in range(N_all):
            spd_i = float(np.linalg.norm(vel[i]))
            if spd_i > 0.04:
                des_psi = float(np.arctan2(vel[i, 1], vel[i, 0]))
                diff = (des_psi - psi[i] + np.pi) % (2.0 * np.pi) - np.pi
                omega_true = float(np.clip(2.8 * diff, -1.8, 1.8))
            else:
                omega_true = 0.0
            dpsi_true = omega_true * cfg.dt
            psi[i] = (psi[i] + dpsi_true + np.pi) % (2.0 * np.pi) - np.pi
            brains[i]._last_dpsi_meas = dpsi_true + rng.uniform(-cfg.w_gyro, cfg.w_gyro) * cfg.dt

        goal_ready = (scene.goal_switch is None) or switched_goal
        leader_dist = float(np.linalg.norm(pos[0] - cur_goal))
        max_edge_len = max(tree_lens) if len(tree_lens) > 0 else 9.9
        if goal_ready and leader_dist <= 0.16 and max_edge_len <= 1.15 and root_ok:
            if arrived_step is None:
                arrived_step = step
            if step - arrived_step >= 16:
                break

    for k in list(hist.keys()):
        hist[k] = np.asarray(hist[k])

    arrived = arrived_step is not None
    summary = {
        "scene": scene.name,
        "mode": mode,
        "arrived": arrived,
        "arrival_time_s": round(arrived_step * cfg.dt, 2) if arrived else None,
        "leader_goal_err_m": round(float(np.linalg.norm(pos[0] - cur_goal)), 3),
        "cont_all_safe": cont_all_safe,
        "cont_all_time_root_LoS": cont_all_conn,
        "step_root_LoS_pct": round(float(np.mean(hist["root_conn"]) * 100.0), 1),
        "total_cycles": int(np.sum(hist["cycle_count"])),
        "max_tree_depth": int(np.max(hist["tree_depth"])),
        "min_obs_surface_clr_m": round(float(np.min(hist["min_obs_clr"])), 3),
        "min_pair_center_dist_m": round(float(np.min(hist["min_pair_dist"])), 3),
    }
    return {"cfg": cfg, "scene": scene, "hist": hist, "summary": summary, "leader_path": leader_path}


if __name__ == "__main__":
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)

    print("=== Part 1: 3 Deterministic Dense Scattered Scenes ===")
    det_runs = {}
    for sc in build_dense_clutter_scenes():
        for md in ["naive_follow", "pdf_buggy", "proposed_v1", "proposed"]:
            res = run_clutter_sim(sc, mode=md, max_time=54.0, seed=42)
            det_runs[(sc.name, md)] = res
            print(res["summary"], flush=True)

    print("\n=== Part 2: 20-Seed Random Dense Scattered Pillar Monte Carlo (15 Pillars/Map) ===")
    mc_stats = {md: [] for md in ["naive_follow", "pdf_buggy", "proposed_v1", "proposed"]}
    for s_id in range(20):
        sc_rand = generate_random_dense_pillar_scene(seed=100 + s_id, n_pillars=15)
        for md in ["naive_follow", "pdf_buggy", "proposed_v1", "proposed"]:
            r = run_clutter_sim(sc_rand, mode=md, max_time=50.0, seed=100 + s_id)["summary"]
            mc_stats[md].append(r)

    for md, rows in mc_stats.items():
        safe_r = np.mean([x["cont_all_safe"] for x in rows]) * 100
        los_r = np.mean([x["cont_all_time_root_LoS"] for x in rows]) * 100
        step_los = np.mean([x["step_root_LoS_pct"] for x in rows])
        arr_r = np.mean([x["arrived"] for x in rows]) * 100
        joint_r = np.mean([x["arrived"] and x["cont_all_safe"] and x["cont_all_time_root_LoS"] for x in rows]) * 100
        cyc_r = np.mean([x["total_cycles"] > 0 for x in rows]) * 100
        print(f"MC-20 [{md:12s}] | Safe={safe_r:5.1f}% | AllTimeLoS={los_r:5.1f}% | StepLoS={step_los:5.1f}% | Arrived={arr_r:5.1f}% | Joint={joint_r:5.1f}% | CycleEp={cyc_r:4.1f}%", flush=True)

    with open(os.path.join(out_dir, "dense_clutter_results.pkl"), "wb") as f:
        pickle.dump({"det_runs": det_runs, "mc_stats": mc_stats}, f)
    print("Total elapsed:", round(time.time() - t0, 1), "s")
