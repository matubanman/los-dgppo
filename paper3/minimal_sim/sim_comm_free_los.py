#!/usr/bin/env python3
"""Minimal closed-loop verification of Communication-Free Heterogeneous Visual
Leader-Follower Navigation with Global LoS Connectivity.

Strict zero-cheating physical enforcement:
  1. Robot 0 (Leader): has global obstacle map + receives operator goal p_goal.
     Sends ZERO wireless messages to followers.
  2. Robots 1..N (Ordinary Followers):
     - NO map, NO goal p_goal, NO global coordinates, NO compass!
     - Each follower i operates strictly in its own instantaneous body frame
       F_{i,k}^{body} with unknown initial orientation psi_{i,0} in [-pi, pi]
       and noisy single-step gyro yaw increment dpsi_{i,k}.
     - Camera detections of currently visible teammates are RANDOMLY SHUFFLED
       every step and carry ONLY noisy body-frame 2D relative position y_m and
       binary semantic class role_m in {0: Leader, 1: Follower} (zero IDs!).
     - Local anonymous multi-target tracker associates detections purely via
       predicted kinematic proximity, estimates relative velocity via the
       instantaneous body-frame observer (Proposition 1), runs the repaired
       Exclusive-RWPC topology automaton (Theorem 1), and filters control
       through an exact 2D bilateral CBF-QCQP safety shield (Theorem 2).
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple
import heapq
from itertools import permutations
import numpy as np


def exact_small_assignment(cost_mat: np.ndarray) -> Tuple[List[int], List[int]]:
    """Exact min-cost bipartite assignment for small anonymous track matrices (N <= 8)."""
    nr, nc = cost_mat.shape
    if nr <= nc:
        best_c, best_p = 1e18, None
        rows = list(range(nr))
        for perm in permutations(range(nc), nr):
            c = sum(float(cost_mat[r, col]) for r, col in zip(rows, perm))
            if c < best_c:
                best_c, best_p = c, list(perm)
        return rows, best_p
    else:
        cols, r_perm = exact_small_assignment(cost_mat.T)
        return r_perm, cols


# =============================================================================
# 1. Analytical 2D Geometry (Rectangles + Circles, Raycasting & Segment LoS)
# =============================================================================

@dataclass
class Scene2D:
    name: str
    bounds: Tuple[float, float, float, float]  # xmin, xmax, ymin, ymax
    rects: np.ndarray   # (M_r, 4): [cx, cy, hx, hy] axis-aligned half-extents
    circles: np.ndarray # (M_c, 3): [cx, cy, rad]
    starts: np.ndarray  # (N_all, 2)
    goal: np.ndarray    # (2,)
    goal_switch: Tuple[float, np.ndarray] = None  # optional (t_switch, new_goal)


def point_to_scene_clearance(p: np.ndarray, scene: Scene2D) -> Tuple[float, np.ndarray]:
    """Signed distance from point p (2,) to nearest static obstacle + closest point q*."""
    best_d = 1e9
    best_q = np.zeros(2)

    # Outer arena boundary walls
    xmin, xmax, ymin, ymax = scene.bounds
    wall_cands = [
        (p[0] - xmin, np.array([xmin, p[1]])),
        (xmax - p[0], np.array([xmax, p[1]])),
        (p[1] - ymin, np.array([p[0], ymin])),
        (ymax - p[1], np.array([p[0], ymax])),
    ]
    for d, q in wall_cands:
        if d < best_d:
            best_d, best_q = float(d), q

    # Axis-aligned rectangular obstacles
    for cx, cy, hx, hy in scene.rects:
        dx = p[0] - cx
        dy = p[1] - cy
        ox = abs(dx) - hx
        oy = abs(dy) - hy
        if ox > 0.0 or oy > 0.0:
            qx = cx + np.clip(dx, -hx, hx)
            qy = cy + np.clip(dy, -hy, hy)
            q = np.array([qx, qy])
            d = float(np.linalg.norm(p - q))
        else:
            # Inside rectangle
            if ox > oy:
                qx = cx + (hx if dx >= 0 else -hx)
                qy = p[1]
                d = float(ox)
            else:
                qx = p[0]
                qy = cy + (hy if dy >= 0 else -hy)
                d = float(oy)
            q = np.array([qx, qy])
        if d < best_d:
            best_d, best_q = d, q

    # Circular pillars
    for cx, cy, rad in scene.circles:
        c = np.array([cx, cy])
        v = p - c
        nv = float(np.linalg.norm(v))
        if nv > 1e-9:
            q = c + rad * (v / nv)
        else:
            q = c + np.array([rad, 0.0])
        d = nv - rad
        if d < best_d:
            best_d, best_q = d, q

    return best_d, best_q


def pt_to_seg_closest(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, float, np.ndarray]:
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-12:
        return float(np.linalg.norm(p - a)), 0.0, a.copy()
    lam = float(np.clip(np.dot(p - a, ab) / ab2, 0.0, 1.0))
    proj = a + lam * ab
    return float(np.linalg.norm(p - proj)), lam, proj


def seg_to_seg_closest(a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Exact minimum distance between two 2D segments [a1,b1] and [a2,b2].
    Returns (dist, lam1_on_seg1, pt_on_seg1, pt_on_seg2).
    """
    # Check orientation / intersection first
    d1 = b1 - a1
    d2 = b2 - a2
    r = a1 - a2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))

    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(a1 - a2)), 0.0, a1.copy(), a2.copy()
    if a <= 1e-12:
        dist, _, q2 = pt_to_seg_closest(a1, a2, b2)
        return dist, 0.0, a1.copy(), q2
    c = float(np.dot(d1, r))
    if e <= 1e-12:
        dist, s, q1 = pt_to_seg_closest(a2, a1, b1)
        return dist, s, q1, a2.copy()

    b = float(np.dot(d1, d2))
    denom = a * e - b * b

    # Also test exact 2D segment intersection via cross products
    def cross2(u, v):
        return u[0] * v[1] - u[1] * v[0]

    cr = cross2(d1, d2)
    if abs(cr) > 1e-12:
        t_int = cross2(a2 - a1, d2) / cr
        u_int = cross2(a2 - a1, d1) / cr
        if 0.0 <= t_int <= 1.0 and 0.0 <= u_int <= 1.0:
            p_int = a1 + t_int * d1
            return 0.0, float(t_int), p_int, p_int

    if denom != 0.0:
        s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0))
    else:
        s = 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t = 0.0
        s = float(np.clip(-c / a, 0.0, 1.0))
    elif t > 1.0:
        t = 1.0
        s = float(np.clip((b - c) / a, 0.0, 1.0))

    p1 = a1 + s * d1
    p2 = a2 + t * d2
    return float(np.linalg.norm(p1 - p2)), s, p1, p2


def true_segment_obstacle_clearance(a: np.ndarray, b: np.ndarray, scene: Scene2D) -> Tuple[float, float, np.ndarray]:
    """Exact minimum clearance between segment [a, b] and all static obstacles.
    Returns (clearance_m, lambda_star in [0,1], q_obs_closest).
     clearance_m <= 0 means segment intersects an obstacle!
    """
    best_d = 1e9
    best_lam = 0.5
    best_q = 0.5 * (a + b)

    xmin, xmax, ymin, ymax = scene.bounds
    arena_edges = [
        (np.array([xmin, ymin]), np.array([xmin, ymax])),
        (np.array([xmax, ymin]), np.array([xmax, ymax])),
        (np.array([xmin, ymin]), np.array([xmax, ymin])),
        (np.array([xmin, ymax]), np.array([xmax, ymax])),
    ]
    for e1, e2 in arena_edges:
        d, lam, _, q2 = seg_to_seg_closest(a, b, e1, e2)
        if d < best_d:
            best_d, best_lam, best_q = d, lam, q2

    for cx, cy, hx, hy in scene.rects:
        # Check if midpoint or endpoint is inside rect
        if (abs(a[0] - cx) <= hx and abs(a[1] - cy) <= hy) or (abs(b[0] - cx) <= hx and abs(b[1] - cy) <= hy):
            return -0.01, 0.5, np.array([cx, cy])
        corners = [
            np.array([cx - hx, cy - hy]),
            np.array([cx + hx, cy - hy]),
            np.array([cx + hx, cy + hy]),
            np.array([cx - hx, cy + hy]),
        ]
        for k in range(4):
            d, lam, _, q2 = seg_to_seg_closest(a, b, corners[k], corners[(k + 1) % 4])
            if d < best_d:
                best_d, best_lam, best_q = d, lam, q2

    for cx, cy, rad in scene.circles:
        c = np.array([cx, cy])
        dc, lam, proj = pt_to_seg_closest(c, a, b)
        d = dc - rad
        nv = float(np.linalg.norm(proj - c))
        q2 = c + rad * ((proj - c) / nv) if nv > 1e-9 else c + np.array([rad, 0.0])
        if d < best_d:
            best_d, best_lam, best_q = d, lam, q2

    return best_d, best_lam, best_q


def cast_lidar_rays_world(pos: np.ndarray, psi: float, n_ray: int, r_max: float, scene: Scene2D) -> Tuple[np.ndarray, np.ndarray]:
    """Analytical 2D LiDAR raycast against static scene obstacles.
    Returns:
      ranges: (n_ray,) hit distance in [0, r_max]
      pts_body: (n_ray, 2) hit coordinates in robot's instantaneous body frame!
    """
    angles_body = np.linspace(0.0, 2.0 * np.pi, n_ray, endpoint=False)
    angles_world = angles_body + psi
    dirs_w = np.stack([np.cos(angles_world), np.sin(angles_world)], axis=-1)  # (n_ray, 2)
    ranges = np.full(n_ray, r_max, dtype=float)

    xmin, xmax, ymin, ymax = scene.bounds
    # Arena bounds
    for axis, val in [(0, xmin), (0, xmax), (1, ymin), (1, ymax)]:
        d = dirs_w[:, axis]
        mask = np.abs(d) > 1e-9
        t = np.where(mask, (val - pos[axis]) / np.where(mask, d, 1.0), 1e9)
        valid = (t > 0.0) & (t < ranges)
        ranges = np.where(valid, t, ranges)

    # Rectangles (slab method)
    for cx, cy, hx, hy in scene.rects:
        bmin = np.array([cx - hx, cy - hy])
        bmax = np.array([cx + hx, cy + hy])
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), 1e12 * np.sign(dirs_w + 1e-16))
        t1 = (bmin - pos) * inv_d
        t2 = (bmax - pos) * inv_d
        tmin = np.maximum(np.minimum(t1[:, 0], t2[:, 0]), np.minimum(t1[:, 1], t2[:, 1]))
        tmax = np.minimum(np.maximum(t1[:, 0], t2[:, 0]), np.maximum(t1[:, 1], t2[:, 1]))
        hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin < ranges)
        t_hit = np.where(tmin >= 0.0, tmin, tmax)
        valid = hit & (t_hit >= 0.0) & (t_hit < ranges)
        ranges = np.where(valid, t_hit, ranges)

    # Circles
    for cx, cy, rad in scene.circles:
        oc = pos - np.array([cx, cy])
        b = dirs_w @ oc
        c_val = float(np.dot(oc, oc) - rad * rad)
        disc = b * b - c_val
        mask = disc >= 0.0
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_hit = -b - sq
        valid = mask & (t_hit >= 0.0) & (t_hit < ranges)
        ranges = np.where(valid, t_hit, ranges)

    dirs_body = np.stack([np.cos(angles_body), np.sin(angles_body)], axis=-1)
    pts_body = ranges[:, None] * dirs_body
    return ranges, pts_body


def lidar_segment_clearance_body(
    pts_body: np.ndarray, ranges: np.ndarray, r_max: float, seg_a: np.ndarray, seg_b: np.ndarray
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Compute segment clearance to static LiDAR hit points (excluding max-range free rays).
    Returns (c_meas, lam_star, q_star_body, n_vec_body = proj - q_star_body).
    """
    hit_mask = ranges < (r_max - 1e-3)
    if not np.any(hit_mask):
        mid = 0.5 * (seg_a + seg_b)
        return r_max, 0.5, mid, np.zeros(2)

    hits = pts_body[hit_mask]  # (K, 2)
    ab = seg_b - seg_a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-10:
        diffs = hits - seg_a[None, :]
        dists = np.linalg.norm(diffs, axis=-1)
        idx = int(np.argmin(dists))
        q = hits[idx]
        return float(dists[idx]), 0.0, q, seg_a - q

    ap = hits - seg_a[None, :]
    lams = np.clip((ap @ ab) / ab2, 0.0, 1.0)
    projs = seg_a[None, :] + lams[:, None] * ab[None, :]
    dists = np.linalg.norm(projs - hits, axis=-1)
    idx = int(np.argmin(dists))
    q_star = hits[idx]
    lam_star = float(lams[idx])
    proj_star = projs[idx]
    return float(dists[idx]), lam_star, q_star, proj_star - q_star


# =============================================================================
# 2. Leader Map-Based Visibility-Corridor A* Planner (Leader ONLY!)
# =============================================================================

def plan_leader_corridor_path(start: np.ndarray, goal: np.ndarray, scene: Scene2D, res: float = 0.08) -> np.ndarray:
    """Grid A* on Leader's map with corridor-clearance cost penalty so Leader
    steers wide around corners and avoids tight dead-end squeezes.
    """
    xmin, xmax, ymin, ymax = scene.bounds
    xs = np.arange(xmin + res, xmax - res + 1e-6, res)
    ys = np.arange(ymin + res, ymax - res + 1e-6, res)
    nx, ny = len(xs), len(ys)

    clr_grid = np.zeros((nx, ny), dtype=float)
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            d, _ = point_to_scene_clearance(np.array([x, y]), scene)
            clr_grid[ix, iy] = d

    min_pass = 0.20  # robot radius 0.10 + safety margin 0.10
    sx = int(np.clip(round((start[0] - xs[0]) / res), 0, nx - 1))
    sy = int(np.clip(round((start[1] - ys[0]) / res), 0, ny - 1))
    gx = int(np.clip(round((goal[0] - xs[0]) / res), 0, nx - 1))
    gy = int(np.clip(round((goal[1] - ys[0]) / res), 0, ny - 1))

    pq = [(0.0, sx, sy)]
    g_cost = np.full((nx, ny), 1e12, dtype=float)
    g_cost[sx, sy] = 0.0
    parent = {}
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]

    while pq:
        f, x, y = heapq.heappop(pq)
        if (x, y) == (gx, gy):
            break
        if f > g_cost[x, y] + np.hypot(gx - x, gy - y) * res + 1e-6:
            continue
        for dx, dy, step_len in nbrs:
            nx_i, ny_i = x + dx, y + dy
            if 0 <= nx_i < nx and 0 <= ny_i < ny:
                c = clr_grid[nx_i, ny_i]
                if c < min_pass:
                    continue
                # Wide-corridor preference penalty when closer than 0.55 m to walls
                pen = 1.0 + 2.2 * max(0.0, 0.55 - c) / 0.55
                ng = g_cost[x, y] + step_len * res * pen
                if ng < g_cost[nx_i, ny_i]:
                    g_cost[nx_i, ny_i] = ng
                    parent[(nx_i, ny_i)] = (x, y)
                    h = np.hypot(gx - nx_i, gy - ny_i) * res
                    heapq.heappush(pq, (ng + h, nx_i, ny_i))

    pts = [goal.copy()]
    cur = (gx, gy)
    while cur in parent:
        pts.append(np.array([xs[cur[0]], ys[cur[1]]]))
        cur = parent[cur]
    pts.append(start.copy())
    pts.reverse()
    raw = np.array(pts)

    # Light Laplacian smoothing while keeping obstacle clearance >= 0.28 m
    sm = raw.copy()
    for _ in range(18):
        for k in range(1, len(sm) - 1):
            cand = 0.5 * sm[k] + 0.25 * (sm[k - 1] + sm[k + 1])
            d, _ = point_to_scene_clearance(cand, scene)
            if d >= 0.28:
                sm[k] = cand
    return sm


# =============================================================================
# 3. Exact 2D QCQP Safety Shield (Proposition 1 + Theorem 2)
# =============================================================================

@dataclass
class SysConfig:
    dt: float = 0.04
    substeps: int = 4
    v_max: float = 0.48
    a_max: float = 3.80
    r_robot: float = 0.10
    d_min: float = 0.25
    r_obs: float = 0.14
    r_LoS: float = 0.025
    r_LoS_cbf: float = 0.055
    r_buf: float = 0.28
    R_s: float = 2.00
    R_c: float = 1.68
    R_des: float = 1.20
    R_cap: float = 0.98
    R_peel: float = 1.20
    r_cap_LoS: float = 0.23
    r_peel_LoS: float = 0.16
    n_ray: int = 72
    w_p: float = 0.012        # camera position measurement noise bound (m)
    w_gyro: float = 0.015     # gyro angular rate noise bound (rad/s)
    alpha: float = 0.65
    beta: float = 0.30
    e_r: float = 0.0
    e_v: float = 0.0
    d_cont: float = 0.0
    R_c_tilde: float = 0.0
    delta_ray: float = 0.008


def precompute_observer_bounds(cfg: SysConfig, steps: int = 400) -> None:
    dt = cfg.dt
    A = np.array([[1.0 - cfg.alpha, (1.0 - cfg.alpha) * dt],
                  [-cfg.beta / dt, 1.0 - cfg.beta]])
    B_u = np.array([0.5 * (1.0 - cfg.alpha) * dt**2, (1.0 - 0.5 * cfg.beta) * dt])
    B_w = np.array([-cfg.alpha, -cfg.beta / dt])
    # Single-step gyro rotation disturbance bound at max sensing range R_s
    w_rot = cfg.w_gyro * dt * cfg.R_s
    e_r, e_v = 0.0, 0.0
    Ak = np.eye(2)
    for _ in range(steps):
        bu = Ak @ B_u
        bw = Ak @ B_w
        e_r += cfg.a_max * abs(bu[0]) + (cfg.w_p + w_rot) * abs(bw[0])
        e_v += cfg.a_max * abs(bu[1]) + (cfg.w_p + w_rot) * abs(bw[1])
        Ak = Ak @ A
    cfg.e_r = float(e_r)
    cfg.e_v = float(e_v)
    cfg.d_cont = float(cfg.v_max * dt + 0.5 * cfg.a_max * dt**2)
    cfg.R_c_tilde = float(cfg.R_c - 2.0 * cfg.d_cont)


def solve_2d_qcqp_hierarchical(
    u_nom: np.ndarray,
    A_hard: List[np.ndarray],
    b_hard: List[float],
    A_los: List[np.ndarray],
    b_los: List[float],
    u_brake: np.ndarray,
    a_max: float,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, bool]:
    """Exact 2D analytical QCQP solver with Pace-Backoff feasibility:
      1. First tries full constraint set (Collision Hard + Bilateral LoS + Disk ||u|| <= a_max).
      2. If corner geometry squeezes nominal motion, falls back cleanly toward
         synchronized zero-velocity braking u_brake inside Hard Collision CBFs!
    Returns (u_safe, intervened_bool).
    """
    def _solve_exact(u_target: np.ndarray, A_list: List[np.ndarray], b_list: List[float]):
        n_t = float(np.linalg.norm(u_target))
        u_disk = u_target * min(1.0, a_max / max(n_t, 1e-9))
        if len(A_list) == 0:
            return u_disk, True

        A = np.asarray(A_list, dtype=float)
        b = np.asarray(b_list, dtype=float)
        M = A.shape[0]
        cands = [u_target, u_disk]

        for m in range(M):
            am = A[m]
            aa = float(np.dot(am, am))
            if aa < 1e-12:
                continue
            # Orthogonal projection onto line a_m^T u = b_m
            cands.append(u_target - (( float(np.dot(am, u_target)) - b[m]) / aa) * am)
            # Line-circle intersections with ||u|| = a_max
            u0 = (b[m] / aa) * am
            rem = a_max * a_max - float(np.dot(u0, u0))
            if rem >= -1e-9:
                t_vec = np.array([-am[1], am[0]]) / np.sqrt(aa)
                s = np.sqrt(max(0.0, rem))
                cands.append(u0 + s * t_vec)
                cands.append(u0 - s * t_vec)

        # Pairwise line-line intersections
        for m in range(M):
            for l in range(m + 1, M):
                det = A[m, 0] * A[l, 1] - A[m, 1] * A[l, 0]
                if abs(det) > 1e-9:
                    ux = (b[m] * A[l, 1] - A[m, 1] * b[l]) / det
                    uy = (A[m, 0] * b[l] - b[m] * A[l, 0]) / det
                    cands.append(np.array([ux, uy]))

        C = np.asarray(cands, dtype=float)
        in_disk = np.sum(C * C, axis=-1) <= (a_max + eps) ** 2
        in_hs = np.all(C @ A.T <= b[None, :] + eps, axis=-1)
        feas = in_disk & in_hs
        if not np.any(feas):
            return None, False
        feas_C = C[feas]
        costs = np.sum((feas_C - u_target[None, :]) ** 2, axis=-1)
        return feas_C[int(np.argmin(costs))], True

    u_full, ok = _solve_exact(u_nom, A_hard + A_los, b_hard + b_los)
    if ok:
        intervened = float(np.linalg.norm(u_full - u_nom)) > 1e-3
        return u_full, intervened

    # Pace-Backoff: synchronize deceleration toward zero velocity while strictly
    # honoring hard collision avoidance + minimizing maximum LoS barrier residual
    u_hard, ok_h = _solve_exact(u_brake, A_hard, b_hard)
    if ok_h:
        # Blend search along disk inside A_hard to minimize max(A_los u - b_los)
        angles = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
        radii = [0.0, 0.35 * a_max, 0.7 * a_max, a_max]
        pts = [u_hard]
        for rad in radii:
            if rad == 0.0:
                pts.append(np.zeros(2))
            else:
                for ang in angles:
                    pts.append(np.array([rad * np.cos(ang), rad * np.sin(ang)]))
        P = np.asarray(pts)
        if len(A_hard) > 0:
            Ah = np.asarray(A_hard)
            bh = np.asarray(b_hard)
            valid = np.all(P @ Ah.T <= bh[None, :] + 1e-5, axis=-1)
            P = P[valid] if np.any(valid) else np.asarray([u_hard])
        if len(A_los) > 0:
            Al = np.asarray(A_los)
            bl = np.asarray(b_los)
            viol = np.max(P @ Al.T - bl[None, :], axis=-1) + 0.05 * np.sum((P - u_brake[None, :])**2, axis=-1)
            return P[int(np.argmin(viol))], True
        return u_hard, True

    n_b = float(np.linalg.norm(u_brake))
    return u_brake * min(1.0, a_max / max(n_b, 1e-9)), True


# =============================================================================
# 4. Anonymous Local Visual Tracker & Robot Controller State
# =============================================================================

@dataclass
class TrackSlot:
    active: bool = False
    role: int = 1               # 0 = Leader, 1 = Follower
    r_hat: np.ndarray = None    # (2,) in local body frame
    v_hat: np.ndarray = None    # (2,) in local body frame
    visible: bool = False
    coast_steps: int = 0
    may_depend: bool = False    # Escort latch (only used in RWPC modes)

    def __post_init__(self):
        if self.r_hat is None:
            self.r_hat = np.zeros(2)
        if self.v_hat is None:
            self.v_hat = np.zeros(2)


class LocalAgentBrain:
    """Strictly communication-free local onboard brain for Robot i."""

    def __init__(self, is_leader: bool, max_slots: int, cfg: SysConfig, mode: str):
        self.is_leader = is_leader
        self.cfg = cfg
        self.mode = mode  # "proposed", "pdf_buggy", "naive_follow"
        self.slots: List[TrackSlot] = [TrackSlot() for _ in range(max_slots)]
        self.parent_slot: int = 0   # For follower: index into self.slots!
        self.u_prev_body = np.zeros(2)
        self.v_self_body = np.zeros(2)

    def update_anonymous_observer(
        self,
        dpsi_meas: float,
        v_self_body: np.ndarray,
        shuffled_detections: List[Tuple[np.ndarray, int]],
    ) -> None:
        """Associate shuffled anonymous (y_body, role) camera detections to local
        track slots via Hungarian kinematic matching, then run Proposition 1
        instantaneous body-frame observer!
        """
        cfg = self.cfg
        dt = cfg.dt
        self.v_self_body = v_self_body.copy()
        c, s = np.cos(-dpsi_meas), np.sin(-dpsi_meas)
        R_rot = np.array([[c, -s], [s, c]])

        # 1. Predict existing active slots into current rotated body frame
        preds_r = []
        preds_v = []
        active_indices = []
        for idx, sl in enumerate(self.slots):
            if sl.active:
                r_p = R_rot @ (sl.r_hat + sl.v_hat * dt - 0.5 * self.u_prev_body * dt * dt)
                v_p = R_rot @ (sl.v_hat - self.u_prev_body * dt)
                sl.r_hat = r_p
                sl.v_hat = v_p
                preds_r.append(r_p)
                preds_v.append(v_p)
                active_indices.append(idx)

        # 2. Match anonymous detections (y_m, role_m) to active slots of same role
        matched_det = set()
        matched_slot = set()
        if len(active_indices) > 0 and len(shuffled_detections) > 0:
            cost_mat = np.full((len(active_indices), len(shuffled_detections)), 1e6, dtype=float)
            for row, s_idx in enumerate(active_indices):
                sl = self.slots[s_idx]
                for col, (y_m, role_m) in enumerate(shuffled_detections):
                    if role_m == sl.role:
                        d_pred = float(np.linalg.norm(y_m - sl.r_hat))
                        if d_pred < 0.45:  # kinematic gate
                            cost_mat[row, col] = d_pred
            r_ind, c_ind = exact_small_assignment(cost_mat)
            for row, col in zip(r_ind, c_ind):
                if cost_mat[row, col] < 0.45:
                    s_idx = active_indices[row]
                    y_m, _ = shuffled_detections[col]
                    sl = self.slots[s_idx]
                    if sl.visible:
                        innov = y_m - sl.r_hat
                        sl.r_hat = sl.r_hat + cfg.alpha * innov
                        sl.v_hat = sl.v_hat + (cfg.beta / dt) * innov
                    else:
                        # Re-acquired from short coast
                        innov = y_m - sl.r_hat
                        sl.r_hat = y_m.copy()
                        sl.v_hat = 0.5 * sl.v_hat + 0.5 * (innov / dt)
                    sl.visible = True
                    sl.coast_steps = 0
                    sl.vis_streak = getattr(sl, "vis_streak", 0) + 1
                    matched_slot.add(s_idx)
                    matched_det.add(col)

        # 3. Coast unmatched active slots briefly (up to 0.5 s = 12 steps), then deactivate
        for s_idx in active_indices:
            if s_idx not in matched_slot:
                sl = self.slots[s_idx]
                sl.visible = False
                sl.vis_streak = 0
                sl.coast_steps += 1
                sl.v_hat *= 0.88
                # Do NOT allow expired non-parent slots to linger and cause ID ghosts
                if sl.coast_steps > 12 and (self.is_leader or s_idx != self.parent_slot):
                    sl.active = False
                    sl.may_depend = False

        # 4. Spawn new track slots for unmatched detections
        for col, (y_m, role_m) in enumerate(shuffled_detections):
            if col not in matched_det:
                # If role_m == 0 (unique Leader), reuse any inactive or leader slot
                target_idx = None
                if role_m == 0:
                    for idx, sl in enumerate(self.slots):
                        if sl.active and sl.role == 0:
                            target_idx = idx
                            break
                if target_idx is None:
                    for idx, sl in enumerate(self.slots):
                        if not sl.active:
                            target_idx = idx
                            break
                if target_idx is not None:
                    sl = self.slots[target_idx]
                    sl.active = True
                    sl.role = role_m
                    sl.r_hat = y_m.copy()
                    sl.v_hat = np.zeros(2)
                    sl.visible = True
                    sl.coast_steps = 0
                    sl.may_depend = False


# =============================================================================
# 5. Closed-Loop Multi-Agent Simulator
# =============================================================================

def build_test_scenes() -> List[Scene2D]:
    """Three representative test scenes at LEAP 2.0 m physical scale."""
    # Scene 1: Overlapping Double-Baffle S-Corridor (2 blind 180-deg bends, zero start-to-goal LoS)
    s1 = Scene2D(
        name="DoubleBend_SCorridor",
        bounds=(-1.90, 1.90, -2.10, 2.10),
        rects=np.array([
            [-0.42, -0.58, 1.48, 0.13],  # lower baffle from left wall x=-1.90 to x=+1.06
            [ 0.42,  0.58, 1.48, 0.13],  # upper baffle from right wall x=+1.90 to x=-1.06 (0.64 m overlap!)
        ]),
        circles=np.zeros((0, 3)),
        starts=np.array([
            [-0.35, -1.45],  # Leader 0
            [-0.78, -1.52],  # Follower 1
            [-1.18, -1.55],  # Follower 2
            [-1.55, -1.50],  # Follower 3
        ]),
        goal=np.array([-1.25, 1.50]),
    )

    # Scene 2: 3-Turn Serpentine Maze (4 corridors, 3 blind baffles -> requires full 3-hop chain sliding!)
    s2 = Scene2D(
        name="ThreeTurn_Serpentine",
        bounds=(-2.10, 2.10, -2.60, 2.60),
        rects=np.array([
            [-0.48, -1.10, 1.62, 0.12],  # Baffle 1 (left, opens on right x in [1.14, 2.10])
            [ 0.48,  0.00, 1.62, 0.12],  # Baffle 2 (right, opens on left x in [-2.10, -1.14])
            [-0.48,  1.10, 1.62, 0.12],  # Baffle 3 (left, opens on right x in [1.14, 2.10])
        ]),
        circles=np.zeros((0, 3)),
        starts=np.array([
            [ 0.10, -1.95],  # Leader 0
            [-0.38, -2.00],  # Follower 1
            [-0.86, -2.02],  # Follower 2
            [-1.34, -1.98],  # Follower 3
        ]),
        goal=np.array([-1.25, 1.95]),
    )

    # Scene 3: Cul-de-Sac / Blind T-Junction with Mid-Run Dynamic Operator Goal Switch!
    s3 = Scene2D(
        name="BlindTJunction_GoalSwitch",
        bounds=(-2.20, 2.20, -2.00, 2.20),
        rects=np.array([
            [-1.39, -0.35, 0.81, 0.13],  # Left stem wall forming 1.16 m central vertical entry corridor x in [-0.58, +0.58]
            [ 1.39, -0.35, 0.81, 0.13],  # Right stem wall
            [ 0.00,  1.05, 0.95, 0.13],  # Central T-blocker forcing blind left/right split + hiding upper goals!
        ]),
        circles=np.array([
            [-1.62, 0.35, 0.15],
            [ 1.62, 0.35, 0.15],
        ]),
        starts=np.array([
            [ 0.00, -0.98],  # Leader 0
            [ 0.04, -1.36],  # Follower 1
            [-0.22, -1.66],  # Follower 2
            [ 0.22, -1.72],  # Follower 3
        ]),
        # Operator first sends Right-branch goal, then at t = 6.0 s dynamically switches to Left-upper goal!
        goal=np.array([ 1.58, 0.45]),
        goal_switch=(6.0, np.array([-0.35, 1.68])),
    )
    return [s1, s2, s3]


def check_global_root_connectivity(pos: np.ndarray, scene: Scene2D, cfg: SysConfig) -> Tuple[bool, int, np.ndarray]:
    """Ground-truth physical check (used ONLY by evaluator, NEVER by robots!):
    Returns (all_connected_to_0, n_connected, adj_matrix).
    """
    N = pos.shape[0]
    adj = np.zeros((N, N), dtype=bool)
    for i in range(N):
        for j in range(i + 1, N):
            d = float(np.linalg.norm(pos[j] - pos[i]))
            if d <= cfg.R_c:
                clr, _, _ = true_segment_obstacle_clearance(pos[i], pos[j], scene)
                if clr >= cfg.r_LoS:
                    adj[i, j] = adj[j, i] = True

    visited = {0}
    queue = [0]
    while queue:
        u = queue.pop(0)
        for v in range(N):
            if adj[u, v] and v not in visited:
                visited.add(v)
                queue.append(v)
    return (len(visited) == N), len(visited), adj


def run_simulation(scene: Scene2D, mode: str = "proposed", max_time: float = 34.0, seed: int = 42) -> Dict:
    """Run closed-loop simulation for mode in {'proposed', 'pdf_buggy', 'naive_follow'}."""
    rng = np.random.RandomState(seed)
    cfg = SysConfig()
    precompute_observer_bounds(cfg)

    N_all = scene.starts.shape[0]
    pos = scene.starts.copy().astype(float)
    vel = np.zeros_like(pos)
    # Random unknown initial body-frame headings in [-pi, pi] (no compass!)
    psi = rng.uniform(-np.pi, np.pi, size=N_all)
    psi[0] = 0.0

    cur_goal = scene.goal.copy()
    switched_goal = False
    leader_path = plan_leader_corridor_path(pos[0], cur_goal, scene)

    brains = [LocalAgentBrain(is_leader=(i == 0), max_slots=N_all + 2, cfg=cfg, mode=mode) for i in range(N_all)]
    max_steps = int(round(max_time / cfg.dt))

    # Warm-start initial stationary camera observation at t = 0 so initial star tree pi_i = 0 is locked
    for i in range(N_all):
        ci, si = np.cos(-psi[i]), np.sin(-psi[i])
        Ri_T = np.array([[ci, -si], [si, ci]])
        dets = []
        for j in range(N_all):
            if i == j:
                continue
            d_ij = float(np.linalg.norm(pos[j] - pos[i]))
            clr_ij, _, _ = true_segment_obstacle_clearance(pos[i], pos[j], scene)
            if d_ij <= cfg.R_s and clr_ij >= cfg.r_LoS:
                r_body = Ri_T @ (pos[j] - pos[i])
                role = 0 if j == 0 else 1
                dets.append((r_body, role))
        rng.shuffle(dets)
        brains[i].update_anonymous_observer(0.0, np.zeros(2), dets)
        if i > 0:
            for s_idx, sl in enumerate(brains[i].slots):
                if sl.active and sl.role == 0:
                    brains[i].parent_slot = s_idx
                    break

    # History buffers for audit & plotting
    hist = {
        "t": [], "pos": [], "vel": [], "psi": [], "goal": [],
        "adj": [], "parent_world": [], "escort_count": [],
        "root_conn": [], "min_obs_clr": [], "min_pair_dist": [], "min_tree_los_clr": [],
        "max_tree_len": [], "obs_err_r": [], "obs_err_v": [], "cycle_count": [],
        "shield_active": [], "tree_depth": [],
    }
    cont_all_safe = True
    cont_all_conn = True
    arrived_step = None

    for step in range(max_steps):
        t = step * cfg.dt

        # Dynamic mid-mission goal switch from operator (sent ONLY to Leader 0!)
        if scene.goal_switch is not None and (not switched_goal) and t >= scene.goal_switch[0]:
            cur_goal = scene.goal_switch[1].copy()
            leader_path = plan_leader_corridor_path(pos[0], cur_goal, scene)
            switched_goal = True

        # ---------------------------------------------------------------------
        # A. Sensor Frontend: LiDAR + Anonymous Shuffled Camera Detections
        # ---------------------------------------------------------------------
        lidar_ranges_all = []
        lidar_pts_all = []
        # Ground-truth map from (i, slot_idx) -> true j ONLY for post-hoc metric logging!
        debug_slot_to_true_j: List[Dict[int, int]] = [{} for _ in range(N_all)]

        for i in range(N_all):
            ranges_i, pts_body_i = cast_lidar_rays_world(pos[i], psi[i], cfg.n_ray, cfg.R_s, scene)
            lidar_ranges_all.append(ranges_i)
            lidar_pts_all.append(pts_body_i)

            ci, si = np.cos(-psi[i]), np.sin(-psi[i])
            Ri_T = np.array([[ci, -si], [si, ci]])
            v_self_body = Ri_T @ vel[i]

            raw_dets = []
            for j in range(N_all):
                if i == j:
                    continue
                d_ij = float(np.linalg.norm(pos[j] - pos[i]))
                if d_ij <= cfg.R_s:
                    clr_ij, _, _ = true_segment_obstacle_clearance(pos[i], pos[j], scene)
                    if clr_ij >= cfg.r_LoS:
                        # Bounded isotropic disk noise ||w_p|| <= cfg.w_p
                        ang_n = rng.uniform(0.0, 2.0 * np.pi)
                        rad_n = cfg.w_p * np.sqrt(rng.uniform(0.0, 1.0))
                        noise = np.array([rad_n * np.cos(ang_n), rad_n * np.sin(ang_n)])
                        y_body = Ri_T @ (pos[j] - pos[i]) + noise
                        role = 0 if j == 0 else 1
                        raw_dets.append((y_body, role, j))

            # SHUFFLE detections randomly so true robot index j cannot leak into slot ordering!
            rng.shuffle(raw_dets)
            anon_dets = [(d[0], d[1]) for d in raw_dets]

            # Update body rotation from previous step (stored on brain)
            dpsi_m = getattr(brains[i], "_last_dpsi_meas", 0.0)
            brains[i].update_anonymous_observer(dpsi_m, v_self_body, anon_dets)

            # Post-hoc audit mapping ONLY (never read by brain!)
            for s_idx, sl in enumerate(brains[i].slots):
                if sl.active:
                    best_j, best_err = -1, 1e9
                    for j in range(N_all):
                        if j == i:
                            continue
                        if (j == 0 and sl.role != 0) or (j > 0 and sl.role != 1):
                            continue
                        r_true = Ri_T @ (pos[j] - pos[i])
                        err = float(np.linalg.norm(sl.r_hat - r_true))
                        if err < best_err:
                            best_err, best_j = err, j
                    if best_j >= 0 and best_err < 0.45:
                        debug_slot_to_true_j[i][s_idx] = best_j

        # ---------------------------------------------------------------------
        # B. Topology Automaton + Escort Set + Nominal Guidance + 2D CBF Shield
        # ---------------------------------------------------------------------
        u_world_cmd = np.zeros((N_all, 2), dtype=float)
        step_shield_intervened = 0
        step_max_er = 0.0
        step_max_ev = 0.0
        parent_world = np.zeros(N_all, dtype=int)
        escort_counts = np.zeros(N_all, dtype=int)

        for i in range(N_all):
            br = brains[i]
            ranges_i = lidar_ranges_all[i]
            pts_i = lidar_pts_all[i]
            ci, si = np.cos(psi[i]), np.sin(psi[i])
            Ri = np.array([[ci, -si], [si, ci]])
            Ri_T = Ri.T

            # Audit observer estimation error against Proposition 1 theoretical bounds
            # (after K_0 = 6 warmup frames on continuously visible slots, per Prop. 1!)
            for s_idx, j_true in debug_slot_to_true_j[i].items():
                sl = br.slots[s_idx]
                if sl.visible and getattr(sl, "vis_streak", 0) >= 6:
                    r_true = Ri_T @ (pos[j_true] - pos[i])
                    v_true = Ri_T @ (vel[j_true] - vel[i])
                    step_max_er = max(step_max_er, float(np.linalg.norm(r_true - sl.r_hat)))
                    step_max_ev = max(step_max_ev, float(np.linalg.norm(v_true - sl.v_hat)))

            # Precompute single-end LiDAR link clearance (c_ij, lam*_ij, q*_ij, n_ij) for all active slots
            slot_clr: Dict[int, Tuple[float, float, np.ndarray, np.ndarray]] = {}
            lead_slot = None
            for s_idx, sl in enumerate(br.slots):
                if sl.active:
                    if sl.role == 0:
                        lead_slot = s_idx
                    slot_clr[s_idx] = lidar_segment_clearance_body(
                        pts_i, ranges_i, cfg.R_s, np.zeros(2), sl.r_hat
                    )

            # -----------------------------------------------------------------
            # B1. Zero-Communication Topology & Escort Update
            # -----------------------------------------------------------------
            escort_slots: List[int] = []

            if br.is_leader:
                parent_world[0] = 0
                if mode == "naive_follow":
                    escort_slots = []
                elif mode == "pdf_buggy":
                    # Exact line 5290 of PDF: Leader locks EVERY visible follower into G_0!
                    for s_idx, sl in enumerate(br.slots):
                        if sl.active and sl.visible and sl.role == 1:
                            escort_slots.append(s_idx)
                else:
                    # Proposed Exclusive Root Escort: release far follower j once an inner
                    # witness v firmly inside R_cap - 4*e_r bridges j with clear static LoS!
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
                                if dv <= (cfg.R_cap - 3.5 * cfg.e_r) and cv >= cfg.r_cap_LoS and dvj <= cfg.R_des and dv < dj - 0.12:
                                    c_vj, _, _, _ = lidar_segment_clearance_body(pts_i, ranges_i, cfg.R_s, rv, rj)
                                    if c_vj >= cfg.r_cap_LoS:
                                        has_inner_bridge = True
                                        break
                        if not has_inner_bridge:
                            escort_slots.append(j_idx)
                    # Guarantee at least the closest visible follower is always escorted by Leader!
                    if len(escort_slots) == 0 and len(vis_followers) > 0:
                        closest_f = min(vis_followers, key=lambda idx: float(np.linalg.norm(br.slots[idx].r_hat)))
                        escort_slots.append(closest_f)
            else:
                # Ordinary Follower i in {1..N}
                if mode == "naive_follow":
                    # Greedy nearest visible Leader, else fastest moving visible teammate
                    if lead_slot is not None and br.slots[lead_slot].visible:
                        br.parent_slot = lead_slot
                    else:
                        cands = [s_idx for s_idx, sl in enumerate(br.slots) if sl.active and sl.visible]
                        if len(cands) > 0:
                            br.parent_slot = min(cands, key=lambda idx: float(np.linalg.norm(br.slots[idx].r_hat)))
                else:
                    # R1: Unconditional Root Recapture
                    cond_R1 = False
                    d_i0, c_i0 = 1e9, 0.0
                    if lead_slot is not None and br.slots[lead_slot].visible:
                        r_i0 = br.slots[lead_slot].r_hat
                        d_i0 = float(np.linalg.norm(r_i0))
                        c_i0 = slot_clr[lead_slot][0]
                        if d_i0 <= cfg.R_cap and c_i0 >= cfg.r_cap_LoS:
                            cond_R1 = True

                    if cond_R1:
                        br.parent_slot = lead_slot
                    else:
                        # R2-Root & R2-Leaf Cascading Empty-Triangle Peel:
                        #   - R2-Root applies when currently attached to Leader (parent == lead_slot)
                        #   - R2-Leaf applies at downstream corners when self has NO dependent children (is_leaf)
                        on_root = (lead_slot is not None) and (br.parent_slot == lead_slot)
                        is_leaf = not any(s.active and s.may_depend for s in br.slots)
                        cur_p_idx = br.parent_slot
                        cur_p_sl = br.slots[cur_p_idx]
                        d_ip = float(np.linalg.norm(cur_p_sl.r_hat)) if cur_p_sl.active else 1e9
                        c_ip = slot_clr.get(cur_p_idx, (0.0,))[0] if cur_p_sl.active else 0.0

                        need_peel = (on_root or (mode == "proposed" and is_leaf)) and (
                            (not cur_p_sl.visible)
                            or (d_ip >= cfg.R_peel)
                            or (c_ip <= cfg.r_peel_LoS)
                        )
                        if need_peel and cur_p_sl.active:
                            r_ip = cur_p_sl.r_hat
                            best_v = None
                            best_d = 1e9
                            for v_idx, sl_v in enumerate(br.slots):
                                if v_idx == cur_p_idx or (not sl_v.active) or (not sl_v.visible) or sl_v.role != 1:
                                    continue
                                r_iv = sl_v.r_hat
                                d_iv = float(np.linalg.norm(r_iv))
                                c_iv = slot_clr[v_idx][0]
                                if d_iv > cfg.R_des or c_iv < cfg.r_cap_LoS:
                                    continue
                                d_vp = float(np.linalg.norm(r_ip - r_iv))
                                c_vp, _, _, _ = lidar_segment_clearance_body(pts_i, ranges_i, cfg.R_s, r_iv, r_ip)
                                closer_or_clearer = (d_vp <= d_ip - 0.10) or (c_vp >= c_ip + 0.04)
                                if (
                                    d_vp <= (cfg.R_cap - 3.0 * cfg.e_r)
                                    and closer_or_clearer
                                    and c_vp >= (cfg.r_cap_LoS + 2.0 * cfg.e_r + cfg.delta_ray)
                                ):
                                    if d_iv < best_d:
                                        best_d = d_iv
                                        best_v = v_idx
                            if best_v is not None:
                                br.parent_slot = best_v
                        elif not br.slots[br.parent_slot].active:
                            cands = [idx for idx, sl in enumerate(br.slots) if sl.active and sl.visible]
                            if cands:
                                br.parent_slot = min(cands, key=lambda idx: float(np.linalg.norm(br.slots[idx].r_hat)))

                    # Escort Set G_{u,k} update on Follower i
                    u_near_root = (
                        lead_slot is not None
                        and br.slots[lead_slot].visible
                        and d_i0 <= (cfg.R_cap + 1.5 * cfg.e_r)
                        and c_i0 >= (cfg.r_cap_LoS - cfg.e_r)
                    )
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
                        j_recaptured = False
                        j_in_peel = False
                        closer_bridge_exists = False

                        # Check relative to u's upstream parent (either Leader 0 or u's parent)
                        if u_near_parent:
                            r_up = p_sl_now.r_hat
                            d_jp = float(np.linalg.norm(r_up - sl_j.r_hat))
                            c_jp, _, _, _ = lidar_segment_clearance_body(pts_i, ranges_i, cfg.R_s, sl_j.r_hat, r_up)
                            j_in_peel = (
                                (d_jp >= cfg.R_peel - 2.5 * cfg.e_r or c_jp <= cfg.r_peel_LoS + 2.5 * cfg.e_r)
                                and (d_jp > d_up + 0.08)
                                and (d_uj <= cfg.R_des + 2.0 * cfg.e_r)
                                and (c_uj >= cfg.r_cap_LoS - cfg.e_r)
                            )
                        if lead_slot is not None and br.slots[lead_slot].visible:
                            r_u0 = br.slots[lead_slot].r_hat
                            d_j0 = float(np.linalg.norm(r_u0 - sl_j.r_hat))
                            c_j0, _, _, _ = lidar_segment_clearance_body(pts_i, ranges_i, cfg.R_s, sl_j.r_hat, r_u0)
                            if (d_j0 <= cfg.R_cap - 2.5 * cfg.e_r) and (c_j0 >= cfg.r_cap_LoS + cfg.e_r):
                                j_recaptured = True

                        if mode == "proposed":
                            # Exclusive bridge check: if ANY visible follower w lies geometrically
                            # between u (or u's parent) and j with clear static LoS [u,w] and [w,j]
                            # and is closer to j by > 3.5*e_r, w bridges j so u does NOT double-lock j!
                            for w_idx, sl_w in enumerate(br.slots):
                                if w_idx in (j_idx, br.parent_slot) or (not sl_w.active) or (not sl_w.visible) or sl_w.role != 1:
                                    continue
                                r_uw = sl_w.r_hat
                                d_uw = float(np.linalg.norm(r_uw))
                                d_wj = float(np.linalg.norm(sl_j.r_hat - r_uw))
                                c_uw = slot_clr[w_idx][0]
                                if d_wj < d_uj - 3.5 * cfg.e_r and d_uw < d_uj - 0.08 and c_uw >= cfg.r_peel_LoS:
                                    c_wj, _, _, _ = lidar_segment_clearance_body(pts_i, ranges_i, cfg.R_s, r_uw, sl_j.r_hat)
                                    if c_wj >= cfg.r_peel_LoS:
                                        closer_bridge_exists = True
                                        break

                        if mode == "pdf_buggy":
                            if u_near_root and (lead_slot is not None and br.slots[lead_slot].visible):
                                r_u0 = br.slots[lead_slot].r_hat
                                d_j0 = float(np.linalg.norm(r_u0 - sl_j.r_hat))
                                if d_j0 >= cfg.R_peel - 3.0 * cfg.e_r:
                                    sl_j.may_depend = True
                            if j_recaptured:
                                sl_j.may_depend = False
                        else:
                            if j_in_peel and (not closer_bridge_exists):
                                sl_j.may_depend = True
                            if j_recaptured or closer_bridge_exists:
                                sl_j.may_depend = False

                        if sl_j.may_depend:
                            escort_slots.append(j_idx)

                parent_world[i] = debug_slot_to_true_j[i].get(br.parent_slot, -1)

            escort_counts[i] = len(escort_slots)

            # -----------------------------------------------------------------
            # B2. Nominal Guidance Law (Implicit Swing + Corner-Beacon Synthesis)
            # -----------------------------------------------------------------
            v_self_b = br.v_self_body

            if br.is_leader:
                # Find closest point on leader_path and lookahead waypoint + pre-turn outer swing
                dists_p = np.linalg.norm(leader_path - pos[0][None, :], axis=-1)
                idx_p = int(np.argmin(dists_p))
                # Lookahead ~0.65 m
                acc_s = 0.0
                wp_idx = idx_p
                while wp_idx < len(leader_path) - 1 and acc_s < 0.65:
                    acc_s += float(np.linalg.norm(leader_path[wp_idx + 1] - leader_path[wp_idx]))
                    wp_idx += 1
                wp = leader_path[wp_idx].copy()

                # Pre-turn Implicit Motion Signaling (Counter-Swing before upcoming turn!)
                if mode == "proposed" and wp_idx + 5 < len(leader_path):
                    t1 = leader_path[wp_idx] - pos[0]
                    t2 = leader_path[min(len(leader_path) - 1, wp_idx + 7)] - leader_path[wp_idx]
                    n1, n2 = float(np.linalg.norm(t1)), float(np.linalg.norm(t2))
                    if n1 > 0.08 and n2 > 0.08:
                        t1 /= n1
                        t2 /= n2
                        cross_turn = t1[0] * t2[1] - t1[1] * t2[0]  # >0 left turn, <0 right turn
                        if abs(cross_turn) > 0.22:
                            # Swing toward OUTER side of upcoming turn to widen corner sightline early!
                            # Left turn -> outer side is right normal (+t1_y, -t1_x)
                            outer_n = np.array([t1[1], -t1[0]]) if cross_turn > 0 else np.array([-t1[1], t1[0]])
                            cand_wp = wp + 0.22 * abs(cross_turn) * outer_n
                            d_cand, _ = point_to_scene_clearance(cand_wp, scene)
                            if d_cand >= 0.26:
                                wp = cand_wp

                # Leader Pacing Factor phi based on escorted follower range & occlusion margins
                pace = 1.0
                if mode != "naive_follow" and len(escort_slots) > 0:
                    min_margin = 1.0
                    for j_idx in escort_slots:
                        dj = float(np.linalg.norm(br.slots[j_idx].r_hat))
                        cj = slot_clr[j_idx][0]
                        m_rng = (cfg.R_peel + 0.12 - dj) / 0.45
                        m_occ = (cj - cfg.r_LoS_cbf) / 0.16
                        min_margin = min(min_margin, m_rng, m_occ)
                    pace = float(np.clip(min_margin, 0.12, 1.0))

                dir_w = wp - pos[0]
                dist_goal = float(np.linalg.norm(cur_goal - pos[0]))
                if dist_goal < 0.45:
                    dir_w = cur_goal - pos[0]
                if dist_goal < 0.06:
                    v_des_w = np.zeros(2)
                else:
                    nd = float(np.linalg.norm(dir_w))
                    spd = min(cfg.v_max * pace, 1.4 * dist_goal)
                    v_des_w = (dir_w / max(nd, 1e-6)) * spd
                v_des_b = Ri_T @ v_des_w
                u_nom = 4.5 * (v_des_b - v_self_b)
            else:
                # Follower i: strictly in local body frame F_{i,k}^{body}, NO goal input!
                p_sl = br.slots[br.parent_slot]
                r_iu = p_sl.r_hat
                v_iu_abs = v_self_b + p_sl.v_hat  # estimated parent velocity in i's body frame
                d_iu = float(np.linalg.norm(r_iu))
                c_iu, lam_iu, q_iu, n_iu = slot_clr.get(br.parent_slot, (cfg.R_s, 0.5, np.zeros(2), np.zeros(2)))

                # Desired follow point behind/toward parent + natural sibling spacing repulsion
                # so followers attached to Leader stagger smoothly into a single-file queue before corners!
                if d_iu > 1e-6:
                    e_iu = r_iu / d_iu
                else:
                    e_iu = np.array([1.0, 0.0])

                d_standoff = 0.42 if (p_sl.role == 0 and len(escort_slots) > 0) else 0.48
                p_follow = r_iu - d_standoff * e_iu

                # Corner-Beacon Relay Blending (smooth, zero discontinuous jumps!)
                p_target = p_follow.copy()
                if mode == "proposed":
                    # 1) Upstream sightline approaching obstacle corner -> swing around corner apex!
                    if c_iu < cfg.r_buf + 0.12 and 0.08 < lam_iu < 0.96:
                        nn = float(np.linalg.norm(n_iu))
                        if nn > 1e-6:
                            out_dir = n_iu / nn
                            # Vantage point clear of corner q_iu by r_buf + 0.08 while advancing toward parent
                            p_vantage = q_iu + (cfg.r_buf + 0.08) * out_dir + 0.25 * r_iu
                            w_b = float(np.clip((cfg.r_buf + 0.12 - c_iu) / 0.18, 0.0, 0.90))
                            p_target = (1.0 - w_b) * p_target + w_b * p_vantage

                    # 2) If holding downstream child j in escort_slots whose sightline is tightening,
                    #    anchor at the joint upstream-downstream corner bisector beacon!
                    for j_idx in escort_slots:
                        r_ij = br.slots[j_idx].r_hat
                        d_ij = float(np.linalg.norm(r_ij))
                        c_ij, lam_ij, q_ij, n_ij = slot_clr[j_idx]
                        if d_ij > 0.98:
                            w_hold = float(np.clip((d_ij - 0.98) / 0.35, 0.0, 0.72))
                            p_mid = 0.55 * r_iu + 0.45 * r_ij
                            p_target = (1.0 - w_hold) * p_target + w_hold * p_mid
                        if c_ij < cfg.r_buf + 0.08 and 0.06 < lam_ij < 0.94:
                            nn = float(np.linalg.norm(n_ij))
                            if nn > 1e-6:
                                p_v2 = q_ij + (cfg.r_buf + 0.08) * (n_ij / nn)
                                w_c = float(np.clip((cfg.r_buf + 0.08 - c_ij) / 0.16, 0.0, 0.85))
                                p_target = (1.0 - w_c) * p_target + w_c * p_v2

                # Soft local repulsion from non-parent teammates & close static walls
                rep = np.zeros(2)
                for s_idx, sl in enumerate(br.slots):
                    if s_idx != br.parent_slot and sl.active and sl.visible:
                        d_s = float(np.linalg.norm(sl.r_hat))
                        if 1e-4 < d_s < 0.46:
                            rep -= 0.25 * (0.46 - d_s) / 0.46 * (sl.r_hat / d_s)

                hit_mask = ranges_i < 0.38
                if np.any(hit_mask):
                    close_pts = pts_i[hit_mask]
                    close_d = ranges_i[hit_mask]
                    idx_min = int(np.argmin(close_d))
                    d_w = float(close_d[idx_min])
                    if d_w > 1e-5:
                        n_out = -(close_pts[idx_min] / d_w)
                        w_wall = (0.38 - d_w) / 0.38
                        rep += 0.40 * w_wall * n_out
                        # Add smooth tangential slide aligned with parent direction to prevent shelf snagging
                        t_cand1 = np.array([-n_out[1], n_out[0]])
                        t_slide = t_cand1 if float(np.dot(t_cand1, p_target)) >= 0.0 else -t_cand1
                        rep += 0.28 * w_wall * t_slide

                # Full 1.0x parent velocity feedforward + proportional error tracking!
                v_des_b = 1.95 * p_target + 0.96 * v_iu_abs + rep
                nv = float(np.linalg.norm(v_des_b))
                if nv > cfg.v_max:
                    v_des_b *= cfg.v_max / nv
                u_nom = 5.0 * (v_des_b - v_self_b)

            # -----------------------------------------------------------------
            # B3. Local 2D CBF-QCQP Safety Shield in Body Frame F_{i,k}^{body}
            # -----------------------------------------------------------------
            A_hard, b_hard = [], []
            A_los, b_los = [], []
            dt = cfg.dt

            # 1) Static obstacle collision CBF (top-4 closest LiDAR sectors)
            sector_k = 8
            for sec in range(sector_k):
                sl_start = (sec * cfg.n_ray) // sector_k
                sl_end = ((sec + 1) * cfg.n_ray) // sector_k
                sub_r = ranges_i[sl_start:sl_end]
                min_loc = int(np.argmin(sub_r))
                d_obs = float(sub_r[min_loc])
                if d_obs < 0.55:
                    q_obs = pts_i[sl_start + min_loc]
                    n_away = -q_obs / max(d_obs, 1e-6)  # unit normal pointing away from obstacle into robot i
                    v_towards = -float(np.dot(n_away, v_self_b))
                    margin = d_obs - (cfg.r_obs + cfg.d_cont)
                    # Require n_away^T u_i >= (v_towards / dt) - gamma * margin -> -n_away^T u_i <= ...
                    a_brake_req = min(cfg.a_max * 0.9, max(0.0, v_towards) / dt - 4.5 * margin)
                    if margin < 0.18 or v_towards > 0.0:
                        A_hard.append(-n_away)
                        b_hard.append(-a_brake_req)

            # 2) Inter-robot collision avoidance CBF for all visible close slots
            for s_idx, sl in enumerate(br.slots):
                if sl.active and sl.visible:
                    r_nxt = sl.r_hat + sl.v_hat * dt
                    d_nxt = float(np.linalg.norm(r_nxt))
                    if d_nxt < 0.60:
                        e_ij = r_nxt / max(d_nxt, 1e-6)  # points from i to j
                        v_closing = -float(np.dot(e_ij, sl.v_hat))  # >0 if approaching
                        margin = d_nxt - (cfg.d_min + 2.0 * cfg.e_r)
                        # Bilateral 0.5 share: push i away from j (-e_ij direction): e_ij^T u_i <= ...
                        req = 0.5 * (max(0.0, v_closing + 0.5 * cfg.e_v) / dt - 5.0 * margin)
                        if margin < 0.18 or v_closing > 0.0:
                            A_hard.append(e_ij)
                            b_hard.append(-req)

            # 3) Bilateral Range & Occlusion LoS CBFs (Theorem 2) for Parent & Escort Set
            if mode != "naive_follow":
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
                    # (a) Range barrier Phi^rng
                    r_nxt = sl.r_hat + sl.v_hat * dt
                    d_nxt = float(np.linalg.norm(r_nxt))
                    if d_nxt > 0.65 * cfg.R_c_tilde:
                        e_hat = r_nxt / max(d_nxt, 1e-6)  # unit vector from i toward partner
                        v_sep = float(np.dot(e_hat, sl.v_hat))  # >0 if separating
                        a_req = min(a_eff, max(0.0, v_sep + 0.35 * cfg.e_v + 0.5 * c_cent * dt) / dt)
                        slack_rng = cfg.R_c_tilde - cfg.e_r - d_nxt
                        # Pull i toward partner: -e_hat^T u_i <= -kappa * a_req + gamma * slack
                        A_los.append(-e_hat)
                        b_los.append(-kappa * a_req + 5.5 * slack_rng)

                    # (b) Static obstacle occlusion barrier Phi^occ
                    c_m, lam_m, _, n_m = slot_clr.get(s_idx, (cfg.R_s, 0.5, np.zeros(2), np.zeros(2)))
                    if c_m < cfg.r_buf + 0.06 and 0.03 < lam_m < 0.97:
                        nn = float(np.linalg.norm(n_m))
                        if nn > 1e-6:
                            n_unit = n_m / nn  # points from closest obstacle q* INTO the sightline segment!
                            # Endpoint i moves normal clearance with leverage (1 - lam_m)
                            lev = max(0.25, 1.0 - lam_m)
                            v_seg_toward_obs = -float(np.dot(n_unit, (1.0 - lam_m) * v_self_b + lam_m * (v_self_b + sl.v_hat)))
                            slack_occ = c_m - (cfg.r_LoS_cbf + cfg.e_r + cfg.delta_ray)
                            a_occ_req = max(0.0, v_seg_toward_obs) / dt - 6.0 * slack_occ
                            # Require n_unit^T u_i >= ... -> -n_unit^T u_i <= ...
                            A_los.append(-n_unit)
                            b_los.append(-kappa * min(cfg.a_max * 0.85, a_occ_req / max(lev, 0.3)))

            # Synchronized zero-velocity braking vector in body frame
            u_brake = -v_self_b / dt
            nb = float(np.linalg.norm(u_brake))
            if nb > cfg.a_max:
                u_brake *= cfg.a_max / nb

            u_safe_b, intervened = solve_2d_qcqp_hierarchical(
                u_nom, A_hard, b_hard, A_los, b_los, u_brake, cfg.a_max
            )
            if intervened:
                step_shield_intervened += 1

            br.u_prev_body = u_safe_b.copy()
            u_world_cmd[i] = Ri @ u_safe_b

        # ---------------------------------------------------------------------
        # C. Audit Topology Graph Cycles & Log Discrete Step Metrics
        # ---------------------------------------------------------------------
        # Check directed cycle count in active follower pointers parent_world[1..N]
        cycles = 0
        max_depth = 0
        for f_i in range(1, N_all):
            seen = [f_i]
            cur = int(parent_world[f_i])
            d_cnt = 1
            while cur > 0 and d_cnt <= N_all + 1:
                if cur in seen:
                    cycles += 1
                    break
                seen.append(cur)
                cur = int(parent_world[cur])
                d_cnt += 1
            if cur == 0:
                max_depth = max(max_depth, d_cnt)

        root_ok, _, adj = check_global_root_connectivity(pos, scene, cfg)
        min_obs = min(point_to_scene_clearance(pos[i], scene)[0] - cfg.r_robot for i in range(N_all))
        min_pair = min(
            float(np.linalg.norm(pos[i] - pos[j]))
            for i in range(N_all) for j in range(i + 1, N_all)
        )
        tree_clrs = []
        tree_lens = []
        for f_i in range(1, N_all):
            p_idx = int(parent_world[f_i])
            if 0 <= p_idx < N_all and p_idx != f_i:
                c_t, _, _ = true_segment_obstacle_clearance(pos[f_i], pos[p_idx], scene)
                tree_clrs.append(c_t)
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

        # ---------------------------------------------------------------------
        # D. Continuous-Time 10-Substep Physical Plant Integration & Verification
        # ---------------------------------------------------------------------
        dt_sub = cfg.dt / cfg.substeps
        for _ in range(cfg.substeps):
            pos = pos + vel * dt_sub + 0.5 * u_world_cmd * (dt_sub ** 2)
            vel = vel + u_world_cmd * dt_sub
            # Circular speed saturation ||v_i||_2 <= v_max (SO(2)-invariant!)
            speeds = np.linalg.norm(vel, axis=-1)
            over = speeds > cfg.v_max
            if np.any(over):
                vel[over] *= (cfg.v_max / speeds[over])[:, None]

            # Continuous-time safety & global root LoS audit at every 4 ms substep!
            for i in range(N_all):
                if point_to_scene_clearance(pos[i], scene)[0] < cfg.r_robot:
                    cont_all_safe = False
            for i in range(N_all):
                for j in range(i + 1, N_all):
                    if float(np.linalg.norm(pos[i] - pos[j])) < 2.0 * cfg.r_robot:
                        cont_all_safe = False
            sub_conn, _, _ = check_global_root_connectivity(pos, scene, cfg)
            if not sub_conn:
                cont_all_conn = False

        # Smooth differential-drive-like body heading rotation + noisy single-step gyro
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
            gyro_noise = rng.uniform(-cfg.w_gyro, cfg.w_gyro) * cfg.dt
            brains[i]._last_dpsi_meas = dpsi_true + gyro_noise

        # Completion check: Leader at final goal AND all followers compactly connected to root!
        goal_ready = (scene.goal_switch is None) or switched_goal
        leader_dist = float(np.linalg.norm(pos[0] - cur_goal))
        max_edge_len = max(tree_lens) if len(tree_lens) > 0 else 9.9
        if goal_ready and leader_dist <= 0.16 and max_edge_len <= 1.08 and root_ok:
            if arrived_step is None:
                arrived_step = step
            if step - arrived_step >= 18:
                break

    for k in list(hist.keys()):
        hist[k] = np.asarray(hist[k])

    leader_final_err = float(np.linalg.norm(pos[0] - cur_goal))
    arrived = arrived_step is not None
    step_los_rate = float(np.mean(hist["root_conn"]) * 100.0)
    summary = {
        "scene": scene.name,
        "mode": mode,
        "arrived": arrived,
        "arrival_time_s": round((arrived_step * cfg.dt), 2) if arrived else None,
        "leader_goal_err_m": round(leader_final_err, 3),
        "cont_all_safe": cont_all_safe,
        "cont_all_time_root_LoS": cont_all_conn,
        "step_root_LoS_pct": round(step_los_rate, 1),
        "total_cycles": int(np.sum(hist["cycle_count"])),
        "max_tree_depth": int(np.max(hist["tree_depth"])),
        "min_obs_surface_clr_m": round(float(np.min(hist["min_obs_clr"])), 3),
        "min_pair_center_dist_m": round(float(np.min(hist["min_pair_dist"])), 3),
        "max_obs_err_r_vs_bound": (round(float(np.max(hist["obs_err_r"])), 4), round(cfg.e_r, 4)),
        "max_obs_err_v_vs_bound": (round(float(np.max(hist["obs_err_v"])), 4), round(cfg.e_v, 4)),
    }
    return {"cfg": cfg, "scene": scene, "hist": hist, "summary": summary, "leader_path": leader_path}


if __name__ == "__main__":
    import pickle
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    all_runs = {}
    scenes = build_test_scenes()
    for sc in scenes:
        max_t = 68.0 if sc.name == "ThreeTurn_Serpentine" else 46.0
        for md in ["naive_follow", "pdf_buggy", "proposed"]:
            res = run_simulation(sc, mode=md, max_time=max_t, seed=42)
            all_runs[(sc.name, md)] = res
            print(res["summary"], flush=True)
    with open(os.path.join(out_dir, "sim_results.pkl"), "wb") as f:
        pickle.dump(all_runs, f)
    print("Saved all runs to", os.path.join(out_dir, "sim_results.pkl"))
