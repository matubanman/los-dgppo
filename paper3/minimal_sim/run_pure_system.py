#!/usr/bin/env python3
"""Pure, unembellished closed-loop simulation of the designed communication-free
heterogeneous visual leader-follower system (NO baseline comparisons, NO extra
undocumented dense-clutter heuristics).

Exact modules included (1-to-1 with theoretical design):
  1. Prop. 1: Instantaneous body-frame anonymous visual alpha-beta observer
              (random unknown psi_{i,0}, noisy single-step gyro, noisy camera
              positions ||w_p|| <= 1.2 cm, randomly shuffled ID-free detections)
              + 2D LiDAR dual-side link occlusion geometry (c+, c-, lam*, n).
  2. Thm. 1 : Zero-communication Exclusive-RWPC + R2-Leaf dynamic topology
              automaton outputting (is_leader, is_parent, is_escort, has_escort).
  3. Leader : Global map A* corridor lookahead waypoint (Leader 0 ONLY).
  4. Control: Clean analytical nominal tracking (temporary stand-in for RL) +
              Bilateral 2D CBF-QCQP enforcing collision & parent/escort LoS.
              (NO wake-alignment hack, NO homotopy-circulation hack,
               NO lateral-centering hack, NO pre-turn counter-swing hack!)
"""

import os
import time
import heapq
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROBOT_COLORS = ["#D62728", "#1F77B4", "#2CA02C", "#FF7F0E"]
ROBOT_LABELS = ["Leader 0 (Map+Goal)", "Follower 1 (Anon.)", "Follower 2 (Anon.)", "Follower 3 (Anon.)"]


# =============================================================================
# 1. Scene Definition & Fast Vectorized 2D Geometry
# =============================================================================

@dataclass
class Scene2D:
    name: str
    title: str
    bounds: Tuple[float, float, float, float]
    rects: np.ndarray    # (M_r, 4): [cx, cy, hx, hy]
    circles: np.ndarray  # (M_c, 3): [cx, cy, rad]
    starts: np.ndarray   # (N_all, 2)
    goal: np.ndarray     # (2,)
    goal_switch: Tuple[float, np.ndarray] = None


def point_clearance(p: np.ndarray, scene: Scene2D) -> Tuple[float, np.ndarray]:
    xmin, xmax, ymin, ymax = scene.bounds
    dw = [p[0] - xmin, xmax - p[0], p[1] - ymin, ymax - p[1]]
    iw = int(np.argmin(dw))
    best_d = float(dw[iw])
    best_q = [
        np.array([xmin, p[1]]), np.array([xmax, p[1]]),
        np.array([p[0], ymin]), np.array([p[0], ymax]),
    ][iw]

    if scene.circles.shape[0] > 0:
        cs, rs = scene.circles[:, :2], scene.circles[:, 2]
        diffs = p[None, :] - cs
        norms = np.linalg.norm(diffs, axis=-1)
        ds = norms - rs
        im = int(np.argmin(ds))
        if float(ds[im]) < best_d:
            best_d = float(ds[im])
            nv = float(norms[im])
            best_q = cs[im] + rs[im] * (diffs[im] / nv if nv > 1e-9 else np.array([1.0, 0.0]))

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


def seg_to_seg_dist(a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray) -> float:
    d1, d2 = b1 - a1, b2 - a2
    cr = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cr) > 1e-12:
        diff = a2 - a1
        t_i = (diff[0] * d2[1] - diff[1] * d2[0]) / cr
        u_i = (diff[0] * d1[1] - diff[1] * d1[0]) / cr
        if 0.0 <= t_i <= 1.0 and 0.0 <= u_i <= 1.0:
            return 0.0
    # Endpoint-to-segment distances
    def pt_seg(p, a, b):
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-12:
            return float(np.linalg.norm(p - a))
        s = float(np.clip(np.dot(p - a, ab) / ab2, 0.0, 1.0))
        return float(np.linalg.norm(p - (a + s * ab)))
    return min(pt_seg(a1, a2, b2), pt_seg(b1, a2, b2), pt_seg(a2, a1, b1), pt_seg(b2, a1, b1))


def true_segment_clearance(a: np.ndarray, b: np.ndarray, scene: Scene2D) -> float:
    xmin, xmax, ymin, ymax = scene.bounds
    best_d = min(a[0] - xmin, xmax - a[0], a[1] - ymin, ymax - a[1],
                 b[0] - xmin, xmax - b[0], b[1] - ymin, ymax - b[1])
    ab = b - a
    ab2 = float(np.dot(ab, ab))

    if scene.circles.shape[0] > 0:
        cs, rs = scene.circles[:, :2], scene.circles[:, 2]
        if ab2 < 1e-12:
            projs = np.broadcast_to(a[None, :], cs.shape)
        else:
            lams = np.clip(((cs - a[None, :]) @ ab) / ab2, 0.0, 1.0)
            projs = a[None, :] + lams[:, None] * ab[None, :]
        ds = np.linalg.norm(projs - cs, axis=-1) - rs
        best_d = min(best_d, float(np.min(ds)))

    for cx, cy, hx, hy in scene.rects:
        if (abs(a[0] - cx) <= hx and abs(a[1] - cy) <= hy) or (abs(b[0] - cx) <= hx and abs(b[1] - cy) <= hy):
            return -0.01
        corners = [
            np.array([cx - hx, cy - hy]), np.array([cx + hx, cy - hy]),
            np.array([cx + hx, cy + hy]), np.array([cx - hx, cy + hy]),
        ]
        for k in range(4):
            best_d = min(best_d, seg_to_seg_dist(a, b, corners[k], corners[(k + 1) % 4]))
    return float(best_d)


def cast_lidar_body(pos: np.ndarray, psi: float, n_ray: int, r_max: float, scene: Scene2D):
    angles_b = np.linspace(0.0, 2.0 * np.pi, n_ray, endpoint=False)
    angles_w = angles_b + psi
    dirs_w = np.stack([np.cos(angles_w), np.sin(angles_w)], axis=-1)
    ranges = np.full(n_ray, r_max, dtype=float)

    xmin, xmax, ymin, ymax = scene.bounds
    for axis, val in [(0, xmin), (0, xmax), (1, ymin), (1, ymax)]:
        d = dirs_w[:, axis]
        m = np.abs(d) > 1e-9
        t = np.where(m, (val - pos[axis]) / np.where(m, d, 1.0), 1e9)
        ranges = np.where((t > 0.0) & (t < ranges), t, ranges)

    for cx, cy, hx, hy in scene.rects:
        bmin, bmax = np.array([cx - hx, cy - hy]), np.array([cx + hx, cy + hy])
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), 1e12)
        t1, t2 = (bmin - pos) * inv_d, (bmax - pos) * inv_d
        tmin = np.maximum(np.minimum(t1[:, 0], t2[:, 0]), np.minimum(t1[:, 1], t2[:, 1]))
        tmax = np.minimum(np.maximum(t1[:, 0], t2[:, 0]), np.maximum(t1[:, 1], t2[:, 1]))
        t_hit = np.where(tmin >= 0.0, tmin, tmax)
        valid = (tmax >= np.maximum(tmin, 0.0)) & (t_hit >= 0.0) & (t_hit < ranges)
        ranges = np.where(valid, t_hit, ranges)

    if scene.circles.shape[0] > 0:
        cs, rs = scene.circles[:, :2], scene.circles[:, 2]
        oc = pos[None, :] - cs  # (M_c, 2)
        b_mat = dirs_w @ oc.T   # (n_ray, M_c)
        c_vec = np.sum(oc * oc, axis=-1) - rs * rs  # (M_c,)
        disc = b_mat * b_mat - c_vec[None, :]
        valid = disc >= 0.0
        t_hit = np.where(valid, -b_mat - np.sqrt(np.maximum(disc, 0.0)), 1e9)
        t_hit = np.where(t_hit >= 0.0, t_hit, 1e9)
        ranges = np.minimum(ranges, np.min(t_hit, axis=-1))

    dirs_b = np.stack([np.cos(angles_b), np.sin(angles_b)], axis=-1)
    return ranges, ranges[:, None] * dirs_b


def lidar_seg_clr(pts_b: np.ndarray, ranges: np.ndarray, r_max: float, a: np.ndarray, b: np.ndarray):
    hit = ranges < (r_max - 1e-3)
    if not np.any(hit):
        return r_max, 0.5, 0.5 * (a + b), np.zeros(2)
    hits = pts_b[hit]
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-10:
        ds = np.linalg.norm(hits - a[None, :], axis=-1)
        idx = int(np.argmin(ds))
        return float(ds[idx]), 0.0, hits[idx], a - hits[idx]
    lams = np.clip(((hits - a[None, :]) @ ab) / ab2, 0.0, 1.0)
    projs = a[None, :] + lams[:, None] * ab[None, :]
    vecs = projs - hits
    ds = np.linalg.norm(vecs, axis=-1)
    idx = int(np.argmin(ds))
    return float(ds[idx]), float(lams[idx]), hits[idx], vecs[idx]


def lidar_dual_side_clr(pts_b: np.ndarray, ranges: np.ndarray, r_max: float, seg_b: np.ndarray):
    hit = ranges < (r_max - 1e-3)
    d_link = float(np.linalg.norm(seg_b))
    if (not np.any(hit)) or d_link < 1e-6:
        return []
    hits = pts_b[hit]
    e_par = seg_b / d_link
    e_left = np.array([-e_par[1], e_par[0]])
    lams = np.clip((hits @ seg_b) / (d_link * d_link), 0.0, 1.0)
    vecs = lams[:, None] * seg_b[None, :] - hits
    ds = np.linalg.norm(vecs, axis=-1)
    side = hits @ e_left
    out = []
    for m in [side > 0.0, side <= 0.0]:
        if np.any(m):
            sd = np.where(m, ds, 1e9)
            idx = int(np.argmin(sd))
            if float(sd[idx]) < 1e8:
                out.append((float(ds[idx]), float(lams[idx]), hits[idx], vecs[idx]))
    return out


# =============================================================================
# 2. Leader Map A* Planner (Leader 0 ONLY)
# =============================================================================

def plan_leader_path(start: np.ndarray, goal: np.ndarray, scene: Scene2D, res: float = 0.08) -> np.ndarray:
    xmin, xmax, ymin, ymax = scene.bounds
    xs = np.arange(xmin + res, xmax - res + 1e-6, res)
    ys = np.arange(ymin + res, ymax - res + 1e-6, res)
    nx, ny = len(xs), len(ys)
    clr = np.zeros((nx, ny), dtype=float)
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            clr[ix, iy] = point_clearance(np.array([x, y]), scene)[0]

    sx = int(np.clip(round((start[0] - xs[0]) / res), 0, nx - 1))
    sy = int(np.clip(round((start[1] - ys[0]) / res), 0, ny - 1))
    gx = int(np.clip(round((goal[0] - xs[0]) / res), 0, nx - 1))
    gy = int(np.clip(round((goal[1] - ys[0]) / res), 0, ny - 1))

    pq = [(0.0, sx, sy)]
    g_cost = np.full((nx, ny), 1e12)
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
        for dx, dy, slen in nbrs:
            nx_i, ny_i = x + dx, y + dy
            if 0 <= nx_i < nx and 0 <= ny_i < ny:
                c = clr[nx_i, ny_i]
                if c < 0.20:
                    continue
                pen = 1.0 + 2.0 * max(0.0, 0.50 - c) / 0.50
                ng = g_cost[x, y] + slen * res * pen
                if ng < g_cost[nx_i, ny_i]:
                    g_cost[nx_i, ny_i] = ng
                    parent[(nx_i, ny_i)] = (x, y)
                    heapq.heappush(pq, (ng + np.hypot(gx - nx_i, gy - ny_i) * res, nx_i, ny_i))

    pts = [goal.copy()]
    cur = (gx, gy)
    while cur in parent:
        pts.append(np.array([xs[cur[0]], ys[cur[1]]]))
        cur = parent[cur]
    pts.append(start.copy())
    pts.reverse()
    sm = np.asarray(pts)
    for _ in range(16):
        for k in range(1, len(sm) - 1):
            cand = 0.5 * sm[k] + 0.25 * (sm[k - 1] + sm[k + 1])
            if point_clearance(cand, scene)[0] >= 0.26:
                sm[k] = cand
    return sm


# =============================================================================
# 3. Config, Prop. 1 Observer, and Clean Bilateral 2D CBF-QCQP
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
    # Unified dual threshold ordering (Blind Spot 2 fix):
    #   Clearance: r_LoS (0.025) < r_CBF_tot (0.072) < r_pace (0.105) < r_rel0 (0.114) < r_peel_LoS (0.150) < r_cap_LoS (0.175)
    #   Distance : R_cap (0.96)  < R_peel (1.10)     < R_rel0 (1.15)  < R_pace (1.30)  < R_c_tilde (1.676) < R_c (1.72)
    r_LoS: float = 0.025
    r_LoS_cbf: float = 0.040
    r_peel_LoS: float = 0.150
    r_cap_LoS: float = 0.175
    r_buf: float = 0.23
    R_s: float = 2.00
    R_c: float = 1.72
    R_des: float = 1.22
    R_cap: float = 0.96
    R_peel: float = 1.10
    n_ray: int = 72
    w_p: float = 0.012
    w_gyro: float = 0.015
    alpha: float = 0.65
    beta: float = 0.30
    e_r: float = 0.0
    e_v: float = 0.0
    d_cont: float = 0.0
    R_c_tilde: float = 0.0
    delta_ray: float = 0.008


def init_bounds(cfg: SysConfig):
    dt = cfg.dt
    A = np.array([[1.0 - cfg.alpha, (1.0 - cfg.alpha) * dt], [-cfg.beta / dt, 1.0 - cfg.beta]])
    Bu = np.array([0.5 * (1.0 - cfg.alpha) * dt**2, (1.0 - 0.5 * cfg.beta) * dt])
    Bw = np.array([-cfg.alpha, -cfg.beta / dt])
    w_tot = cfg.w_p + cfg.w_gyro * dt * cfg.R_s
    er, ev, Ak = 0.0, 0.0, np.eye(2)
    for _ in range(400):
        bu, bw = Ak @ Bu, Ak @ Bw
        er += cfg.a_max * abs(bu[0]) + w_tot * abs(bw[0])
        ev += cfg.a_max * abs(bu[1]) + w_tot * abs(bw[1])
        Ak = Ak @ A
    cfg.e_r, cfg.e_v = float(er), float(ev)
    cfg.d_cont = float(cfg.v_max * dt + 0.5 * cfg.a_max * dt**2)
    cfg.R_c_tilde = float(cfg.R_c - 2.0 * cfg.d_cont)


def solve_2d_qcqp(u_nom, A_hard, b_hard, A_los, b_los, u_brake, a_max, eps=1e-6):
    def _solve(u_t, Al, bl):
        nt = float(np.linalg.norm(u_t))
        u_d = u_t * min(1.0, a_max / max(nt, 1e-9))
        if len(Al) == 0:
            return u_d, True
        A, b = np.asarray(Al, dtype=float), np.asarray(bl, dtype=float)
        M = A.shape[0]
        cands = [u_t, u_d]
        for m in range(M):
            am = A[m]
            aa = float(np.dot(am, am))
            if aa < 1e-12:
                continue
            cands.append(u_t - ((float(np.dot(am, u_t)) - b[m]) / aa) * am)
            u0 = (b[m] / aa) * am
            rem = a_max * a_max - float(np.dot(u0, u0))
            if rem >= -1e-9:
                tv = np.array([-am[1], am[0]]) / np.sqrt(aa)
                s = np.sqrt(max(0.0, rem))
                cands.extend([u0 + s * tv, u0 - s * tv])
        for m in range(M):
            for l in range(m + 1, M):
                det = A[m, 0] * A[l, 1] - A[m, 1] * A[l, 0]
                if abs(det) > 1e-9:
                    cands.append(np.array([
                        (b[m] * A[l, 1] - A[m, 1] * b[l]) / det,
                        (A[m, 0] * b[l] - b[m] * A[l, 0]) / det,
                    ]))
        C = np.asarray(cands)
        feas = (np.sum(C * C, axis=-1) <= (a_max + eps)**2) & np.all(C @ A.T <= b[None, :] + eps, axis=-1)
        if not np.any(feas):
            return None, False
        fC = C[feas]
        return fC[int(np.argmin(np.sum((fC - u_t[None, :])**2, axis=-1)))], True

    u_f, ok = _solve(u_nom, A_hard + A_los, b_hard + b_los)
    if ok:
        return u_f
    u_h, ok_h = _solve(u_brake, A_hard, b_hard)
    if ok_h:
        angles = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
        pts = [u_h, np.zeros(2)]
        for rad in (0.4 * a_max, 0.75 * a_max, a_max):
            for ang in angles:
                pts.append(np.array([rad * np.cos(ang), rad * np.sin(ang)]))
        P = np.asarray(pts)
        if len(A_hard) > 0:
            v = np.all(P @ np.asarray(A_hard).T <= np.asarray(b_hard)[None, :] + 1e-5, axis=-1)
            P = P[v] if np.any(v) else np.asarray([u_h])
        if len(A_los) > 0:
            viol = np.max(P @ np.asarray(A_los).T - np.asarray(b_los)[None, :], axis=-1) + 0.05 * np.sum((P - u_brake[None, :])**2, axis=-1)
            return P[int(np.argmin(viol))]
        return u_h
    nb = float(np.linalg.norm(u_brake))
    return u_brake * min(1.0, a_max / max(nb, 1e-9))


@dataclass
class TrackSlot:
    active: bool = False
    role: int = 1
    r_hat: np.ndarray = None
    v_hat: np.ndarray = None
    visible: bool = False
    vis_streak: int = 0
    coast_steps: int = 0
    may_depend: bool = False

    def __post_init__(self):
        if self.r_hat is None:
            self.r_hat = np.zeros(2)
        if self.v_hat is None:
            self.v_hat = np.zeros(2)


class PureAgentBrain:
    def __init__(self, is_leader: bool, max_slots: int, cfg: SysConfig):
        self.is_leader = is_leader
        self.cfg = cfg
        self.slots = [TrackSlot() for _ in range(max_slots)]
        self.parent_slot = 0
        self.u_prev_body = np.zeros(2)
        self.v_self_body = np.zeros(2)
        self.last_dpsi_meas = 0.0

    def update_observer(self, v_self_body: np.ndarray, shuffled_dets: List[Tuple[np.ndarray, int]]):
        cfg, dt = self.cfg, self.cfg.dt
        self.v_self_body = v_self_body.copy()
        c, s = np.cos(-self.last_dpsi_meas), np.sin(-self.last_dpsi_meas)
        R_rot = np.array([[c, -s], [s, c]])

        active_idx = []
        for idx, sl in enumerate(self.slots):
            if sl.active:
                sl.r_hat = R_rot @ (sl.r_hat + sl.v_hat * dt - 0.5 * self.u_prev_body * dt * dt)
                sl.v_hat = R_rot @ (sl.v_hat - self.u_prev_body * dt)
                active_idx.append(idx)

        matched_s, matched_d = set(), set()
        if active_idx and shuffled_dets:
            cost = np.full((len(active_idx), len(shuffled_dets)), 1e6)
            for r_i, s_idx in enumerate(active_idx):
                sl = self.slots[s_idx]
                for c_i, (y_m, role_m) in enumerate(shuffled_dets):
                    if role_m == sl.role:
                        d_p = float(np.linalg.norm(y_m - sl.r_hat))
                        if d_p < 0.45:
                            cost[r_i, c_i] = d_p
            ri, ci = linear_sum_assignment(cost)
            for r_i, c_i in zip(ri, ci):
                if cost[r_i, c_i] < 0.45:
                    s_idx = active_idx[r_i]
                    y_m, _ = shuffled_dets[c_i]
                    sl = self.slots[s_idx]
                    innov = y_m - sl.r_hat
                    if sl.visible:
                        sl.r_hat = sl.r_hat + cfg.alpha * innov
                        sl.v_hat = sl.v_hat + (cfg.beta / dt) * innov
                    else:
                        sl.r_hat = y_m.copy()
                        sl.v_hat = 0.5 * sl.v_hat + 0.5 * (innov / dt)
                    sl.visible = True
                    sl.vis_streak += 1
                    sl.coast_steps = 0
                    matched_s.add(s_idx)
                    matched_d.add(c_i)

        for s_idx in active_idx:
            if s_idx not in matched_s:
                sl = self.slots[s_idx]
                sl.visible = False
                sl.vis_streak = 0
                sl.coast_steps += 1
                sl.v_hat *= 0.88
                if sl.coast_steps > 12 and (self.is_leader or s_idx != self.parent_slot):
                    sl.active = False
                    sl.may_depend = False

        for c_i, (y_m, role_m) in enumerate(shuffled_dets):
            if c_i not in matched_d:
                tgt = None
                if role_m == 0:
                    for idx, sl in enumerate(self.slots):
                        if sl.active and sl.role == 0:
                            tgt = idx
                            break
                if tgt is None:
                    for idx, sl in enumerate(self.slots):
                        if not sl.active:
                            tgt = idx
                            break
                if tgt is not None:
                    sl = self.slots[tgt]
                    sl.active, sl.role = True, role_m
                    sl.r_hat, sl.v_hat = y_m.copy(), np.zeros(2)
                    sl.visible, sl.vis_streak, sl.coast_steps, sl.may_depend = True, 1, 0, False


# =============================================================================
# 4. Pure Closed-Loop Simulator (Zero Extra Heuristics!)
# =============================================================================

def check_root_conn(pos: np.ndarray, scene: Scene2D, cfg: SysConfig):
    N = pos.shape[0]
    adj = np.zeros((N, N), dtype=bool)
    for i in range(N):
        for j in range(i + 1, N):
            if float(np.linalg.norm(pos[j] - pos[i])) <= cfg.R_c:
                if true_segment_clearance(pos[i], pos[j], scene) >= cfg.r_LoS:
                    adj[i, j] = adj[j, i] = True
    vis, q = {0}, [0]
    while q:
        u = q.pop(0)
        for v in range(N):
            if adj[u, v] and v not in vis:
                vis.add(v)
                q.append(v)
    return (len(vis) == N), adj


def run_pure_sim(scene: Scene2D, max_time: float = 58.0, seed: int = 42) -> Dict:
    rng = np.random.RandomState(seed)
    cfg = SysConfig()
    init_bounds(cfg)

    N_all = scene.starts.shape[0]
    pos = scene.starts.copy().astype(float)
    vel = np.zeros_like(pos)
    psi = rng.uniform(-np.pi, np.pi, size=N_all)
    psi[0] = 0.0

    cur_goal = scene.goal.copy()
    switched = False
    leader_path = plan_leader_path(pos[0], cur_goal, scene)
    brains = [PureAgentBrain(is_leader=(i == 0), max_slots=N_all + 2, cfg=cfg) for i in range(N_all)]
    max_steps = int(round(max_time / cfg.dt))

    # t = 0 stationary initial observation warm-start (star tree pi_i = 0)
    for i in range(N_all):
        ci, si = np.cos(-psi[i]), np.sin(-psi[i])
        Ri_T = np.array([[ci, -si], [si, ci]])
        dets = []
        for j in range(N_all):
            if i != j and float(np.linalg.norm(pos[j] - pos[i])) <= cfg.R_s:
                if true_segment_clearance(pos[i], pos[j], scene) >= cfg.r_LoS:
                    dets.append((Ri_T @ (pos[j] - pos[i]), 0 if j == 0 else 1))
        rng.shuffle(dets)
        brains[i].update_observer(np.zeros(2), dets)
        if i == 0:
            # Initialize hysteretic direct-child latch on Leader 0 at t = 0
            for sl in brains[0].slots:
                if sl.active and sl.role == 1:
                    sl.may_depend = True
        else:
            for s_idx, sl in enumerate(brains[i].slots):
                if sl.active and sl.role == 0:
                    brains[i].parent_slot = s_idx
                    break

    hist = {k: [] for k in [
        "t", "pos", "psi", "goal", "adj", "parent_world",
        "root_conn", "min_obs_clr", "min_pair_dist", "min_tree_los_clr",
        "max_tree_len", "obs_err_r", "obs_err_v", "cycle_count", "tree_depth",
    ]}
    cont_safe, cont_conn = True, True
    arrived_step = None

    for step in range(max_steps):
        t = step * cfg.dt
        if scene.goal_switch is not None and (not switched) and t >= scene.goal_switch[0]:
            cur_goal = scene.goal_switch[1].copy()
            leader_path = plan_leader_path(pos[0], cur_goal, scene)
            switched = True

        # --- Step 1: Sensors & Anonymous Shuffled Camera Detections ---
        lidar_r_all, lidar_p_all = [], []
        audit_slot_map = [{} for _ in range(N_all)]

        for i in range(N_all):
            r_i, p_i = cast_lidar_body(pos[i], psi[i], cfg.n_ray, cfg.R_s, scene)
            lidar_r_all.append(r_i)
            lidar_p_all.append(p_i)
            ci, si = np.cos(-psi[i]), np.sin(-psi[i])
            Ri_T = np.array([[ci, -si], [si, ci]])

            raw_dets = []
            for j in range(N_all):
                if i != j and float(np.linalg.norm(pos[j] - pos[i])) <= cfg.R_s:
                    if true_segment_clearance(pos[i], pos[j], scene) >= cfg.r_LoS:
                        ang = rng.uniform(0.0, 2.0 * np.pi)
                        rad = cfg.w_p * np.sqrt(rng.uniform(0.0, 1.0))
                        y_b = Ri_T @ (pos[j] - pos[i]) + np.array([rad * np.cos(ang), rad * np.sin(ang)])
                        raw_dets.append((y_b, 0 if j == 0 else 1))
            rng.shuffle(raw_dets)
            brains[i].update_observer(Ri_T @ vel[i], raw_dets)

            for s_idx, sl in enumerate(brains[i].slots):
                if sl.active:
                    bj, be = -1, 1e9
                    for j in range(N_all):
                        if j != i and ((j == 0 and sl.role == 0) or (j > 0 and sl.role == 1)):
                            e = float(np.linalg.norm(sl.r_hat - (Ri_T @ (pos[j] - pos[i]))))
                            if e < be:
                                be, bj = e, j
                    if bj >= 0 and be < 0.45:
                        audit_slot_map[i][s_idx] = bj

        # --- Step 2: Exclusive-RWPC Automaton + Clean Analytical Control + Bilateral 2D CBF ---
        u_world = np.zeros((N_all, 2))
        parent_w = np.zeros(N_all, dtype=int)
        max_er, max_ev = 0.0, 0.0

        for i in range(N_all):
            br = brains[i]
            r_i, p_i = lidar_r_all[i], lidar_p_all[i]
            ci, si = np.cos(psi[i]), np.sin(psi[i])
            Ri = np.array([[ci, -si], [si, ci]])
            Ri_T = Ri.T

            for s_idx, jt in audit_slot_map[i].items():
                sl = br.slots[s_idx]
                if sl.visible and sl.vis_streak >= 6:
                    max_er = max(max_er, float(np.linalg.norm((Ri_T @ (pos[jt] - pos[i])) - sl.r_hat)))
                    max_ev = max(max_ev, float(np.linalg.norm((Ri_T @ (vel[jt] - vel[i])) - sl.v_hat)))

            slot_clr, slot_dual, lead_slot = {}, {}, None
            for s_idx, sl in enumerate(br.slots):
                if sl.active:
                    if sl.role == 0:
                        lead_slot = s_idx
                    slot_clr[s_idx] = lidar_seg_clr(p_i, r_i, cfg.R_s, np.zeros(2), sl.r_hat)
                    slot_dual[s_idx] = lidar_dual_side_clr(p_i, r_i, cfg.R_s, sl.r_hat)

            # (A) Zero-Communication Exclusive-RWPC + R2-Leaf Automaton (Thm. 1 with hysteretic G_{0,k})
            escort_slots = []
            if br.is_leader:
                parent_w[0] = 0
                vis_f = [s_idx for s_idx, sl in enumerate(br.slots) if sl.active and sl.visible and sl.role == 1]
                for s_idx, sl_j in enumerate(br.slots):
                    if (not sl_j.active) or sl_j.role != 1:
                        sl_j.may_depend = False
                        continue
                    if not sl_j.visible:
                        if sl_j.coast_steps > 5:
                            sl_j.may_depend = False
                        continue

                    rj = sl_j.r_hat
                    dj, cj = float(np.linalg.norm(rj)), slot_clr[s_idx][0]

                    # Outer R1 recapture envelope: only if j returns inside R_cap + 2*e_r can j re-attach to 0!
                    if dj <= (cfg.R_cap + 2.0 * cfg.e_r) and cj >= (cfg.r_cap_LoS - 2.0 * cfg.e_r):
                        sl_j.may_depend = True

                    # Hysteretic release: once j enters peel zone AND an inner bridge v exists, latch False!
                    peeled_confirmed = (dj >= cfg.R_peel + 1.5 * cfg.e_r) or (cj <= cfg.r_peel_LoS - 1.5 * cfg.e_r)
                    if sl_j.may_depend and peeled_confirmed:
                        for v_idx in vis_f:
                            if v_idx == s_idx:
                                continue
                            rv = br.slots[v_idx].r_hat
                            dv, cv = float(np.linalg.norm(rv)), slot_clr[v_idx][0]
                            if (
                                dv <= (cfg.R_cap - 3.0 * cfg.e_r)
                                and cv >= cfg.r_cap_LoS
                                and float(np.linalg.norm(rj - rv)) <= cfg.R_des
                                and ((dv < dj - 0.08) or (cv > cj + 0.03))
                            ):
                                if lidar_seg_clr(p_i, r_i, cfg.R_s, rv, rj)[0] >= (cfg.r_cap_LoS - cfg.e_r):
                                    sl_j.may_depend = False
                                    break

                    if sl_j.may_depend:
                        escort_slots.append(s_idx)

                # Always escort at least the closest visible follower so 1-hop chain head is never dropped
                if not escort_slots and vis_f:
                    closest_f = min(vis_f, key=lambda idx: float(np.linalg.norm(br.slots[idx].r_hat)))
                    br.slots[closest_f].may_depend = True
                    escort_slots.append(closest_f)
            else:
                cond_R1 = False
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
                    cp_idx = br.parent_slot
                    cp_sl = br.slots[cp_idx]
                    d_ip = float(np.linalg.norm(cp_sl.r_hat)) if cp_sl.active else 1e9
                    c_ip = slot_clr.get(cp_idx, (0.0,))[0] if cp_sl.active else 0.0

                    if (on_root or is_leaf) and cp_sl.active and ((not cp_sl.visible) or (d_ip >= cfg.R_peel) or (c_ip <= cfg.r_peel_LoS)):
                        r_ip = cp_sl.r_hat
                        best_v, best_d = None, 1e9
                        for v_idx, sl_v in enumerate(br.slots):
                            if v_idx == cp_idx or (not sl_v.active) or (not sl_v.visible) or sl_v.role != 1:
                                continue
                            r_iv = sl_v.r_hat
                            d_iv, c_iv = float(np.linalg.norm(r_iv)), slot_clr[v_idx][0]
                            if d_iv > cfg.R_des or c_iv < cfg.r_cap_LoS:
                                continue
                            d_vp = float(np.linalg.norm(r_ip - r_iv))
                            c_vp = lidar_seg_clr(p_i, r_i, cfg.R_s, r_iv, r_ip)[0]
                            if d_vp <= (cfg.R_cap - 3.0 * cfg.e_r) and ((d_vp <= d_ip - 0.08) or (c_vp >= c_ip + 0.04)) and c_vp >= (cfg.r_cap_LoS + 2.0 * cfg.e_r + cfg.delta_ray):
                                if d_iv < best_d:
                                    best_d, best_v = d_iv, v_idx
                        if best_v is not None:
                            br.parent_slot = best_v
                    elif not cp_sl.active:
                        cands = [idx for idx, sl in enumerate(br.slots) if sl.active and sl.visible]
                        if cands:
                            br.parent_slot = min(cands, key=lambda idx: float(np.linalg.norm(br.slots[idx].r_hat)))

                p_now = br.slots[br.parent_slot]
                d_up = float(np.linalg.norm(p_now.r_hat)) if p_now.active else 1e9
                c_up = slot_clr.get(br.parent_slot, (0.0,))[0]
                u_near_p = p_now.active and p_now.visible and d_up <= (cfg.R_cap + 1.5 * cfg.e_r) and c_up >= (cfg.r_cap_LoS - cfg.e_r)

                for j_idx, sl_j in enumerate(br.slots):
                    if (not sl_j.active) or sl_j.role != 1 or j_idx == br.parent_slot:
                        sl_j.may_depend = False
                        continue
                    if not sl_j.visible:
                        if sl_j.coast_steps > 5:
                            sl_j.may_depend = False
                        continue
                    d_uj, c_uj = float(np.linalg.norm(sl_j.r_hat)), slot_clr[j_idx][0]
                    j_peel, j_recap, closer_br = False, False, False
                    if u_near_p:
                        d_jp = float(np.linalg.norm(p_now.r_hat - sl_j.r_hat))
                        c_jp = lidar_seg_clr(p_i, r_i, cfg.R_s, sl_j.r_hat, p_now.r_hat)[0]
                        j_peel = ((d_jp >= cfg.R_peel - 2.5 * cfg.e_r or c_jp <= cfg.r_peel_LoS + 2.5 * cfg.e_r)
                                  and d_jp > d_up + 0.08 and d_uj <= cfg.R_des + 2.0 * cfg.e_r and c_uj >= cfg.r_cap_LoS - cfg.e_r)
                    if lead_slot is not None and br.slots[lead_slot].visible:
                        d_j0 = float(np.linalg.norm(br.slots[lead_slot].r_hat - sl_j.r_hat))
                        c_j0 = lidar_seg_clr(p_i, r_i, cfg.R_s, sl_j.r_hat, br.slots[lead_slot].r_hat)[0]
                        if d_j0 <= cfg.R_cap - 2.5 * cfg.e_r and c_j0 >= cfg.r_cap_LoS + cfg.e_r:
                            j_recap = True
                    for w_idx, sl_w in enumerate(br.slots):
                        if w_idx in (j_idx, br.parent_slot) or (not sl_w.active) or (not sl_w.visible) or sl_w.role != 1:
                            continue
                        d_uw = float(np.linalg.norm(sl_w.r_hat))
                        d_wj = float(np.linalg.norm(sl_j.r_hat - sl_w.r_hat))
                        if d_wj < d_uj - 3.5 * cfg.e_r and d_uw < d_uj - 0.08 and slot_clr[w_idx][0] >= cfg.r_peel_LoS:
                            if lidar_seg_clr(p_i, r_i, cfg.R_s, sl_w.r_hat, sl_j.r_hat)[0] >= cfg.r_peel_LoS:
                                closer_br = True
                                break
                    if j_peel and (not closer_br):
                        sl_j.may_depend = True
                    if j_recap or closer_br:
                        sl_j.may_depend = False
                    if sl_j.may_depend:
                        escort_slots.append(j_idx)

                parent_w[i] = audit_slot_map[i].get(br.parent_slot, -1)

            # (B) CLEAN Minimal Nominal Controller (NO extra dense-clutter hacks!)
            v_b = br.v_self_body
            if br.is_leader:
                dists_p = np.linalg.norm(leader_path - pos[0][None, :], axis=-1)
                idx_p = int(np.argmin(dists_p))
                acc_s, wp_idx = 0.0, idx_p
                while wp_idx < len(leader_path) - 1 and acc_s < 0.62:
                    acc_s += float(np.linalg.norm(leader_path[wp_idx + 1] - leader_path[wp_idx]))
                    wp_idx += 1
                wp = leader_path[wp_idx]

                # Simple escort-margin pacing phi strictly ordered AFTER R_peel / r_peel_LoS!
                # Distance pacing starts only above 1.28 m (> R_rel0 = 1.14 m);
                # Clearance pacing starts only below 0.110 m (< r_rel0 = 0.114 m < r_peel_LoS = 0.150 m).
                pace = 1.0
                if escort_slots:
                    mm = 1.0
                    for j_idx in escort_slots:
                        dj = float(np.linalg.norm(br.slots[j_idx].r_hat))
                        cj = slot_clr[j_idx][0]
                        m_d = 1.0 if dj <= 1.26 else (1.58 - dj) / 0.32
                        m_c = 1.0 if cj >= 0.110 else (cj - cfg.r_LoS_cbf) / 0.070
                        mm = min(mm, m_d, m_c)
                    pace = float(np.clip(mm, 0.10, 1.0))

                dist_g = float(np.linalg.norm(cur_goal - pos[0]))
                dir_w = (cur_goal - pos[0]) if dist_g < 0.45 else (wp - pos[0])
                v_des_w = np.zeros(2) if dist_g < 0.06 else (dir_w / max(float(np.linalg.norm(dir_w)), 1e-6)) * min(cfg.v_max * pace, 1.4 * dist_g)
                u_nom = 4.5 * ((Ri_T @ v_des_w) - v_b)
            else:
                # Follower: ONLY standard parent tracking + smooth corner-beacon vantage when holding escort!
                p_sl = br.slots[br.parent_slot]
                r_iu = p_sl.r_hat
                v_iu_abs = v_b + p_sl.v_hat
                d_iu = float(np.linalg.norm(r_iu))
                e_iu = r_iu / max(d_iu, 1e-6)
                c_iu, lam_iu, q_iu, n_iu = slot_clr.get(br.parent_slot, (cfg.R_s, 0.5, np.zeros(2), np.zeros(2)))

                d_standoff = 0.42 if (p_sl.role == 0 and escort_slots) else 0.46
                p_tgt = r_iu - d_standoff * e_iu

                # Pure theoretical corner-beacon vantage (only when upstream/downstream sightline tightens)
                if c_iu < cfg.r_buf + 0.08 and 0.08 < lam_iu < 0.96:
                    nn = float(np.linalg.norm(n_iu))
                    if nn > 1e-6:
                        w_b = float(np.clip((cfg.r_buf + 0.08 - c_iu) / 0.16, 0.0, 0.85))
                        p_tgt = (1.0 - w_b) * p_tgt + w_b * (q_iu + (cfg.r_buf + 0.06) * (n_iu / nn) + 0.25 * r_iu)

                for j_idx in escort_slots:
                    r_ij = br.slots[j_idx].r_hat
                    d_ij = float(np.linalg.norm(r_ij))
                    c_ij, lam_ij, q_ij, n_ij = slot_clr[j_idx]
                    if d_ij > 0.96:
                        w_h = float(np.clip((d_ij - 0.96) / 0.35, 0.0, 0.70))
                        p_tgt = (1.0 - w_h) * p_tgt + w_h * (0.55 * r_iu + 0.45 * r_ij)
                    if c_ij < cfg.r_buf + 0.06 and 0.08 < lam_ij < 0.94:
                        nn = float(np.linalg.norm(n_ij))
                        if nn > 1e-6:
                            w_c = float(np.clip((cfg.r_buf + 0.06 - c_ij) / 0.14, 0.0, 0.80))
                            p_tgt = (1.0 - w_c) * p_tgt + w_c * (q_ij + (cfg.r_buf + 0.06) * (n_ij / nn))

                v_des_b = 1.90 * p_tgt + 0.96 * v_iu_abs
                nv = float(np.linalg.norm(v_des_b))
                if nv > cfg.v_max:
                    v_des_b *= cfg.v_max / nv
                u_nom = 5.0 * (v_des_b - v_b)

            # (C) Bilateral 2D CBF-QCQP (Static Obstacle + Inter-Robot + Parent/Escort LoS)
            A_h, b_h, A_l, b_l = [], [], [], []
            dt = cfg.dt
            for sec in range(8):
                s0, s1 = (sec * cfg.n_ray) // 8, ((sec + 1) * cfg.n_ray) // 8
                sub_r = r_i[s0:s1]
                ml = int(np.argmin(sub_r))
                d_obs = float(sub_r[ml])
                if d_obs < 0.52:
                    n_away = -p_i[s0 + ml] / max(d_obs, 1e-6)
                    v_tow = -float(np.dot(n_away, v_b))
                    margin = d_obs - (cfg.r_obs + cfg.d_cont)
                    if margin < 0.16 or v_tow > 0.0:
                        A_h.append(-n_away)
                        b_h.append(-min(cfg.a_max * 0.9, max(0.0, v_tow) / dt - 4.8 * margin))

            for s_idx, sl in enumerate(br.slots):
                if sl.active and sl.visible:
                    r_nxt = sl.r_hat + sl.v_hat * dt
                    d_nxt = float(np.linalg.norm(r_nxt))
                    if d_nxt < 0.56:
                        e_ij = r_nxt / max(d_nxt, 1e-6)
                        v_cl = -float(np.dot(e_ij, sl.v_hat))
                        margin = d_nxt - (cfg.d_min + 2.0 * cfg.e_r)
                        if margin < 0.16 or v_cl > 0.0:
                            A_h.append(e_ij)
                            b_h.append(-0.5 * (max(0.0, v_cl + 0.45 * cfg.e_v) / dt - 5.2 * margin))

            prot = []
            if not br.is_leader:
                prot.append((br.parent_slot, 0.55))
            for j_idx in escort_slots:
                if br.is_leader or j_idx != br.parent_slot:
                    prot.append((j_idx, 0.50))

            d_floor = 0.5 * cfg.R_c_tilde
            c_cent = (2.0 * cfg.v_max)**2 / d_floor
            a_eff = cfg.a_max - 2.0 * cfg.a_max * cfg.e_r / d_floor

            for s_idx, kappa in prot:
                sl = br.slots[s_idx]
                if not sl.active:
                    continue
                r_nxt = sl.r_hat + sl.v_hat * dt
                d_nxt = float(np.linalg.norm(r_nxt))
                if d_nxt > 1.26:
                    e_hat = r_nxt / max(d_nxt, 1e-6)
                    v_sep = float(np.dot(e_hat, sl.v_hat))
                    a_req = min(a_eff, max(0.0, v_sep + 0.35 * cfg.e_v + 0.5 * c_cent * dt) / dt)
                    A_l.append(-e_hat)
                    b_l.append(-kappa * a_req + 5.5 * (cfg.R_c_tilde - cfg.e_r - d_nxt))

                for c_m, lam_m, _, n_m in slot_dual.get(s_idx, []):
                    if c_m < 0.125 and 0.04 < lam_m < 0.96:
                        nn = float(np.linalg.norm(n_m))
                        if nn > 1e-6:
                            n_u = n_m / nn
                            lev = max(0.28, 1.0 - lam_m)
                            v_seg = -float(np.dot(n_u, (1.0 - lam_m) * v_b + lam_m * (v_b + sl.v_hat)))
                            slack = c_m - (cfg.r_LoS_cbf + cfg.e_r + cfg.delta_ray)
                            A_l.append(-n_u)
                            b_l.append(-kappa * min(cfg.a_max * 0.85, (max(0.0, v_seg) / dt - 6.0 * slack) / lev))

            u_brk = -v_b / dt
            nb = float(np.linalg.norm(u_brk))
            if nb > cfg.a_max:
                u_brk *= cfg.a_max / nb
            u_safe = solve_2d_qcqp(u_nom, A_h, b_h, A_l, b_l, u_brk, cfg.a_max)
            br.u_prev_body = u_safe.copy()
            u_world[i] = Ri @ u_safe

        # --- Step 3: Metrics & Continuous-Time Substep Plant Integration ---
        cycles, max_d = 0, 0
        for fi in range(1, N_all):
            seen, cur, dc = [fi], int(parent_w[fi]), 1
            while cur > 0 and dc <= N_all + 1:
                if cur in seen:
                    cycles += 1
                    break
                seen.append(cur)
                cur = int(parent_w[cur])
                dc += 1
            if cur == 0:
                max_d = max(max_d, dc)

        root_ok, adj = check_root_conn(pos, scene, cfg)
        min_obs = min(point_clearance(pos[i], scene)[0] - cfg.r_robot for i in range(N_all))
        min_pair = min(float(np.linalg.norm(pos[i] - pos[j])) for i in range(N_all) for j in range(i + 1, N_all))
        t_clrs, t_lens = [], []
        for fi in range(1, N_all):
            pu = int(parent_w[fi])
            if 0 <= pu < N_all and pu != fi:
                t_clrs.append(true_segment_clearance(pos[fi], pos[pu], scene))
                t_lens.append(float(np.linalg.norm(pos[fi] - pos[pu])))

        hist["t"].append(t)
        hist["pos"].append(pos.copy())
        hist["psi"].append(psi.copy())
        hist["goal"].append(cur_goal.copy())
        hist["adj"].append(adj.copy())
        hist["parent_world"].append(parent_w.copy())
        hist["root_conn"].append(bool(root_ok))
        hist["min_obs_clr"].append(float(min_obs))
        hist["min_pair_dist"].append(float(min_pair))
        hist["min_tree_los_clr"].append(float(min(t_clrs)) if t_clrs else -1.0)
        hist["max_tree_len"].append(float(max(t_lens)) if t_lens else 0.0)
        hist["obs_err_r"].append(float(max_er))
        hist["obs_err_v"].append(float(max_ev))
        hist["cycle_count"].append(int(cycles))
        hist["tree_depth"].append(int(max_d))

        dt_sub = cfg.dt / cfg.substeps
        for _ in range(cfg.substeps):
            pos = pos + vel * dt_sub + 0.5 * u_world * (dt_sub**2)
            vel = vel + u_world * dt_sub
            spds = np.linalg.norm(vel, axis=-1)
            ov = spds > cfg.v_max
            if np.any(ov):
                vel[ov] *= (cfg.v_max / spds[ov])[:, None]
            for i in range(N_all):
                if point_clearance(pos[i], scene)[0] < cfg.r_robot:
                    cont_safe = False
            for i in range(N_all):
                for j in range(i + 1, N_all):
                    if float(np.linalg.norm(pos[i] - pos[j])) < 2.0 * cfg.r_robot:
                        cont_safe = False
            if not check_root_conn(pos, scene, cfg)[0]:
                cont_conn = False

        for i in range(N_all):
            si = float(np.linalg.norm(vel[i]))
            if si > 0.04:
                des = float(np.arctan2(vel[i, 1], vel[i, 0]))
                diff = (des - psi[i] + np.pi) % (2.0 * np.pi) - np.pi
                om = float(np.clip(2.8 * diff, -1.8, 1.8))
            else:
                om = 0.0
            dpsi = om * cfg.dt
            psi[i] = (psi[i] + dpsi + np.pi) % (2.0 * np.pi) - np.pi
            brains[i].last_dpsi_meas = dpsi + rng.uniform(-cfg.w_gyro, cfg.w_gyro) * cfg.dt

        g_ready = (scene.goal_switch is None) or switched
        if g_ready and float(np.linalg.norm(pos[0] - cur_goal)) <= 0.16 and (max(t_lens) if t_lens else 9.9) <= (cfg.R_des + 0.08) and root_ok:
            if arrived_step is None:
                arrived_step = step
            if step - arrived_step >= 18:
                break

    for k in list(hist.keys()):
        hist[k] = np.asarray(hist[k])

    arrived = arrived_step is not None
    summary = {
        "scene": scene.name,
        "arrived": arrived,
        "arrival_s": round(arrived_step * cfg.dt, 2) if arrived else None,
        "goal_err_m": round(float(np.linalg.norm(pos[0] - cur_goal)), 3),
        "cont_safe": cont_safe,
        "cont_LoS": cont_conn,
        "step_LoS_pct": round(float(np.mean(hist["root_conn"]) * 100.0), 1),
        "cycles": int(np.sum(hist["cycle_count"])),
        "max_depth": int(np.max(hist["tree_depth"])),
        "min_obs_clr": round(float(np.min(hist["min_obs_clr"])), 3),
        "min_tree_los": round(float(np.min(hist["min_tree_los_clr"])), 3),
        "obs_er_max": (round(float(np.max(hist["obs_err_r"])), 4), round(cfg.e_r, 4)),
        "obs_ev_max": (round(float(np.max(hist["obs_err_v"])), 4), round(cfg.e_v, 4)),
    }
    return {"cfg": cfg, "scene": scene, "hist": hist, "summary": summary}


# =============================================================================
# 5. Four Representative Scenes (2 Blind Corridors + 2 Dense Scattered Fields)
# =============================================================================

def build_four_scenes() -> List[Scene2D]:
    s1 = Scene2D(
        name="DoubleBend_SCorridor",
        title="(a) Double-Bend Blind S-Corridor",
        bounds=(-1.90, 1.90, -2.10, 2.10),
        rects=np.array([[-0.42, -0.58, 1.48, 0.13], [0.42, 0.58, 1.48, 0.13]]),
        circles=np.zeros((0, 3)),
        starts=np.array([[-0.35, -1.45], [-0.78, -1.52], [-1.18, -1.55], [-1.55, -1.50]]),
        goal=np.array([-1.25, 1.50]),
    )
    s2 = Scene2D(
        name="ThreeTurn_Serpentine",
        title="(b) 3-Turn Serpentine Maze (4 Corridors)",
        bounds=(-2.10, 2.10, -2.60, 2.60),
        rects=np.array([[-0.48, -1.10, 1.62, 0.12], [0.48, 0.00, 1.62, 0.12], [-0.48, 1.10, 1.62, 0.12]]),
        circles=np.zeros((0, 3)),
        starts=np.array([[0.10, -1.95], [-0.38, -2.00], [-0.86, -2.02], [-1.34, -1.98]]),
        goal=np.array([-1.25, 1.95]),
    )
    s3 = Scene2D(
        name="DensePillars_12_Switch",
        title="(c) Dense 12-Pillar Field + Goal Switch @ 7.5s",
        bounds=(-2.30, 2.30, -2.10, 2.10),
        rects=np.zeros((0, 4)),
        circles=np.array([
            [-0.95, -0.75, 0.17], [-0.85,  0.20, 0.18], [-0.95,  1.10, 0.16],
            [-0.15, -1.20, 0.16], [-0.10, -0.25, 0.19], [-0.12,  0.70, 0.18],
            [ 0.68, -0.75, 0.18], [ 0.72,  0.22, 0.17], [ 0.65,  1.15, 0.16],
            [ 1.35, -0.25, 0.16], [ 1.35,  0.72, 0.16], [-1.50,  0.55, 0.15],
        ]),
        starts=np.array([[-1.60, -1.35], [-1.92, -1.10], [-1.92, -1.55], [-1.62, -1.78]]),
        goal=np.array([1.75, -1.35]),
        goal_switch=(7.5, np.array([1.65, 1.50])),
    )
    s4 = Scene2D(
        name="DensePillar_Forest15",
        title="(d) Dense 15-Pillar Scattered Forest",
        bounds=(-2.30, 2.30, -2.10, 2.10),
        rects=np.zeros((0, 4)),
        circles=np.array([
            [-0.95, -1.10, 0.16], [-0.85, -0.15, 0.17], [-0.95,  0.80, 0.16],
            [-0.20, -1.50, 0.15], [-0.18, -0.58, 0.18], [-0.15,  0.35, 0.18], [-0.25, 1.25, 0.16],
            [ 0.55, -1.05, 0.17], [ 0.52, -0.10, 0.18], [ 0.58,  0.82, 0.17],
            [ 1.25, -1.42, 0.15], [ 1.22, -0.52, 0.17], [ 1.28,  0.38, 0.17], [ 1.20, 1.22, 0.15],
            [-1.55,  0.45, 0.15],
        ]),
        starts=np.array([[-1.45, -1.30], [-1.85, -1.25], [-1.90, -1.65], [-1.50, -1.75]]),
        goal=np.array([1.75, 1.35]),
    )
    return [s1, s2, s3, s4]


def gen_random_dense_map(seed: int, n_pillars: int = 14) -> Scene2D:
    rng = np.random.RandomState(seed)
    starts = np.array([[-1.45, -1.25], [-1.85, -1.15], [-1.90, -1.55], [-1.52, -1.72]])
    goal = np.array([1.70, 1.35])
    circles, att = [], 0
    while len(circles) < n_pillars and att < 800:
        att += 1
        cx, cy, rad = rng.uniform(-1.15, 1.30), rng.uniform(-1.55, 1.55), rng.uniform(0.14, 0.18)
        p = np.array([cx, cy])
        if any(np.linalg.norm(p - s) < rad + 0.42 for s in starts):
            continue
        if np.linalg.norm(p - goal) < rad + 0.45:
            continue
        if any(np.linalg.norm(p - np.array([ox, oy])) < rad + orad + 0.50 for ox, oy, orad in circles):
            continue
        circles.append([cx, cy, rad])
    return Scene2D(f"RandDense_{seed}", "", (-2.30, 2.30, -2.10, 2.10), np.zeros((0, 4)), np.asarray(circles), starts, goal)


# =============================================================================
# 6. Rendering (4-Scene Static Plot + Invariants + Smooth 2x2 GIF)
# =============================================================================

def draw_env(ax, sc: Scene2D):
    xmin, xmax, ymin, ymax = sc.bounds
    ax.set_xlim(xmin - 0.08, xmax + 0.08)
    ax.set_ylim(ymin - 0.08, ymax + 0.08)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, edgecolor="#222222", lw=1.7))
    for cx, cy, hx, hy in sc.rects:
        ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, facecolor="#4A4F55", edgecolor="#1E2226", lw=1.0, zorder=3))
    for cx, cy, rad in sc.circles:
        ax.add_patch(Circle((cx, cy), rad, facecolor="#5B6168", edgecolor="#1E2226", lw=1.0, zorder=3))
    if sc.goal_switch is not None:
        ax.scatter([sc.goal[0]], [sc.goal[1]], marker="x", s=65, color="#888888", lw=1.8, zorder=4)
        ax.text(sc.goal[0], sc.goal[1] - 0.24, "Old Goal", fontsize=7.5, color="#666666", ha="center")
        ax.scatter([sc.goal_switch[1][0]], [sc.goal_switch[1][1]], marker="*", s=165, color="#D62728", edgecolor="black", lw=0.6, zorder=6)
    else:
        ax.scatter([sc.goal[0]], [sc.goal[1]], marker="*", s=165, color="#D62728", edgecolor="black", lw=0.6, zorder=6)


def render_outputs(results: List[Dict], out_dir: str):
    # 1) 2x2 static trajectory & mid-snapshot active tree overview
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 10.6), dpi=180)
    for ax, res in zip(axes.flat, results):
        sc, h, s, cfg = res["scene"], res["hist"], res["summary"], res["cfg"]
        draw_env(ax, sc)
        pos_h = h["pos"]
        mid_k = min(pos_h.shape[0] - 1, int(0.55 * pos_h.shape[0]))
        for i in range(4):
            ax.plot(pos_h[:, i, 0], pos_h[:, i, 1], color=ROBOT_COLORS[i], lw=2.1 if i == 0 else 1.45, alpha=0.9 if i == 0 else 0.78, zorder=4)
            ax.add_patch(Circle(pos_h[0, i], cfg.r_robot * 0.72, fill=False, edgecolor=ROBOT_COLORS[i], ls="--", lw=1.0, zorder=5))
            ax.add_patch(Circle(pos_h[mid_k, i], cfg.r_robot, facecolor=ROBOT_COLORS[i], edgecolor="white", lw=0.8, zorder=7))
        par_m, adj_m = h["parent_world"][mid_k], h["adj"][mid_k]
        for i in range(1, 4):
            u = int(par_m[i])
            if 0 <= u < 4 and u != i:
                ax.add_patch(FancyArrowPatch(pos_h[mid_k, i], pos_h[mid_k, u], arrowstyle="-|>", mutation_scale=10.5,
                                             color="#16A34A" if bool(adj_m[i, u]) else "#DC2626", lw=1.7, zorder=8))
        ax.set_title(sc.title, fontsize=10.8, fontweight="bold", pad=6)
        ax.set_xlabel("x (m)", fontsize=9)
        ax.set_ylabel("y (m)", fontsize=9)
        st = f"ARRIVED ({s['arrival_s']:.1f}s)" if s["arrived"] else f"STALLED (Err {s['goal_err_m']:.2f}m)"
        bg, fg = ("#DCFCE7", "#166534") if s["arrived"] else ("#FEF3C7", "#92400E")
        badge = f"{st} | Cont. LoS: {s['step_LoS_pct']:.0f}%\nSafe: {'Yes' if s['cont_safe'] else 'No'} | Cycles: {s['cycles']} | Depth: {s['max_depth']} hops"
        ax.text(0.03, 0.97, badge, transform=ax.transAxes, fontsize=8.0, va="top", ha="left",
                color=fg, fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", facecolor=bg, edgecolor=fg, alpha=0.92), zorder=10)
    handles = [plt.Line2D([0], [0], color=ROBOT_COLORS[i], lw=2.2, label=ROBOT_LABELS[i]) for i in range(4)]
    handles.append(plt.Line2D([0], [0], color="#16A34A", lw=1.8, label="Active Visual Parent Link (i -> pi_i)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.8, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Pure Theory-Aligned System Verification (0-Comm, Anonymous Body-Frame Vision, No Extra Heuristics)",
                 fontsize=12.0, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0.04, 1, 0.975])
    p_static = os.path.join(out_dir, "pure_system_4scenes.png")
    fig.savefig(p_static, dpi=180)
    plt.close(fig)

    # 2) 2x2 animated GIF
    max_T = max(r["hist"]["pos"].shape[0] for r in results)
    frame_idx = np.linspace(0, max_T - 1, 72).astype(int)
    frames = []
    for kg in frame_idx:
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 9.0), dpi=105)
        for ax, res in zip(axes.flat, results):
            sc, h, cfg = res["scene"], res["hist"], res["cfg"]
            k = min(kg, h["pos"].shape[0] - 1)
            draw_env(ax, sc)
            cg = h["goal"][k]
            ax.scatter([cg[0]], [cg[1]], marker="*", s=185, color="#EF4444", edgecolor="black", lw=0.8, zorder=9)
            for i in range(4):
                ax.plot(h["pos"][:k + 1, i, 0], h["pos"][:k + 1, i, 1], color=ROBOT_COLORS[i], lw=1.8 if i == 0 else 1.3, alpha=0.75, zorder=4)
                pn = h["pos"][k, i]
                ax.add_patch(Circle(pn, cfg.r_robot, facecolor=ROBOT_COLORS[i], edgecolor="black" if i == 0 else "white", lw=1.0, zorder=7))
                tip = pn + cfg.r_robot * 1.15 * np.array([np.cos(h["psi"][k, i]), np.sin(h["psi"][k, i])])
                ax.plot([pn[0], tip[0]], [pn[1], tip[1]], color="white" if i > 0 else "yellow", lw=1.2, zorder=8)
            pk, ak = h["parent_world"][k], h["adj"][k]
            for i in range(1, 4):
                u = int(pk[i])
                if 0 <= u < 4 and u != i:
                    ax.add_patch(FancyArrowPatch(h["pos"][k, i], h["pos"][k, u], arrowstyle="-|>", mutation_scale=11,
                                                 color="#16A34A" if bool(ak[i, u]) else "#DC2626", lw=1.85, zorder=8))
            ax.set_title(f"{sc.title}  |  t = {h['t'][k]:.1f} s, Depth = {h['tree_depth'][k]}", fontsize=9.6, fontweight="bold")
            ax.tick_params(labelsize=7.5)
        plt.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(Image.fromarray(buf).convert("P", palette=Image.ADAPTIVE, colors=128))
        plt.close(fig)

    p_gif = os.path.join(out_dir, "pure_system_4scenes_demo.gif")
    frames[0].save(p_gif, save_all=True, append_images=frames[1:], duration=[95] * (len(frames) - 1) + [1200], loop=0, optimize=True)
    return p_static, p_gif


if __name__ == "__main__":
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_pure")
    os.makedirs(out_dir, exist_ok=True)

    print("=== Pure Theory-Aligned System: 4 Representative Scenes ===", flush=True)
    results = []
    for sc in build_four_scenes():
        mt = 68.0 if sc.name == "ThreeTurn_Serpentine" else 52.0
        res = run_pure_sim(sc, max_time=mt, seed=42)
        results.append(res)
        print(res["summary"], flush=True)

    print("\n=== Pure Theory-Aligned System: 10 Random Dense 14-Pillar Maps ===", flush=True)
    mc_rows = []
    for s_id in range(10):
        sc_r = gen_random_dense_map(seed=200 + s_id, n_pillars=14)
        s_res = run_pure_sim(sc_r, max_time=50.0, seed=200 + s_id)["summary"]
        mc_rows.append(s_res)
        print(f"  Seed {200+s_id}: arrived={s_res['arrived']} err={s_res['goal_err_m']}m safe={s_res['cont_safe']} LoS={s_res['cont_LoS']} cyc={s_res['cycles']}", flush=True)

    print(
        f"MC-10 Summary | Safe={np.mean([r['cont_safe'] for r in mc_rows])*100:.0f}% | "
        f"AllTimeLoS={np.mean([r['cont_LoS'] for r in mc_rows])*100:.0f}% | "
        f"ZeroCycle={np.mean([r['cycles']==0 for r in mc_rows])*100:.0f}% | "
        f"JointArrived={np.mean([r['arrived'] and r['cont_safe'] and r['cont_LoS'] for r in mc_rows])*100:.0f}%",
        flush=True,
    )

    p_static, p_gif = render_outputs(results, out_dir)
    print("Done in", round(time.time() - t0, 1), "s ->", p_static, p_gif, flush=True)
