"""Exact 2-D world geometry parser and unified physical metric evaluator for Gazebo SDF worlds."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _parse_pose(el) -> Tuple[float, float, float, float, float, float]:
    if el is None or not el.text:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    vals = [float(x) for x in el.text.strip().split()]
    if len(vals) < 6:
        vals = vals + [0.0] * (6 - len(vals))
    return (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])


def _compose_2d(
    p1: Tuple[float, float, float, float, float, float],
    p2: Tuple[float, float, float, float, float, float],
) -> Tuple[float, float, float, float, float, float]:
    x1, y1, z1, _, _, yaw1 = p1
    x2, y2, z2, _, _, yaw2 = p2
    c, s = math.cos(yaw1), math.sin(yaw1)
    return (
        x1 + c * x2 - s * y2,
        y1 + s * x2 + c * y2,
        z1 + z2,
        0.0,
        0.0,
        yaw1 + yaw2,
    )


def load_gazebo_world_primitives(world_sdf_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse all static obstacle boxes and cylinders from a Gazebo .world file,
    honoring <state> model/link pose and scale overrides loaded by Gazebo.

    Returns:
      boxes: (M_b, 5) float64 array of [cx, cy, sx, sy, yaw]
      cyls:  (M_c, 3) float64 array of [cx, cy, radius]
    """
    root = ET.parse(str(world_sdf_path)).getroot()
    world = root.find("world")
    if world is None:
        return np.zeros((0, 5), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    state_models: Dict[str, Tuple[Tuple[float, float, float, float, float, float] | None, Tuple[float, float, float], Dict[str, Tuple[float, float, float, float, float, float]]]] = {}
    for st in world.findall("state"):
        for sm in st.findall("model"):
            mname = sm.attrib.get("name", "")
            mpose = _parse_pose(sm.find("pose")) if sm.find("pose") is not None else None
            s_el = sm.find("scale")
            mscale = (
                tuple(float(v) for v in s_el.text.strip().split()[:3])
                if (s_el is not None and s_el.text)
                else (1.0, 1.0, 1.0)
            )
            links: Dict[str, Tuple[float, float, float, float, float, float]] = {}
            for sl in sm.findall("link"):
                lname = sl.attrib.get("name", "")
                if sl.find("pose") is not None:
                    links[lname] = _parse_pose(sl.find("pose"))
            state_models[mname] = (mpose, mscale, links)

    boxes: List[List[float]] = []
    cyls: List[List[float]] = []

    for model in world.findall("model"):
        mname = model.attrib.get("name", "")
        if "ground" in mname.lower() or mname == "sun" or mname.startswith("robot_"):
            continue
        mp = _parse_pose(model.find("pose"))
        mscale = (1.0, 1.0, 1.0)
        link_overrides: Dict[str, Tuple[float, float, float, float, float, float]] = {}
        if mname in state_models:
            sm_pose, sm_scale, sm_links = state_models[mname]
            if sm_pose is not None:
                mp = sm_pose
            mscale = sm_scale
            link_overrides = sm_links
        for link in model.findall("link"):
            lname = link.attrib.get("name", "")
            if lname in link_overrides:
                lp = link_overrides[lname]
            else:
                lp = _compose_2d(mp, _parse_pose(link.find("pose")))
            for col in link.findall("collision"):
                cp = _compose_2d(lp, _parse_pose(col.find("pose")))
                box_el = col.find(".//box/size")
                cyl_el = col.find(".//cylinder")
                if box_el is not None and box_el.text:
                    sx, sy, _ = [float(x) for x in box_el.text.strip().split()]
                    boxes.append([cp[0], cp[1], sx * mscale[0], sy * mscale[1], cp[5]])
                elif cyl_el is not None:
                    r_el = cyl_el.find("radius")
                    if r_el is not None and r_el.text:
                        cyls.append([cp[0], cp[1], float(r_el.text.strip()) * max(mscale[0], mscale[1])])

    boxes_arr = np.asarray(boxes, dtype=np.float64) if boxes else np.zeros((0, 5), dtype=np.float64)
    cyls_arr = np.asarray(cyls, dtype=np.float64) if cyls else np.zeros((0, 3), dtype=np.float64)
    return boxes_arr, cyls_arr


def points_to_obstacles_dist(points: np.ndarray, boxes: np.ndarray, cyls: np.ndarray) -> np.ndarray:
    """Vectorized exact Euclidean distance from points (..., 2) to union of boxes and cylinders."""
    orig_shape = points.shape[:-1]
    pts = points.reshape(-1, 2)
    min_d = np.full((pts.shape[0],), 1e6, dtype=np.float64)

    if cyls.shape[0] > 0:
        diff = pts[:, None, :] - cyls[None, :, :2]
        dc = np.maximum(0.0, np.linalg.norm(diff, axis=-1) - cyls[None, :, 2])
        min_d = np.minimum(min_d, np.min(dc, axis=-1))

    if boxes.shape[0] > 0:
        rel = pts[:, None, :] - boxes[None, :, :2]  # (P, B, 2)
        c = np.cos(boxes[None, :, 4])
        s = np.sin(boxes[None, :, 4])
        lx = rel[:, :, 0] * c + rel[:, :, 1] * s
        ly = -rel[:, :, 0] * s + rel[:, :, 1] * c
        ex = np.maximum(0.0, np.abs(lx) - 0.5 * boxes[None, :, 2])
        ey = np.maximum(0.0, np.abs(ly) - 0.5 * boxes[None, :, 3])
        db = np.hypot(ex, ey)
        min_d = np.minimum(min_d, np.min(db, axis=-1))

    return min_d.reshape(orig_shape)


def segment_obstacle_clearance(
    p_i: np.ndarray,
    p_j: np.ndarray,
    boxes: np.ndarray,
    cyls: np.ndarray,
    n_samples: int = 65,
) -> float:
    """Dense segment-to-obstacle clearance d_seg(p_i, p_j; O) in meters."""
    ts = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)[:, None]
    pts = (1.0 - ts) * p_i[None, :] + ts * p_j[None, :]
    return float(np.min(points_to_obstacles_dist(pts, boxes, cyls)))


def is_adj_connected(adj: np.ndarray) -> bool:
    n = adj.shape[0]
    seen = np.zeros((n,), dtype=bool)
    seen[0] = True
    for _ in range(n - 1):
        seen = seen | np.any(seen[:, None] & adj, axis=0)
    return bool(np.all(seen))


def evaluate_gazebo_trajectory(
    positions: np.ndarray,
    timestamps: np.ndarray,
    goals: Sequence[Sequence[float]],
    has_goal_mask: Sequence[bool],
    loop_ms: Sequence[float],
    boxes: np.ndarray,
    cyls: np.ndarray,
    robot_phys_radius_m: float = 0.35,
    comm_range_m: float = 5.28,
    native_comm_range_m: float = 30.0,
    los_corridor_m: float = 0.05,
    goal_tol_m: float = 1.10,
    tree_adj: np.ndarray | None = None,
    comm_bytes_per_robot_step: float = 0.0,
) -> Dict[str, object]:
    """Unified collision-terminated ground-truth physical evaluation over recorded Gazebo trajectory (T, N, 2)."""
    pos = np.asarray(positions, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.float64)
    t_steps, n_robots, _ = pos.shape

    obs_clr = points_to_obstacles_dist(pos, boxes, cyls)  # (T, N)
    obs_col_per_robot = obs_clr < robot_phys_radius_m  # (T, N)
    obs_col_steps = np.any(obs_col_per_robot, axis=-1)  # (T,)

    # Pairwise distances
    diff = pos[:, :, None, :] - pos[:, None, :, :]
    eye = np.eye(n_robots, dtype=bool)[None, :, :]
    pair_d = np.linalg.norm(diff, axis=-1)
    pair_d_masked = np.where(eye, 1e6, pair_d)
    pair_col_per_robot = np.any(pair_d_masked < 2.0 * robot_phys_radius_m, axis=-1)  # (T, N)
    pair_col_steps = np.any(pair_col_per_robot, axis=-1)
    any_col_steps = obs_col_steps | pair_col_steps

    # Goal progress for robots with active targets
    goal_arr = np.zeros((n_robots, 2), dtype=np.float64)
    active_mask = np.asarray(has_goal_mask, dtype=bool)
    for r in range(n_robots):
        if active_mask[r]:
            goal_arr[r] = np.asarray(goals[r][:2], dtype=np.float64)

    active_indices = np.where(active_mask)[0]
    ever_reached_by_t = np.ones((t_steps, n_robots), dtype=bool)
    hit_by_t = np.ones((t_steps, n_robots), dtype=bool)
    for r in active_indices:
        d_rt = np.linalg.norm(pos[:, r, :] - goal_arr[r][None, :], axis=-1)
        hit_rt = d_rt <= goal_tol_m
        hit_by_t[:, r] = hit_rt
        ever_reached_by_t[:, r] = np.maximum.accumulate(hit_rt)

    all_ever_by_t = np.all(ever_reached_by_t, axis=-1)
    raw_all_reached = bool(np.any(all_ever_by_t))
    first_reach_idx = int(np.argmax(all_ever_by_t)) if raw_all_reached else (t_steps - 1)
    raw_robots_reached = int(np.sum(ever_reached_by_t[first_reach_idx, active_indices]))
    raw_reach_time_s = float(ts[first_reach_idx] - ts[0]) if first_reach_idx > 0 else 0.0

    has_any_col = bool(np.any(any_col_steps[: first_reach_idx + 1]))
    first_col_idx = int(np.argmax(any_col_steps[: first_reach_idx + 1])) if has_any_col else t_steps

    # Evaluate full rollout up to task completion (first_reach_idx), while recording exact first collision if any
    end_idx = first_reach_idx
    collision_free = not has_any_col
    colliding_robots = (
        np.where(obs_col_per_robot[first_col_idx] | pair_col_per_robot[first_col_idx])[0].tolist()
        if has_any_col
        else []
    )
    first_col_pos = pos[first_col_idx].tolist() if has_any_col else None

    eval_slice = slice(0, end_idx + 1)

    # Per-step global G_LoS connectivity over trajectory up to completion
    eval_len = end_idx + 1
    los_conn_steps = np.zeros((eval_len,), dtype=bool)
    los_conn_native_steps = np.zeros((eval_len,), dtype=bool)
    tree_intact_steps = np.ones((eval_len,), dtype=bool)
    t_mat = np.asarray(tree_adj, dtype=bool) if tree_adj is not None else None
    max_r = max(comm_range_m, native_comm_range_m)

    for k in range(eval_len):
        adj_matched = np.zeros((n_robots, n_robots), dtype=bool)
        adj_native = np.zeros((n_robots, n_robots), dtype=bool)
        for i in range(n_robots):
            for j in range(i + 1, n_robots):
                d_ij = pair_d[k, i, j]
                if d_ij <= max_r:
                    c_ij = segment_obstacle_clearance(pos[k, i], pos[k, j], boxes, cyls)
                    if c_ij >= los_corridor_m:
                        if d_ij <= native_comm_range_m:
                            adj_native[i, j] = adj_native[j, i] = True
                        if d_ij <= comm_range_m:
                            adj_matched[i, j] = adj_matched[j, i] = True
        los_conn_steps[k] = is_adj_connected(adj_matched)
        los_conn_native_steps[k] = is_adj_connected(adj_native)
        if t_mat is not None:
            tree_intact_steps[k] = bool(np.all(adj_matched[t_mat]))

    ever_reached = ever_reached_by_t[end_idx]
    final_reached = hit_by_t[end_idx]
    all_ever_reached = bool(np.all(ever_reached[active_indices]))
    all_final_reached = bool(np.all(final_reached[active_indices]))
    final_goal_dists = [
        float(np.linalg.norm(pos[end_idx, r, :] - goal_arr[r])) for r in active_indices
    ]

    reach_time_s = raw_reach_time_s
    los_all_steps = bool(np.all(los_conn_steps))
    los_step_pct = 100.0 * float(np.mean(los_conn_steps))
    los_native_all_steps = bool(np.all(los_conn_native_steps))
    los_native_step_pct = 100.0 * float(np.mean(los_conn_native_steps))
    tree_all_steps = bool(np.all(tree_intact_steps))
    tree_step_pct = 100.0 * float(np.mean(tree_intact_steps))
    safety_step_pct = 100.0 * float(1.0 - np.mean(any_col_steps[eval_slice]))

    step_disp = np.linalg.norm(np.diff(pos[eval_slice], axis=0), axis=-1)  # (T'-1, N)
    mean_path_len_m = float(np.mean(np.sum(step_disp, axis=0))) if step_disp.shape[0] > 0 else 0.0

    loop_arr = np.asarray(loop_ms, dtype=np.float64) if len(loop_ms) > 0 else np.zeros((1,))

    return dict(
        steps_recorded=int(t_steps),
        steps_to_completion=int(end_idx + 1),
        duration_s=round(float(ts[-1] - ts[0]) if t_steps > 1 else 0.0, 2),
        reach_time_s=round(reach_time_s, 2),
        n_targeted_robots=int(len(active_indices)),
        robots_ever_reached=raw_robots_reached,
        robots_final_reached=int(np.sum(final_reached[active_indices])),
        all_ever_reached=all_ever_reached,
        all_final_reached=all_final_reached,
        collision_free=collision_free,
        first_col_idx=int(first_col_idx) if has_any_col else -1,
        first_col_pos=first_col_pos,
        colliding_robots=colliding_robots,
        safety_step_pct=round(safety_step_pct, 1),
        los_all_steps=los_all_steps,
        los_step_pct=round(los_step_pct, 1),
        los_native_all_steps=los_native_all_steps,
        los_native_step_pct=round(los_native_step_pct, 1),
        tree_all_steps=tree_all_steps,
        tree_step_pct=round(tree_step_pct, 1),
        safe_los_success=bool(all_ever_reached and collision_free and los_all_steps),
        safe_los_native_success=bool(all_ever_reached and collision_free and los_native_all_steps),
        min_obs_surface_dist_m=round(float(np.min(obs_clr[eval_slice])), 3),
        min_obs_clearance_m=round(float(np.min(obs_clr[eval_slice]) - robot_phys_radius_m), 3),
        min_pair_center_dist_m=round(float(np.min(pair_d_masked[eval_slice])), 3),
        mean_final_goal_dist_m=round(float(np.mean(final_goal_dists)) if final_goal_dists else 0.0, 3),
        mean_path_len_m=round(mean_path_len_m, 2),
        mean_control_ms=round(float(np.mean(loop_arr)), 3),
        p95_control_ms=round(float(np.percentile(loop_arr, 95)), 3),
        comm_bytes_per_robot_step=round(float(comm_bytes_per_robot_step), 1),
    )
