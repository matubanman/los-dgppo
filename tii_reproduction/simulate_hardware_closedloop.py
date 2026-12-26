#!/usr/bin/env python3
"""Portable closed-loop simulator & floorplan/CSV/GIF exporter for physical differential-drive
robots (`r = 0.15 m` / Ø30 cm, slow speed <= 0.20 m/s, 50 Hz continuous nonholonomic physics
+ 10 Hz frozen LoS-DGPPO policy) inside a 3.94 m x 3.26 m motion-capture arena.

Usage:
  python -m tii_reproduction.simulate_hardware_closedloop
  python -m tii_reproduction.simulate_hardware_closedloop --no-gif --out-dir results/hardware_r015m_slow
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image
import yaml

from los_dgppo.algo import AlgoConfig, LosDgppoAlgo
from los_dgppo.env import make_env
from los_dgppo.env.geometry import ObstacleScene, pairwise_segment_clearance, point_to_obstacles_dist
from los_dgppo.env.los_lidar_env import EnvState

ROBOT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

S1_ARENA = (3.94, 3.26)
S1_BARRELS = np.array([
    [-0.75,  1.15],
    [-0.12, -1.34],
    [ 0.04,  0.46],
    [ 0.10,  1.05],
    [ 0.20, -0.69],
], dtype=np.float32)
S1_STARTS = np.array([[-1.52, -0.81], [-1.52, -0.27], [-1.52, 0.27], [-1.52, 0.81]], dtype=np.float32)
S1_GOALS  = np.array([[ 1.48, -0.81], [ 1.48, -0.27], [ 1.48, 0.27], [ 1.48, 0.81]], dtype=np.float32)

S2_ARENA = (3.26, 3.94)
S2_CFG = (0.20, 0.15, -0.15, -0.60, 0.60, 1.63)
S2_STARTS = np.array([[-0.96, -1.44], [-0.46, -1.44], [ 0.04, -1.44], [ 0.54, -1.44]], dtype=np.float32)
S2_GOALS  = np.array([[-0.54,  1.44], [-0.04,  1.44], [ 0.46,  1.44], [ 0.96,  1.44]], dtype=np.float32)


def resolve_default_ckpt() -> Path:
    pre = REPO_ROOT / "pretrained" / "los_dgppo_n4_s0"
    if pre.is_dir():
        return pre
    return REPO_ROOT / "runs" / "RandomClutter" / "los_dgppo_n4_s0"


def load_policy(run_dir: Path):
    cfg_data = yaml.safe_load((run_dir / "config.yaml").read_text())
    env_kw = dict(cfg_data["env_cfg"])
    env_kw.update(scenario="RandomClutter", num_agents=4, area_size=2.0, max_steps=300, n_rays=32)
    sc_name = env_kw.pop("scenario")
    n_ag = env_kw.pop("num_agents")
    env = make_env(sc_name, num_agents=n_ag, **env_kw)
    algo = LosDgppoAlgo(env, AlgoConfig(**cfg_data["algo_cfg"]))
    algo.load(run_dir / "checkpoints" / "best")
    return env, algo, algo.actor_state.params


def make_arena_scene_sim(scale_s: float, arena_w: float, arena_h: float,
                         circles_xy: np.ndarray, circle_r: float,
                         rects_xy: np.ndarray, rects_wh: np.ndarray) -> ObstacleScene:
    wt = 1.0
    hx, hy = arena_w / 2.0, arena_h / 2.0
    outer_c = np.array([[-hx - wt / 2, 0.0], [hx + wt / 2, 0.0], [0.0, -hy - wt / 2], [0.0, hy + wt / 2]], dtype=np.float32)
    outer_wh = np.array([[wt, arena_h + 2 * wt], [wt, arena_h + 2 * wt], [arena_w + 2 * wt, wt], [arena_w + 2 * wt, wt]], dtype=np.float32)
    rc = np.concatenate([outer_c, rects_xy], axis=0) if len(rects_xy) else outer_c
    rw = np.concatenate([outer_wh, rects_wh], axis=0) if len(rects_wh) else outer_wh

    if len(circles_xy):
        cc = (circles_xy + scale_s) / scale_s
        cr = np.full((len(circles_xy),), circle_r / scale_s, dtype=np.float32)
        cv = np.ones((len(circles_xy),), dtype=bool)
    else:
        cc = np.full((1, 2), -100.0, dtype=np.float32)
        cr = np.zeros((1,), dtype=np.float32)
        cv = np.zeros((1,), dtype=bool)

    return ObstacleScene(
        circle_centers=jnp.asarray(cc, jnp.float32),
        circle_radii=jnp.asarray(cr, jnp.float32),
        circle_valid=jnp.asarray(cv, bool),
        rect_centers=jnp.asarray((rc + scale_s) / scale_s, jnp.float32),
        rect_wh=jnp.asarray(rw / scale_s, jnp.float32),
        rect_theta=jnp.zeros((len(rc),), jnp.float32),
        rect_valid=jnp.ones((len(rc),), bool),
        area_size=jnp.asarray(2.0, jnp.float32),
        include_boundary_walls=True,
    )


def run_rollout(env, algo, params, scene: ObstacleScene, starts: np.ndarray, goals: np.ndarray,
                tree_adj: np.ndarray, r_robot: float, v_max_xy: float, v_cap: float,
                omega_cap: float, lookahead_l: float, total_time_s: float, diffdrive: bool, psi0: float):
    scale_s = r_robot / env.cfg.car_radius
    k_v = v_max_xy / env.cfg.v_max
    a_max_real = env.cfg.a_max * (k_v ** 2) / scale_s
    rc_lim = env.cfg.r_los_max * scale_s
    rlos0_lim = env.cfg.r_los_0 * scale_s
    goal_tol = env.cfg.goal_radius * scale_s
    dt_ctrl = 0.10
    n_sub = 5
    dt_sub = dt_ctrl / n_sub

    def r2s(p):
        return (np.asarray(p, dtype=np.float32) + scale_s) / scale_s

    @jax.jit
    def query(p_sim, v_sim, g_sim):
        st = EnvState(p_sim, v_sim, g_sim, jnp.asarray(tree_adj, bool), scene, jnp.int32(0), jnp.zeros((4,), bool))
        sq = env._sensor_quantities(st)
        g = env.build_obs_graph(st, sq)
        return algo.act_deterministic(params, g)

    jit_pt = jax.jit(lambda pts: jax.vmap(lambda pt: point_to_obstacles_dist(pt, scene))(pts))
    jit_seg = jax.jit(lambda pts: pairwise_segment_clearance(pts, scene))

    n_steps = int(round(total_time_s / dt_ctrl))
    pos = starts.astype(np.float64).copy()
    vel_des = np.zeros((4, 2), dtype=np.float64)
    vel_act = np.zeros((4, 2), dtype=np.float64)
    psi = np.full((4,), psi0, dtype=np.float64)
    g_sim = jnp.asarray(r2s(goals))
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4) if tree_adj[i, j]]

    time_s = np.round(np.arange(n_steps + 1, dtype=np.float32) * dt_ctrl, 2)
    pos_all = np.zeros((n_steps + 1, 4, 2), dtype=np.float32)
    vel_all = np.zeros((n_steps + 1, 4, 2), dtype=np.float32)
    psi_all = np.zeros((n_steps + 1, 4), dtype=np.float32)
    vcmd_all = np.zeros((n_steps + 1, 4), dtype=np.float32)
    wcmd_all = np.zeros((n_steps + 1, 4), dtype=np.float32)
    tree_lens = np.zeros((n_steps + 1, 3), dtype=np.float32)
    tree_clrs = np.zeros((n_steps + 1, 3), dtype=np.float32)
    min_rr_surf = np.zeros((n_steps + 1,), dtype=np.float32)
    min_obs_surf = np.zeros((n_steps + 1,), dtype=np.float32)
    any_col = np.zeros((n_steps + 1,), dtype=bool)
    los_ok = np.ones((n_steps + 1,), dtype=bool)

    for k in range(n_steps + 1):
        ps = jnp.asarray(r2s(pos))
        v_fb = vel_act if diffdrive else vel_des
        vs = jnp.asarray(np.clip(v_fb / k_v, -env.cfg.v_max, env.cfg.v_max).astype(np.float32))
        act = np.clip(np.asarray(jax.device_get(query(ps, vs, g_sim)), dtype=np.float64), -1.0, 1.0)

        dm = np.linalg.norm(pos[:, None, :] - pos[None, :], axis=-1)
        np.fill_diagonal(dm, np.inf)
        rr_s = float(dm.min() - 2.0 * r_robot)
        od = np.asarray(jax.device_get(jit_pt(ps)), dtype=np.float64) * scale_s - r_robot
        cm = np.asarray(jax.device_get(jit_seg(ps)), dtype=np.float64) * scale_s
        for idx, (i, j) in enumerate(edges):
            tree_lens[k, idx] = float(np.linalg.norm(pos[i] - pos[j]))
            tree_clrs[k, idx] = float(cm[i, j])

        vel_des = np.clip(vel_des + dt_ctrl * a_max_real * act, -v_max_xy, v_max_xy)
        spd = np.linalg.norm(vel_des, axis=-1, keepdims=True)
        vel_des = np.where(spd > v_cap, vel_des * (v_cap / np.maximum(spd, 1e-8)), vel_des)

        vx, vy = vel_des[:, 0], vel_des[:, 1]
        vc = np.clip(vx * np.cos(psi) + vy * np.sin(psi), -v_cap, v_cap)
        wc = np.clip((-vx * np.sin(psi) + vy * np.cos(psi)) / lookahead_l, -omega_cap, omega_cap)

        pos_all[k] = pos.astype(np.float32)
        vel_all[k] = (vel_act if diffdrive else vel_des).astype(np.float32)
        psi_all[k] = psi.astype(np.float32)
        vcmd_all[k] = vc.astype(np.float32)
        wcmd_all[k] = wc.astype(np.float32)
        min_rr_surf[k] = rr_s
        min_obs_surf[k] = float(od.min())

        sub_col = (rr_s < 0.0) or (float(od.min()) < 0.0)
        sub_los = (float(tree_lens[k].max()) <= rc_lim) and (float(tree_clrs[k].min()) >= rlos0_lim)

        if k < n_steps:
            if diffdrive:
                for _ in range(n_sub):
                    vc_s = np.clip(vx * np.cos(psi) + vy * np.sin(psi), -v_cap, v_cap)
                    wc_s = np.clip((-vx * np.sin(psi) + vy * np.cos(psi)) / lookahead_l, -omega_cap, omega_cap)
                    pm = psi + 0.5 * wc_s * dt_sub
                    pos[:, 0] += vc_s * np.cos(pm) * dt_sub
                    pos[:, 1] += vc_s * np.sin(pm) * dt_sub
                    psi = np.arctan2(np.sin(psi + wc_s * dt_sub), np.cos(psi + wc_s * dt_sub))
                    vel_act[:, 0] = vc_s * np.cos(psi)
                    vel_act[:, 1] = vc_s * np.sin(psi)
                    ps_s = jnp.asarray(r2s(pos))
                    dm_s = np.linalg.norm(pos[:, None, :] - pos[None, :], axis=-1)
                    np.fill_diagonal(dm_s, np.inf)
                    od_s = np.asarray(jax.device_get(jit_pt(ps_s)), dtype=np.float64) * scale_s - r_robot
                    cm_s = np.asarray(jax.device_get(jit_seg(ps_s)), dtype=np.float64) * scale_s
                    if float(dm_s.min()) < 2.0 * r_robot or float(od_s.min()) < 0.0:
                        sub_col = True
                    for (i, j) in edges:
                        if float(np.linalg.norm(pos[i] - pos[j])) > rc_lim or float(cm_s[i, j]) < rlos0_lim:
                            sub_los = False
            else:
                pos += vel_des * dt_ctrl
                for _ in range(n_sub):
                    wc_s = np.clip((-vx * np.sin(psi) + vy * np.cos(psi)) / lookahead_l, -omega_cap, omega_cap)
                    psi = np.arctan2(np.sin(psi + wc_s * dt_sub), np.cos(psi + wc_s * dt_sub))

        any_col[k] = sub_col
        los_ok[k] = sub_los

    goal_errs = np.linalg.norm(pos_all - goals[None], axis=-1)
    r_idx = np.where(np.all(goal_errs <= goal_tol, axis=-1))[0]
    return dict(
        time_s=time_s, pos_m=pos_all, vel_mps=vel_all, psi_rad=psi_all,
        v_cmd_mps=vcmd_all, omega_cmd_radps=wcmd_all,
        tree_edges=edges, tree_link_lens_m=tree_lens, tree_los_clrs_m=tree_clrs,
        min_rr_surf_m=min_rr_surf, min_obs_surf_m=min_obs_surf,
        any_col=any_col, los_conn=los_ok, goal_errs_m=goal_errs,
        first_reach_s=round(float(r_idx[0] * dt_ctrl), 2) if len(r_idx) else None,
        rc_lim_m=rc_lim, goal_tol_m=goal_tol,
    )


def save_csv(path: Path, tel: dict, r_robot: float):
    hdr = [
        "step", "time_s",
        "r1_x_m", "r1_y_m", "r1_psi_rad", "r1_v_cmd_mps", "r1_omega_cmd_radps",
        "r2_x_m", "r2_y_m", "r2_psi_rad", "r2_v_cmd_mps", "r2_omega_cmd_radps",
        "r3_x_m", "r3_y_m", "r3_psi_rad", "r3_v_cmd_mps", "r3_omega_cmd_radps",
        "r4_x_m", "r4_y_m", "r4_psi_rad", "r4_v_cmd_mps", "r4_omega_cmd_radps",
        "min_inter_robot_surf_clr_m", "min_obstacle_surface_clr_m",
        "max_tree_link_len_m", "min_tree_los_clr_m", "any_collision", "los_connected",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for k in range(len(tel["time_s"])):
            row = [k, round(float(tel["time_s"][k]), 2)]
            for i in range(4):
                row.extend([
                    round(float(tel["pos_m"][k, i, 0]), 4),
                    round(float(tel["pos_m"][k, i, 1]), 4),
                    round(float(tel["psi_rad"][k, i]), 4),
                    round(float(tel["v_cmd_mps"][k, i]), 4),
                    round(float(tel["omega_cmd_radps"][k, i]), 4),
                ])
            row.extend([
                round(float(tel["min_rr_surf_m"][k]), 4),
                round(float(tel["min_obs_surf_m"][k]), 4),
                round(float(tel["tree_link_lens_m"][k].max()), 4),
                round(float(tel["tree_los_clrs_m"][k].min()), 4),
                int(bool(tel["any_col"][k])),
                int(bool(tel["los_conn"][k])),
            ])
            w.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=resolve_default_ckpt())
    p.add_argument("--robot-radius", type=float, default=0.15, help="physical robot collision radius in meters (default: 0.15)")
    p.add_argument("--max-axis-speed", type=float, default=0.15, help="nominal per-axis speed limit in m/s (default: 0.15)")
    p.add_argument("--max-wheel-speed", type=float, default=0.20, help="wheel linear speed cap in m/s (default: 0.20)")
    p.add_argument("--max-omega", type=float, default=1.80, help="wheel angular rate cap in rad/s (default: 1.80)")
    p.add_argument("--lookahead", type=float, default=0.10, help="look-ahead distance l in meters (default: 0.10)")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "hardware_r015m_slow")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env, algo, params = load_policy(args.run)
    scale_s = args.robot_radius / env.cfg.car_radius

    tree = np.zeros((4, 4), dtype=bool)
    for i in range(3):
        tree[i, i + 1] = tree[i + 1, i] = True

    sc1 = make_arena_scene_sim(scale_s, S1_ARENA[0], S1_ARENA[1], S1_BARRELS, 0.15, np.zeros((0, 2)), np.zeros((0, 2)))
    bh, x1, x2, y1, y2, xw = S2_CFG
    rc2 = np.array([[(-xw + x1) / 2, y1], [(x2 + xw) / 2, y2]], dtype=np.float32)
    rw2 = np.array([[x1 + xw, bh], [xw - x2, bh]], dtype=np.float32)
    sc2 = make_arena_scene_sim(scale_s, S2_ARENA[0], S2_ARENA[1], np.zeros((0, 2)), 0.15, rc2, rw2)

    t1 = run_rollout(env, algo, params, sc1, S1_STARTS, S1_GOALS, tree,
                     args.robot_radius, args.max_axis_speed, args.max_wheel_speed,
                     args.max_omega, args.lookahead, 32.0, diffdrive=True, psi0=0.0)
    t2 = run_rollout(env, algo, params, sc2, S2_STARTS, S2_GOALS, tree,
                     args.robot_radius, args.max_axis_speed, args.max_wheel_speed,
                     args.max_omega, args.lookahead, 48.0, diffdrive=True, psi0=float(np.pi / 2))

    save_csv(args.out_dir / "scenario1_diffdrive_trajectory.csv", t1, args.robot_radius)
    save_csv(args.out_dir / "scenario2_diffdrive_trajectory.csv", t2, args.robot_radius)

    summary = {}
    for name, tel in [("Scenario_1_Five_Barrel_Morph", t1), ("Scenario_2_S_Corridor", t2)]:
        col = int(np.sum(tel["any_col"]))
        los = round(100.0 * float(np.mean(tel["los_conn"])), 2)
        rr_s = round(float(tel["min_rr_surf_m"].min()), 4)
        ob_s = round(float(tel["min_obs_surf_m"].min()), 4)
        err = round(float(tel["goal_errs_m"][-1].mean()), 4)
        summary[name] = dict(
            collision_steps=col, designated_los_pct=los,
            min_inter_robot_surf_clr_m=rr_s, min_obstacle_surf_clr_m=ob_s,
            max_tree_link_len_m=round(float(tel["tree_link_lens_m"].max()), 4),
            comm_range_Rc_m=round(float(tel["rc_lim_m"]), 3),
            first_reach_s=tel["first_reach_s"], final_goal_err_mean_m=err,
        )
        print(f"  {name:30s} | col={col} | LoS={los:5.1f}% | rr_surf={rr_s:+.4f}m | obs_surf={ob_s:+.4f}m | reach={tel['first_reach_s']}s | err={err:.4f}m")

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved hardware closed-loop trajectories and summary to {args.out_dir}")


if __name__ == "__main__":
    main()
