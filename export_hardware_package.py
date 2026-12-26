#!/usr/bin/env python3
"""Export hardware experiment CSVs, annotated arena floor plan (场地平面图),
and IEEE paper trajectory vector PDFs for Scenario 1 (0-15 s) and Scenario 2 (0-20 s).
"""

import csv
import os
import shutil
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")

from pathlib import Path
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
import numpy as np
import yaml

from los_dgppo.algo import AlgoConfig, LosDgppoAlgo
from los_dgppo.env import make_env
from los_dgppo.env.geometry import ObstacleScene, pairwise_segment_clearance, point_to_obstacles_dist
from los_dgppo.env.los_lidar_env import EnvState

REPO_ROOT = Path(__file__).resolve().parent
HW_DIR = REPO_ROOT / "results" / "hardware_r010m"
TII_DIR = REPO_ROOT / "results" / "paper_figures"
HW_DIR.mkdir(parents=True, exist_ok=True)
TII_DIR.mkdir(parents=True, exist_ok=True)

S = 2.0            # Ø0.20 m LEAP_ROS robot (r=0.10 m) <-> 0.05 m sim radius
DT_REAL = 0.10     # 10 Hz policy update -> v_max=0.30 m/s, a_max=1.80 m/s^2
AREA_SIM = 2.0     # 4.0 m / 2.0 = 2.0 m
ROBOT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

JIT_SEG_CLR = jax.jit(pairwise_segment_clearance)
JIT_PT_CLR = jax.jit(lambda pts, sc: jax.vmap(lambda pt: point_to_obstacles_dist(pt, sc))(pts))


def r2s(p): return (np.asarray(p, dtype=np.float32) + 2.0) / S
def s2r(p): return np.asarray(p, dtype=np.float32) * S - 2.0


# Exact Scenario 1 parameters (5-barrel narrow-slit morphing)
S1_BARRELS = np.array([
    [-0.88, -0.30],  # P1
    [-0.13, -1.24],  # P2
    [ 0.04,  0.21],  # P3
    [ 0.15,  0.97],  # P4
    [ 0.24, -0.67],  # P5
], dtype=np.float32)
S1_STARTS = np.array([
    [-1.50, -0.75],  # R1
    [-1.50, -0.25],  # R2
    [-1.50,  0.25],  # R3
    [-1.50,  0.75],  # R4
], dtype=np.float32)
S1_GOALS = np.array([
    [ 1.45, -0.75],  # G1
    [ 1.45, -0.25],  # G2
    [ 1.45,  0.25],  # G3
    [ 1.45,  0.75],  # G4
], dtype=np.float32)

# Exact Scenario 2 parameters (S-shaped 2-baffle overlapping corridor, kept to 20.0 s)
# Corridor interior: x in [-1.60, +1.60] (width 3.20 m), y in [-1.97, +1.97] (length 3.94 m, matching figure6.pdf 3.94m x 3.26m!)
S2_CFG = (0.25, 0.15, -0.15, -0.60, 0.60, 1.60)  # (bh, x1, x2, y1, y2, xw)
S2_STARTS = np.array([
    [-0.90, -1.42],  # R1
    [-0.55, -1.42],  # R2
    [-0.20, -1.42],  # R3
    [ 0.15, -1.42],  # R4
], dtype=np.float32)
S2_GOALS = np.array([
    [-0.15,  1.42],  # G1
    [ 0.20,  1.42],  # G2
    [ 0.55,  1.42],  # G3
    [ 0.90,  1.42],  # G4
], dtype=np.float32)


def load_policy(run_dir: Path, max_steps: int = 260):
    cfg_data = yaml.safe_load((run_dir / "config.yaml").read_text())
    env_kw = dict(cfg_data["env_cfg"])
    env_kw.update(scenario="RandomClutter", num_agents=4, area_size=AREA_SIM, max_steps=max_steps, n_rays=32)
    sc_name = env_kw.pop("scenario")
    n_ag = env_kw.pop("num_agents")
    env = make_env(sc_name, num_agents=n_ag, **env_kw)
    algo = LosDgppoAlgo(env, AlgoConfig(**cfg_data["algo_cfg"]))
    algo.load(run_dir / "checkpoints" / "best")
    return env, algo, algo.actor_state.params


def simulate_scenario(env, algo, params, st0: EnvState, max_keep_steps: int):
    @jax.jit
    def _roll(init_state: EnvState):
        init_g = env.build_obs_graph(init_state)
        def body(g, _):
            a = algo.act_deterministic(params, g)
            ng, _, _, _, inf = env.step(g, a)
            return ng, (ng.env_state, inf)
        _, (ns, infos) = jax.lax.scan(body, init_g, None, length=env.max_episode_steps)
        return ns, infos

    s_seq, inf_seq = jax.device_get(_roll(st0))
    st0_h = jax.device_get(st0)

    pos_sim = np.concatenate([st0_h.pos[None], np.asarray(s_seq.pos)], axis=0)[:max_keep_steps + 1]
    # Real velocity = sim_vel * (S / (DT_REAL / 0.03)) = sim_vel * 0.60
    vel_scale = S * (0.03 / DT_REAL)
    vel_sim = np.concatenate([st0_h.vel[None], np.asarray(s_seq.vel)], axis=0)[:max_keep_steps + 1]
    pos_real = s2r(pos_sim)
    vel_real = vel_sim * vel_scale
    goal_real = s2r(st0_h.goal)

    tree = np.asarray(st0_h.tree)
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4) if tree[i, j] > 0.5]
    los_conn = np.concatenate([[True], np.asarray(inf_seq["los_connected"], dtype=bool)])[:max_keep_steps + 1]
    any_col = np.concatenate([[False], np.asarray(inf_seq["any_collision"], dtype=bool)])[:max_keep_steps + 1]

    min_rr, min_obs, max_link, min_clr = [], [], [], []
    for t in range(len(pos_real)):
        p = pos_real[t]
        d = np.linalg.norm(p[:, None] - p[None, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        min_rr.append(float(d.min()))
        # Surface clearance to obstacles (center-to-obstacle minus robot radius 0.10 m)
        pt_clr = np.asarray(JIT_PT_CLR(jnp.asarray(pos_sim[t]), st0_h.scene)) * S - 0.10
        min_obs.append(float(pt_clr.min()))
        max_link.append(max(float(np.linalg.norm(p[i] - p[j])) for i, j in edges))
        clr_mat = np.asarray(JIT_SEG_CLR(jnp.asarray(pos_sim[t]), st0_h.scene)) * S
        min_clr.append(min(float(clr_mat[i, j]) for i, j in edges))

    final_err = np.linalg.norm(pos_real[-1] - goal_real, axis=-1)
    tol = env.cfg.goal_radius * S  # 0.14 m
    all_err = np.linalg.norm(pos_real - goal_real[None], axis=-1)
    rs = np.where(np.all(all_err <= tol, axis=-1))[0]
    first_reach = int(rs[0]) if len(rs) > 0 else -1

    return dict(
        pos_real=pos_real, vel_real=vel_real, goal_real=goal_real, edges=edges,
        los_conn=los_conn, any_col=any_col,
        min_rr=np.array(min_rr), min_obs=np.array(min_obs),
        max_link=np.array(max_link), min_clr=np.array(min_clr),
        final_err=final_err, first_reach=first_reach,
    )


def write_trajectory_csv(out_path: Path, res: dict):
    pos = res["pos_real"]
    vel = res["vel_real"]
    header = [
        "step", "time_s",
        "r1_x_m", "r1_y_m", "r1_vx_mps", "r1_vy_mps",
        "r2_x_m", "r2_y_m", "r2_vx_mps", "r2_vy_mps",
        "r3_x_m", "r3_y_m", "r3_vx_mps", "r3_vy_mps",
        "r4_x_m", "r4_y_m", "r4_vx_mps", "r4_vy_mps",
        "dx_span_m", "dy_span_m",
        "min_inter_robot_center_dist_m", "min_obstacle_surface_clr_m",
        "max_tree_link_len_m", "min_tree_los_clr_m", "los_connected",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for k in range(len(pos)):
            dx = float(pos[k, :, 0].max() - pos[k, :, 0].min())
            dy = float(pos[k, :, 1].max() - pos[k, :, 1].min())
            row = [k, round(k * DT_REAL, 2)]
            for i in range(4):
                row.extend([
                    round(float(pos[k, i, 0]), 4),
                    round(float(pos[k, i, 1]), 4),
                    round(float(vel[k, i, 0]), 4),
                    round(float(vel[k, i, 1]), 4),
                ])
            row.extend([
                round(dx, 4), round(dy, 4),
                round(float(res["min_rr"][k]), 4),
                round(float(res["min_obs"][k]), 4),
                round(float(res["max_link"][k]), 4),
                round(float(res["min_clr"][k]), 4),
                int(bool(res["los_conn"][k])),
            ])
            w.writerow(row)


def write_layout_csv(out_path: Path):
    header = [
        "scenario", "category", "id", "shape",
        "center_x_m", "center_y_m", "size_spec_m",
        "x_range_or_start_m", "y_range_or_goal_m", "notes",
    ]
    rows = []
    # Scenario 1 obstacles
    for idx, (bx, by) in enumerate(S1_BARRELS, 1):
        note = "前置错时导流圆桶" if idx == 1 else ("中央0.57m窄门上柱" if idx == 3 else ("中央0.57m窄门下柱" if idx == 5 else "外侧封边圆桶"))
        rows.append([
            "Scenario_1_Five_Barrel_Morph", "Obstacle", f"P{idx}", "Cylinder",
            f"{bx:+.2f}", f"{by:+.2f}", "diameter=0.30 (r=0.15)",
            f"[{bx-0.15:+.2f}, {bx+0.15:+.2f}]", f"[{by-0.15:+.2f}, {by+0.15:+.2f}]", note,
        ])
    for i in range(4):
        sx, sy = S1_STARTS[i]
        gx, gy = S1_GOALS[i]
        rows.append([
            "Scenario_1_Five_Barrel_Morph", "Robot", f"R{i+1}", "LEAP_ROS_Disk",
            f"{sx:+.2f}", f"{sy:+.2f}", "diameter=0.20 (r=0.10), goal_tol=0.14",
            f"start=({sx:+.2f}, {sy:+.2f})", f"goal=({gx:+.2f}, {gy:+.2f})",
            "Tree chain: R1-R2-R3-R4; Rc=0.88m, Rs=1.00m",
        ])

    # Scenario 2 obstacles
    bh, x1, x2, y1, y2, xw = S2_CFG
    rows.append([
        "Scenario_2_S_Corridor_20s", "Boundary", "Outer_Frame", "Rectangle_Frame",
        "+0.00", "+0.00", "3.20 x 3.94 (inner free frame)",
        "[-1.60, +1.60]", "[-1.97, +1.97]", "匹配3.94m x 3.26m动捕场地外围挡板",
    ])
    rows.append([
        "Scenario_2_S_Corridor_20s", "Obstacle", "Baffle_1", "Rectangle_Wall",
        f"{(-xw+x1)/2:+.3f}", f"{y1:+.2f}", f"length=1.75 x thickness={bh:.2f}",
        f"[-1.60, {x1:+.2f}]", f"[{y1-bh/2:+.3f}, {y1+bh/2:+.3f}]", "贴左外墙，右侧留1.45m过弯口",
    ])
    rows.append([
        "Scenario_2_S_Corridor_20s", "Obstacle", "Baffle_2", "Rectangle_Wall",
        f"{(x2+xw)/2:+.3f}", f"{y2:+.2f}", f"length=1.75 x thickness={bh:.2f}",
        f"[{x2:+.2f}, +1.60]", f"[{y2-bh/2:+.3f}, {y2+bh/2:+.3f}]", "贴右外墙，左侧留1.45m过弯口（与隔墙1水平重叠0.30m）",
    ])
    for i in range(4):
        sx, sy = S2_STARTS[i]
        gx, gy = S2_GOALS[i]
        rows.append([
            "Scenario_2_S_Corridor_20s", "Robot", f"R{i+1}", "LEAP_ROS_Disk",
            f"{sx:+.2f}", f"{sy:+.2f}", "diameter=0.20 (r=0.10), goal_tol=0.14",
            f"start=({sx:+.2f}, {sy:+.2f})", f"goal=({gx:+.2f}, {gy:+.2f})",
            "Tree chain: R1-R2-R3-R4; Rc=0.88m, Rs=1.00m; keep 0-20s",
        ])

    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def draw_dim_arrow(ax, p1, p2, text, offset=(0.0, 0.0), color="#222222", fs=7.8):
    arr = FancyArrowPatch(p1, p2, arrowstyle="<->", mutation_scale=9, color=color, lw=1.0, zorder=8)
    ax.add_patch(arr)
    mx, my = (p1[0] + p2[0]) / 2 + offset[0], (p1[1] + p2[1]) / 2 + offset[1]
    ax.text(mx, my, text, color=color, fontsize=fs, ha="center", va="center", zorder=9,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#cccccc", lw=0.5, alpha=0.92))


def plot_annotated_floorplan(res1: dict, res2: dict):
    """Detailed annotated blueprint (场地平面图) with all obstacle sizes/coords & robot start/goal coords."""
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 7.6), dpi=220)
    fig.patch.set_facecolor("white")

    # ================= Panel (a): Scenario 1 Blueprint =================
    ax1.set_title(
        "(a) 场景一场地平面图：五桶窄缝变阵穿行（3.94 m × 3.26 m 动捕区）\n"
        "小车 Ø0.20 m | 圆桶 5 个 × Ø0.30 m | 中央窄门净缝 0.57 m | 终点容差 r=0.14 m",
        fontsize=11, fontweight="bold", pad=10,
    )
    # 3.94 x 3.26 mocap arena box (x in [-1.97, 1.97], y in [-1.63, 1.63])
    ax1.add_patch(Rectangle((-1.97, -1.63), 3.94, 3.26, facecolor="#fafafa", edgecolor="#1e293b", lw=2.2, zorder=1))
    ax1.text(0.0, 1.54, "动捕有效边界 3.94 m × 3.26 m  (x ∈ [-1.97, +1.97], y ∈ [-1.63, +1.63])",
             fontsize=7.8, ha="center", va="center", color="#334155",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#f1f5f9", edgecolor="#94a3b8", lw=0.6))

    # Faint trajectories for reference
    for i in range(4):
        ax1.plot(res1["pos_real"][:, i, 0], res1["pos_real"][:, i, 1],
                 color=ROBOT_COLORS[i], lw=1.3, ls="--", alpha=0.45, zorder=2)

    # Barrels + exact coordinate tags
    b_offsets = [
        ( 0.00, -0.30),  # P1(-0.88, -0.30)
        ( 0.36, -0.05),  # P2(-0.13, -1.24)
        ( 0.36,  0.14),  # P3(+0.04, +0.21)
        ( 0.36,  0.12),  # P4(+0.15, +0.97)
        ( 0.38, -0.10),  # P5(+0.24, -0.67)
    ]
    for idx, ((bx, by), (ox, oy)) in enumerate(zip(S1_BARRELS, b_offsets), 1):
        ax1.add_patch(Circle((bx, by), 0.15, facecolor="#475569", edgecolor="#0f172a", lw=1.5, zorder=5))
        ax1.text(bx, by, f"P{idx}", color="white", fontsize=8, fontweight="bold", ha="center", va="center", zorder=6)
        ax1.text(bx + ox, by + oy, f"P{idx} Ø0.30m\n({bx:+.2f}, {by:+.2f})",
                 fontsize=7.3, ha="center", va="center", color="#0f172a", zorder=8,
                 bbox=dict(boxstyle="round,pad=0.16", facecolor="#fffbeb", edgecolor="#f59e0b", lw=0.7, alpha=0.94))

    # Narrow slit dimension arrow between P3(+0.04, +0.21) and P5(+0.24, -0.67)
    v35 = S1_BARRELS[4] - S1_BARRELS[2]
    u35 = v35 / np.linalg.norm(v35)
    p3_surf = S1_BARRELS[2] + 0.15 * u35
    p5_surf = S1_BARRELS[4] - 0.15 * u35
    draw_dim_arrow(ax1, p3_surf, p5_surf, "窄门净缝 0.57 m", offset=(-0.42, 0.02), color="#b91c1c", fs=7.8)

    # Robot starts & goals + coordinate labels
    for i in range(3):
        ax1.plot([S1_STARTS[i, 0], S1_STARTS[i+1, 0]], [S1_STARTS[i, 1], S1_STARTS[i+1, 1]],
                 color="#0d9488", lw=2.2, zorder=4)
    for i in range(4):
        sx, sy = S1_STARTS[i]
        gx, gy = S1_GOALS[i]
        ax1.add_patch(Circle((sx, sy), 0.10, facecolor=ROBOT_COLORS[i], edgecolor="black", lw=1.3, zorder=6))
        ax1.text(sx, sy, f"R{i+1}", color="white", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=7)
        ax1.text(sx - 0.13, sy, f"S{i+1}\n({sx:+.2f},{sy:+.2f})", fontsize=6.9, color=ROBOT_COLORS[i],
                 fontweight="bold", ha="right", va="center", zorder=8,
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

        ax1.add_patch(Circle((gx, gy), 0.14, facecolor=ROBOT_COLORS[i], edgecolor=ROBOT_COLORS[i], lw=1.0, alpha=0.12, zorder=3))
        ax1.add_patch(Circle((gx, gy), 0.14, facecolor="none", edgecolor=ROBOT_COLORS[i], lw=1.2, ls="--", zorder=4))
        ax1.plot(gx, gy, marker="*", markersize=8.5, color=ROBOT_COLORS[i], markeredgecolor="black", markeredgewidth=0.4, zorder=6)
        ax1.text(gx + 0.02, gy + 0.18, f"G{i+1}({gx:+.2f}, {gy:+.2f})", fontsize=7.1, color=ROBOT_COLORS[i],
                 fontweight="bold", ha="center", va="bottom", zorder=8)

    ax1.set_xlim(-2.12, 2.12); ax1.set_ylim(-1.80, 1.80); ax1.set_aspect("equal")
    ax1.set_xlabel("x (m)", fontsize=9.5); ax1.set_ylabel("y (m)", fontsize=9.5)
    ax1.grid(True, ls=":", alpha=0.45)

    # ================= Panel (b): Scenario 2 Blueprint (0-20 s) =================
    bh, x1, x2, y1, y2, xw = S2_CFG
    ax2.set_title(
        "(b) 场景二场地平面图：S 型双隔板连续过弯（外框 3.20 m × 3.94 m，保留 0–20 s）\n"
        "小车 Ø0.20 m | 隔墙 2 道 × (1.75 m × 0.25 m) | 水平重叠 0.30 m | 弯口净宽 1.45 m",
        fontsize=11, fontweight="bold", pad=10,
    )
    # Outer 3.26 x 3.94 mocap reference (rotated to match corridor vertical orientation)
    ax2.add_patch(Rectangle((-1.63, -1.97), 3.26, 3.94, facecolor="#f1f5f9", edgecolor="#94a3b8", lw=1.1, ls="--", zorder=0))
    # Corridor inner wall boundary: x in [-1.60, +1.60] (3.20 m), y in [-1.97, +1.97] (3.94 m)
    ax2.add_patch(Rectangle((-xw, -1.97), 2 * xw, 3.94, facecolor="#fafafa", edgecolor="#0f172a", lw=2.4, zorder=1))

    # Faint trajectories (0-20 s)
    for i in range(4):
        ax2.plot(res2["pos_real"][:, i, 0], res2["pos_real"][:, i, 1],
                 color=ROBOT_COLORS[i], lw=1.3, ls="--", alpha=0.45, zorder=2)

    # Two baffles
    ax2.add_patch(Rectangle((-xw, y1 - bh / 2), x1 + xw, bh, facecolor="#475569", edgecolor="#0f172a", lw=1.5, zorder=5))
    ax2.add_patch(Rectangle((x2,  y2 - bh / 2), xw - x2, bh, facecolor="#475569", edgecolor="#0f172a", lw=1.5, zorder=5))
    ax2.text((-xw + x1) / 2, y1,
             f"隔墙1: 1.75×0.25 m | 中心(-0.725, -0.60)\nx∈[-1.60, +0.15], y∈[-0.725, -0.475]",
             color="white", fontsize=6.9, fontweight="bold", ha="center", va="center", zorder=6)
    ax2.text((x2 + xw) / 2, y2,
             f"隔墙2: 1.75×0.25 m | 中心(+0.725, +0.60)\nx∈[-0.15, +1.60], y∈[+0.475, +0.725]",
             color="white", fontsize=6.9, fontweight="bold", ha="center", va="center", zorder=6)

    # Overlap & width dimension arrows
    ax2.add_patch(Rectangle((x2, y1 + bh / 2), x1 - x2, (y2 - bh / 2) - (y1 + bh / 2),
                            facecolor="#f59e0b", edgecolor="none", alpha=0.11, zorder=1))
    draw_dim_arrow(ax2, (x2, 0.0), (x1, 0.0), "重叠 0.30 m", offset=(0.0, -0.18), color="#b45309", fs=7.5)
    draw_dim_arrow(ax2, (x1, y1), (xw, y1), "右弯口 1.45 m", offset=(0.0, -0.21), color="#1e293b", fs=7.4)
    draw_dim_arrow(ax2, (-xw, y2), (x2, y2), "左弯口 1.45 m", offset=(0.0, 0.21), color="#1e293b", fs=7.4)
    draw_dim_arrow(ax2, (1.42, -1.97), (1.42, y1 - bh / 2), "底层宽 1.245 m", offset=(-0.36, 0.0), color="#334155", fs=7.2)
    draw_dim_arrow(ax2, (-1.42, y1 + bh / 2), (-1.42, y2 - bh / 2), "中层宽 0.95 m", offset=(0.36, 0.0), color="#334155", fs=7.2)
    draw_dim_arrow(ax2, (-1.42, y2 + bh / 2), (-1.42, 1.97), "顶层宽 1.245 m", offset=(0.38, 0.0), color="#334155", fs=7.2)

    # Starts & Goals + exact coordinates
    for i in range(3):
        ax2.plot([S2_STARTS[i, 0], S2_STARTS[i+1, 0]], [S2_STARTS[i, 1], S2_STARTS[i+1, 1]],
                 color="#0d9488", lw=2.2, zorder=4)
    for i in range(4):
        sx, sy = S2_STARTS[i]
        gx, gy = S2_GOALS[i]
        y_st_txt = -1.66 if i % 2 == 0 else -1.84
        y_gl_txt =  1.66 if i % 2 == 0 else  1.84
        ax2.add_patch(Circle((sx, sy), 0.10, facecolor=ROBOT_COLORS[i], edgecolor="black", lw=1.3, zorder=6))
        ax2.text(sx, sy, f"R{i+1}", color="white", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=7)
        ax2.text(sx, y_st_txt, f"S{i+1}({sx:+.2f},{sy:+.2f})", fontsize=6.9, color=ROBOT_COLORS[i],
                 fontweight="bold", ha="center", va="center", zorder=8)

        ax2.add_patch(Circle((gx, gy), 0.14, facecolor=ROBOT_COLORS[i], edgecolor=ROBOT_COLORS[i], lw=1.0, alpha=0.12, zorder=3))
        ax2.add_patch(Circle((gx, gy), 0.14, facecolor="none", edgecolor=ROBOT_COLORS[i], lw=1.2, ls="--", zorder=4))
        ax2.plot(gx, gy, marker="*", markersize=8.5, color=ROBOT_COLORS[i], markeredgecolor="black", markeredgewidth=0.4, zorder=6)
        ax2.text(gx, y_gl_txt, f"G{i+1}({gx:+.2f},{gy:+.2f})", fontsize=6.9, color=ROBOT_COLORS[i],
                 fontweight="bold", ha="center", va="center", zorder=8)

    ax2.set_xlim(-1.90, 1.90); ax2.set_ylim(-2.12, 2.12); ax2.set_aspect("equal")
    ax2.set_xlabel("x (m)", fontsize=9.5); ax2.set_ylabel("y (m)", fontsize=9.5)
    ax2.grid(True, ls=":", alpha=0.45)

    plt.tight_layout()
    fp_png = HW_DIR / "hardware_arena_floorplan.png"
    fp_pdf = HW_DIR / "hardware_arena_floorplan.pdf"
    fig.savefig(fp_png, dpi=220)
    fig.savefig(fp_pdf, dpi=300)
    plt.close(fig)
    print("Saved floorplan:", fp_png, fp_pdf)


def plot_paper_hw_trajs(res1: dict, res2: dict):
    """Generate IEEE two-column matching companion subfigure tii/fig_hw_trajs.pdf
    (width=4.62 in, height=1.86 in) to sit beside tii/fig_hw_platform.pdf (width=2.38 in, height=1.86 in).
    Uses DejaVu Sans (Type 42) so both pdflatex and xelatex/xdvipdfmx render identically!
    """
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(4.02, 2.15), dpi=300,
        gridspec_kw={"width_ratios": [4.04 / 3.36, 3.40 / 4.04]},
    )
    fig.patch.set_facecolor("white")

    # ---- Panel (b): Scenario 1 (0-15 s, snapshot at k=66 / t=6.6 s) ----
    ax1.set_facecolor("#fafafa")
    ax1.add_patch(Rectangle((-1.97, -1.63), 3.94, 3.26, facecolor="#fafafa", edgecolor="#333333", lw=0.8, zorder=1))
    for idx, (bx, by) in enumerate(S1_BARRELS, 1):
        ax1.add_patch(Circle((bx, by), 0.15, facecolor="#4d4d4d", edgecolor="#1a1a1a", lw=0.6, zorder=4))
    p1 = res1["pos_real"]
    k1 = 66  # t = 6.6 s front-to-back morphing snapshot
    for i in range(4):
        ax1.plot(p1[:, i, 0], p1[:, i, 1], color=ROBOT_COLORS[i], lw=1.05, alpha=0.85, zorder=3)
        ax1.add_patch(Circle(p1[0, i], 0.10, facecolor=ROBOT_COLORS[i], edgecolor="black", lw=0.4, alpha=0.30, zorder=4))
        ax1.add_patch(Circle(p1[k1, i], 0.10, facecolor=ROBOT_COLORS[i], edgecolor="black", lw=0.6, zorder=6))
        gx, gy = S1_GOALS[i]
        ax1.add_patch(Circle((gx, gy), 0.14, facecolor="none", edgecolor=ROBOT_COLORS[i], lw=0.6, ls="--", zorder=3))
        ax1.plot(gx, gy, marker="*", markersize=4.5, color=ROBOT_COLORS[i], markeredgecolor="black", markeredgewidth=0.25, zorder=5)
    for (i, j) in res1["edges"]:
        ax1.plot([p1[k1, i, 0], p1[k1, j, 0]], [p1[k1, i, 1], p1[k1, j, 1]], color="#0d9488", lw=1.2, zorder=5)
    ax1.set_xlim(-2.02, 2.02); ax1.set_ylim(-1.68, 1.68); ax1.set_aspect("equal")
    ax1.set_xticks([-1.5, 0.0, 1.5]); ax1.set_yticks([-1.5, 0.0, 1.5])
    ax1.tick_params(labelsize=6.6, pad=1.5, length=2.0, width=0.6)
    ax1.grid(True, ls=":", lw=0.35, alpha=0.45)
    ax1.set_title("(b) Narrow-slit passage", fontsize=7.4, fontweight="bold", pad=3.0)
    ax1.set_xlabel("$x$ (m)", fontsize=7.0, labelpad=1.2)
    ax1.set_ylabel("$y$ (m)", fontsize=7.0, labelpad=1.2)

    # ---- Panel (c): Scenario 2 (0-20 s, snapshot at k=85 / t=8.5 s) ----
    bh, x1, x2, y1, y2, xw = S2_CFG
    ax2.set_facecolor("#fafafa")
    ax2.add_patch(Rectangle((-xw, -1.97), 2 * xw, 3.94, facecolor="#fafafa", edgecolor="#222222", lw=0.9, zorder=1))
    ax2.add_patch(Rectangle((-xw, y1 - bh / 2), x1 + xw, bh, facecolor="#4d4d4d", edgecolor="#1a1a1a", lw=0.6, zorder=4))
    ax2.add_patch(Rectangle((x2,  y2 - bh / 2), xw - x2, bh, facecolor="#4d4d4d", edgecolor="#1a1a1a", lw=0.6, zorder=4))
    p2 = res2["pos_real"]  # already 0..20.0 s (201 steps)
    k2 = 95  # t = 9.5 s dual-bend mid-crossing snapshot
    for i in range(4):
        ax2.plot(p2[:, i, 0], p2[:, i, 1], color=ROBOT_COLORS[i], lw=1.05, alpha=0.85, zorder=3)
        ax2.add_patch(Circle(p2[0, i], 0.10, facecolor=ROBOT_COLORS[i], edgecolor="black", lw=0.4, alpha=0.30, zorder=4))
        ax2.add_patch(Circle(p2[k2, i], 0.10, facecolor=ROBOT_COLORS[i], edgecolor="black", lw=0.6, zorder=6))
        gx, gy = S2_GOALS[i]
        ax2.add_patch(Circle((gx, gy), 0.14, facecolor="none", edgecolor=ROBOT_COLORS[i], lw=0.6, ls="--", zorder=3))
        ax2.plot(gx, gy, marker="*", markersize=4.5, color=ROBOT_COLORS[i], markeredgecolor="black", markeredgewidth=0.25, zorder=5)
    for (i, j) in res2["edges"]:
        ax2.plot([p2[k2, i, 0], p2[k2, j, 0]], [p2[k2, i, 1], p2[k2, j, 1]], color="#0d9488", lw=1.2, zorder=5)
    ax2.set_xlim(-1.70, 1.70); ax2.set_ylim(-2.02, 2.02); ax2.set_aspect("equal")
    ax2.set_xticks([-1.5, 0.0, 1.5]); ax2.set_yticks([-1.5, 0.0, 1.5])
    ax2.tick_params(labelsize=6.6, pad=1.5, length=2.0, width=0.6)
    ax2.grid(True, ls=":", lw=0.35, alpha=0.45)
    ax2.set_title("(c) Double-bend corridor", fontsize=7.4, fontweight="bold", pad=3.0)
    ax2.set_xlabel("$x$ (m)", fontsize=7.0, labelpad=1.2)

    for ax in (ax1, ax2):
        for sp in ax.spines.values():
            sp.set_linewidth(0.65)

    def _save_variant(out_path: Path, zh: bool):
        if zh and Path("/usr/share/fonts/truetype/arphic/uming.ttc").is_file():
            from matplotlib.font_manager import FontProperties
            cjk = FontProperties(fname="/usr/share/fonts/truetype/arphic/uming.ttc", size=7.8)
            ax1.set_title("(b) 窄缝变阵穿行", fontproperties=cjk, pad=3.0)
            ax2.set_title("(c) 双隔板连续过弯", fontproperties=cjk, pad=3.0)
        else:
            ax1.set_title("(b) Narrow-slit passage", fontsize=7.5, fontweight="bold", pad=3.0)
            ax2.set_title("(c) Double-bend corridor", fontsize=7.5, fontweight="bold", pad=3.0)
        fig.savefig(out_path, format="pdf", dpi=300)

    plt.subplots_adjust(left=0.105, right=0.975, top=0.885, bottom=0.160, wspace=0.22)
    out_en = TII_DIR / "fig_hw_trajs.pdf"
    out_zh = TII_DIR / "fig_hw_trajs_zh.pdf"
    out_png = HW_DIR / "fig_hw_trajs_preview.png"
    _save_variant(out_en, zh=False)
    fig.savefig(out_png, format="png", dpi=240)
    _save_variant(out_zh, zh=True)
    plt.close(fig)
    print("Saved paper figures:", out_en, out_zh)


def main():
    root = REPO_ROOT
    env, algo, params = load_policy(root / "pretrained/los_dgppo_n4_s0", max_steps=260)

    # Build Scenario 1 state
    sc1 = ObstacleScene(
        circle_centers=jnp.asarray(r2s(S1_BARRELS)),
        circle_radii=jnp.full((5,), 0.15 / S, dtype=jnp.float32),
        circle_valid=jnp.ones((5,), dtype=bool),
        rect_centers=jnp.full((1, 2), -100.0, dtype=jnp.float32),
        rect_wh=jnp.zeros((1, 2), dtype=jnp.float32),
        rect_theta=jnp.zeros((1,), dtype=jnp.float32),
        rect_valid=jnp.zeros((1,), dtype=bool),
        area_size=jnp.asarray(AREA_SIM, dtype=jnp.float32),
        include_boundary_walls=True,
    )
    st1 = env._finalize_initial_state(jnp.asarray(r2s(S1_STARTS)), jnp.asarray(r2s(S1_GOALS)), sc1)

    # Build Scenario 2 state
    bh, x1, x2, y1, y2, xw = S2_CFG
    w_side = 2.0 - xw
    rc2 = np.array([[-2.0 + w_side / 2, 0.0], [2.0 - w_side / 2, 0.0], [(-xw + x1) / 2, y1], [(x2 + xw) / 2, y2]], dtype=np.float32)
    rw2 = np.array([[w_side, 4.0], [w_side, 4.0], [x1 + xw, bh], [xw - x2, bh]], dtype=np.float32)
    sc2 = ObstacleScene(
        circle_centers=jnp.full((1, 2), -100.0, dtype=jnp.float32),
        circle_radii=jnp.zeros((1,), dtype=jnp.float32),
        circle_valid=jnp.zeros((1,), dtype=bool),
        rect_centers=jnp.asarray(r2s(rc2)),
        rect_wh=jnp.asarray(rw2 / S),
        rect_theta=jnp.zeros((4,), dtype=jnp.float32),
        rect_valid=jnp.ones((4,), dtype=bool),
        area_size=jnp.asarray(AREA_SIM, dtype=jnp.float32),
        include_boundary_walls=True,
    )
    st2 = env._finalize_initial_state(jnp.asarray(r2s(S2_STARTS)), jnp.asarray(r2s(S2_GOALS)), sc2)

    # Keep 15.0 s (150 steps) for Scenario 1 and strictly 20.0 s (200 steps) for Scenario 2!
    res1 = simulate_scenario(env, algo, params, st1, max_keep_steps=150)
    res2 = simulate_scenario(env, algo, params, st2, max_keep_steps=200)

    write_layout_csv(HW_DIR / "hardware_layout_coordinates.csv")
    write_trajectory_csv(HW_DIR / "scenario1_five_barrel_morph_trajectory.csv", res1)
    write_trajectory_csv(HW_DIR / "scenario2_s_corridor_20s_trajectory.csv", res2)
    plot_annotated_floorplan(res1, res2)
    plot_paper_hw_trajs(res1, res2)

    for name, r in [("Scenario 1 (0-15s)", res1), ("Scenario 2 (0-20s)", res2)]:
        print(
            f"{name:20s} | col={int(r['any_col'].sum())} | los_all={bool(r['los_conn'].all())} | "
            f"min_rr_center={r['min_rr'].min():.3f}m (surf={r['min_rr'].min()-0.20:.3f}m) | "
            f"min_obs_surf={r['min_obs'].min():.3f}m | max_link={r['max_link'].max():.3f}m | "
            f"min_los_clr={r['min_clr'].min():.3f}m | end_err_mean={r['final_err'].mean():.3f}m max={r['final_err'].max():.3f}m"
        )


if __name__ == "__main__":
    main()
