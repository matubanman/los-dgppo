#!/usr/bin/env python3
"""Render trajectory comparison figures, theoretical invariant curves, and
an animated 3-scene GIF from minimal_sim/outputs/sim_results.pkl.
"""

import os
import pickle
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_comm_free_los as sim  # noqa: F401
from sim_comm_free_los import SysConfig, Scene2D  # noqa: F401

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROBOT_COLORS = ["#D62728", "#1F77B4", "#2CA02C", "#FF7F0E"]  # Leader=Red, F1=Blue, F2=Green, F3=Orange
ROBOT_LABELS = ["Leader 0 (Map+Goal)", "Follower 1 (Anon.)", "Follower 2 (Anon.)", "Follower 3 (Anon.)"]


def draw_scene_geometry(ax, scene: sim.Scene2D):
    xmin, xmax, ymin, ymax = scene.bounds
    ax.set_xlim(xmin - 0.08, xmax + 0.08)
    ax.set_ylim(ymin - 0.08, ymax + 0.08)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                           fill=False, edgecolor="#222222", linewidth=1.8))
    for cx, cy, hx, hy in scene.rects:
        ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy,
                               facecolor="#4A4F55", edgecolor="#1E2226", linewidth=1.1, zorder=3))
    for cx, cy, rad in scene.circles:
        ax.add_patch(Circle((cx, cy), rad,
                            facecolor="#4A4F55", edgecolor="#1E2226", linewidth=1.1, zorder=3))

    if scene.goal_switch is not None:
        g0 = scene.goal
        g1 = scene.goal_switch[1]
        ax.scatter([g0[0]], [g0[1]], marker="x", s=70, color="#888888", linewidths=1.8, zorder=4)
        ax.text(g0[0], g0[1] - 0.23, "Old Goal", fontsize=7.5, color="#666666", ha="center")
        ax.scatter([g1[0]], [g1[1]], marker="*", s=160, color="#D62728", edgecolor="black", linewidth=0.6, zorder=6)
    else:
        g = scene.goal
        ax.scatter([g[0]], [g[1]], marker="*", s=160, color="#D62728", edgecolor="black", linewidth=0.6, zorder=6)


def make_comparison_figure(all_runs: dict, out_dir: str):
    scene_keys = [
        ("DoubleBend_SCorridor", "Scene 1: Double-Bend S-Corridor"),
        ("ThreeTurn_Serpentine", "Scene 2: 3-Turn Serpentine (4 Corridors)"),
        ("BlindTJunction_GoalSwitch", "Scene 3: Blind T-Junction + Goal Switch"),
    ]
    mode_keys = [
        ("naive_follow", "Baseline A: Shortest-Path + Greedy Visual"),
        ("pdf_buggy", "Baseline B: Unfixed PDF RWPC (All-Lock Bug)"),
        ("proposed", "Proposed: Exclusive-RWPC + Shield (0-Comm)"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(13.2, 12.6), dpi=180)
    for r, (sc_name, sc_title) in enumerate(scene_keys):
        for c, (md_name, md_title) in enumerate(mode_keys):
            ax = axes[r, c]
            res = all_runs[(sc_name, md_name)]
            sc = res["scene"]
            h = res["hist"]
            s = res["summary"]
            cfg = res["cfg"]
            draw_scene_geometry(ax, sc)

            pos_hist = h["pos"]  # (T, N, 2)
            T = pos_hist.shape[0]
            mid_k = min(T - 1, int(0.58 * T))

            for i in range(pos_hist.shape[1]):
                lw = 2.1 if i == 0 else 1.45
                alpha = 0.92 if i == 0 else 0.78
                ax.plot(pos_hist[:, i, 0], pos_hist[:, i, 1], color=ROBOT_COLORS[i], lw=lw, alpha=alpha, zorder=4)
                # Start hollow circle
                ax.add_patch(Circle(pos_hist[0, i], cfg.r_robot * 0.75, fill=False,
                                    edgecolor=ROBOT_COLORS[i], linestyle="--", lw=1.0, zorder=5))
                # Mid-snapshot body disc
                ax.add_patch(Circle(pos_hist[mid_k, i], cfg.r_robot,
                                    facecolor=ROBOT_COLORS[i], edgecolor="white", lw=0.8, alpha=0.95, zorder=7))

            # Draw active directed parent tree links at mid_k
            par_mid = h["parent_world"][mid_k]
            adj_mid = h["adj"][mid_k]
            for i in range(1, pos_hist.shape[1]):
                u = int(par_mid[i])
                if 0 <= u < pos_hist.shape[1] and u != i:
                    ok_edge = bool(adj_mid[i, u])
                    col = "#16A34A" if ok_edge else "#DC2626"
                    ls = "-" if ok_edge else ":"
                    arr = FancyArrowPatch(
                        pos_hist[mid_k, i], pos_hist[mid_k, u],
                        arrowstyle="-|>", mutation_scale=10,
                        color=col, linestyle=ls, linewidth=1.6, zorder=8
                    )
                    ax.add_patch(arr)

            if r == 0:
                ax.set_title(md_title, fontsize=10.5, fontweight="bold", pad=8)
            if c == 0:
                ax.set_ylabel(sc_title + "\ny (m)", fontsize=9.5, fontweight="bold")
            if r == 2:
                ax.set_xlabel("x (m)", fontsize=9.5)

            status_txt = "ARRIVED" if s["arrived"] else ("DISCONNECTED" if not s["cont_all_time_root_LoS"] else "STALLED (1-Hop Lock)")
            badge_col = "#DCFCE7" if s["arrived"] else ("#FEE2E2" if not s["cont_all_time_root_LoS"] else "#FEF3C7")
            txt_col = "#166534" if s["arrived"] else ("#991B1B" if not s["cont_all_time_root_LoS"] else "#92400E")
            info = (f"{status_txt} | LoS: {s['step_root_LoS_pct']:.0f}%\n"
                    f"Cycles: {s['total_cycles']} | Depth: {s['max_tree_depth']} | GoalErr: {s['leader_goal_err_m']:.2f}m")
            ax.text(0.03, 0.97, info, transform=ax.transAxes, fontsize=7.8, va="top", ha="left",
                    color=txt_col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_col, edgecolor=txt_col, alpha=0.90),
                    zorder=10)
            ax.tick_params(labelsize=8)

    handles = [plt.Line2D([0], [0], color=ROBOT_COLORS[i], lw=2.2, label=ROBOT_LABELS[i]) for i in range(4)]
    handles.append(plt.Line2D([0], [0], color="#16A34A", lw=1.8, label="Active Directed Visual Link (i -> parent)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Communication-Free Heterogeneous Visual Leader-Follower Navigation (LEAP 2.0m Scale, Ø20cm Robots)",
                 fontsize=12.5, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0, 0.035, 1, 0.978])
    out_path = os.path.join(out_dir, "fig1_three_scene_comparison.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def make_invariants_figure(all_runs: dict, out_dir: str):
    res_prop = all_runs[("ThreeTurn_Serpentine", "proposed")]
    res_pdf = all_runs[("ThreeTurn_Serpentine", "pdf_buggy")]
    res_naive = all_runs[("ThreeTurn_Serpentine", "naive_follow")]

    h = res_prop["hist"]
    cfg = res_prop["cfg"]
    t = h["t"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), dpi=180)

    # (a) Proposition 1 Observer Error vs Analytical ISS Tube Bounds
    ax = axes[0, 0]
    ax.plot(t, h["obs_err_r"] * 100.0, color="#1F77B4", lw=1.6, label="Max Position Error ||e_r|| (cm)")
    ax.axhline(cfg.e_r * 100.0, color="#1F77B4", ls="--", lw=1.3, label=f"Prop. 1 Bound e_r = {cfg.e_r*100:.2f} cm")
    ax2 = ax.twinx()
    ax2.plot(t, h["obs_err_v"], color="#FF7F0E", lw=1.4, alpha=0.85, label="Max Velocity Error ||e_v|| (m/s)")
    ax2.axhline(cfg.e_v, color="#FF7F0E", ls=":", lw=1.3, label=f"Prop. 1 Bound e_v = {cfg.e_v:.2f} m/s")
    ax.set_title("(a) Prop. 1: Body-Frame Anonymous Visual Observer Error", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position Error (cm)", color="#1F77B4")
    ax2.set_ylabel("Velocity Error (m/s)", color="#FF7F0E")
    ax.set_ylim(0, cfg.e_r * 135.0)
    ax2.set_ylim(0, max(cfg.e_v * 1.35, float(np.max(h["obs_err_v"])) * 1.15))
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="upper right")
    ax.grid(True, alpha=0.25)

    # (b) Theorem 1 Dynamic Tree Depth & Zero-Cycle Invariance
    ax = axes[0, 1]
    ax.step(t, h["tree_depth"], where="post", color="#2CA02C", lw=2.0, label="Proposed Tree Depth (Hops to Leader 0)")
    ax.plot(t, h["cycle_count"], color="#D62728", lw=2.0, label="Proposed Directed Cycles (Always 0)")
    ax.plot(res_naive["hist"]["t"], res_naive["hist"]["cycle_count"], color="#999999", ls="--", lw=1.3,
            label="Naive Visual Follow Cycles (Island Loops)")
    ax.set_title("(b) Thm. 1: Zero-Comm Spanning Arborescence & Cycle Audit", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Hops / Cycle Count")
    ax.set_ylim(-0.2, 4.2)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.25)

    # (c) Theorem 2 Safety & Sightline Clearance Margins
    ax = axes[1, 0]
    ax.plot(t, h["min_tree_los_clr"], color="#16A34A", lw=1.7, label="Min Active Tree-Link LoS Clearance (m)")
    ax.axhline(cfg.r_LoS, color="#DC2626", ls="--", lw=1.3, label=f"Hard LoS Occlusion Limit ({cfg.r_LoS:.3f} m)")
    ax.plot(t, h["min_obs_clr"], color="#1F77B4", lw=1.5, label="Min Robot-Obstacle Surface Clearance (m)")
    ax.plot(t, h["min_pair_dist"] - 2 * cfg.r_robot, color="#9333EA", lw=1.4, label="Min Inter-Robot Surface Gap (m)")
    ax.axhline(0.0, color="black", ls=":", lw=1.1)
    ax.set_title("(c) Thm. 2: Continuous-Time Collision & LoS Safety Margins", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Clearance Margin (m)")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(True, alpha=0.25)

    # (d) Theorem 3 Leader Goal Convergence & Max Link Stretch (Proposed vs Unfixed PDF)
    ax = axes[1, 1]
    goal = res_prop["scene"].goal
    dist_prop = np.linalg.norm(h["pos"][:, 0, :] - goal[None, :], axis=-1)
    dist_pdf = np.linalg.norm(res_pdf["hist"]["pos"][:, 0, :] - goal[None, :], axis=-1)
    ax.plot(t, dist_prop, color="#D62728", lw=2.1, label="Proposed: Leader Distance to Goal (m)")
    ax.plot(res_pdf["hist"]["t"], dist_pdf, color="#6B7280", ls="--", lw=1.8, label="Unfixed PDF RWPC: Stalls at 1-Hop Lock")
    ax.plot(t, h["max_tree_len"], color="#2563EB", lw=1.5, alpha=0.85, label="Proposed: Max Active Tree Link Length (m)")
    ax.axhline(cfg.R_c, color="#2563EB", ls=":", lw=1.3, label=f"Max Range Limit R_c = {cfg.R_c:.2f} m")
    ax.set_title("(d) Thm. 3: Snake-Sliding Goal Convergence on 3-Turn Maze", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance (m)")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig2_theoretical_invariants.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def make_animated_gif(all_runs: dict, out_dir: str):
    scene_keys = [
        ("DoubleBend_SCorridor", "Double-Bend S-Corridor"),
        ("ThreeTurn_Serpentine", "3-Turn Serpentine (Snake Relay)"),
        ("BlindTJunction_GoalSwitch", "Blind T-Junction (Goal Switch @ 6s)"),
    ]
    runs = [all_runs[(k, "proposed")] for k, _ in scene_keys]
    max_T = max(r["hist"]["pos"].shape[0] for r in runs)
    n_frames = 75
    frame_indices = np.linspace(0, max_T - 1, n_frames).astype(int)

    frames = []
    for f_num, k_global in enumerate(frame_indices):
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5), dpi=115)
        for idx, ((_, title), res) in enumerate(zip(scene_keys, runs)):
            ax = axes[idx]
            sc = res["scene"]
            h = res["hist"]
            cfg = res["cfg"]
            T = h["pos"].shape[0]
            k = min(k_global, T - 1)
            draw_scene_geometry(ax, sc)

            # Active goal highlight for Scene 3
            cur_g = h["goal"][k]
            ax.scatter([cur_g[0]], [cur_g[1]], marker="*", s=190, color="#EF4444", edgecolor="black", lw=0.8, zorder=9)

            for i in range(4):
                ax.plot(h["pos"][:k + 1, i, 0], h["pos"][:k + 1, i, 1],
                        color=ROBOT_COLORS[i], lw=1.8 if i == 0 else 1.3, alpha=0.75, zorder=4)
                p_now = h["pos"][k, i]
                ax.add_patch(Circle(p_now, cfg.r_robot, facecolor=ROBOT_COLORS[i],
                                    edgecolor="black" if i == 0 else "white", lw=1.1, zorder=7))
                # Body heading indicator line
                psi_i = h["psi"][k, i]
                tip = p_now + cfg.r_robot * 1.15 * np.array([np.cos(psi_i), np.sin(psi_i)])
                ax.plot([p_now[0], tip[0]], [p_now[1], tip[1]], color="white" if i > 0 else "yellow", lw=1.2, zorder=8)

            par_k = h["parent_world"][k]
            adj_k = h["adj"][k]
            for i in range(1, 4):
                u = int(par_k[i])
                if 0 <= u < 4 and u != i:
                    ok = bool(adj_k[i, u])
                    arr = FancyArrowPatch(
                        h["pos"][k, i], h["pos"][k, u],
                        arrowstyle="-|>", mutation_scale=11,
                        color="#16A34A" if ok else "#DC2626", linewidth=1.9, zorder=8
                    )
                    ax.add_patch(arr)

            ax.set_title(f"{title}\nt = {h['t'][k]:.1f} s | Depth = {h['tree_depth'][k]} hops", fontsize=9.8, fontweight="bold")
            ax.tick_params(labelsize=7.5)

        plt.tight_layout()
        fig.canvas.draw()
        w, h_px = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h_px, w, 3)
        frames.append(Image.fromarray(buf).convert("P", palette=Image.ADAPTIVE, colors=128))
        plt.close(fig)

    gif_path = os.path.join(out_dir, "comm_free_3scenes_demo.gif")
    durations = [95] * (len(frames) - 1) + [1200]
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return gif_path


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    with open(os.path.join(out_dir, "sim_results.pkl"), "rb") as f:
        all_runs = pickle.load(f)

    p1 = make_comparison_figure(all_runs, out_dir)
    p2 = make_invariants_figure(all_runs, out_dir)
    p3 = make_animated_gif(all_runs, out_dir)
    print("Generated:", p1, p2, p3)
