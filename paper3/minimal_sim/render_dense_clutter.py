#!/usr/bin/env python3
"""Render dense scattered obstacle comparison figure, 20-seed Monte Carlo summary,
and 3-scene animated GIF from outputs/dense_clutter_results.pkl.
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
import sim_comm_free_los as base  # noqa: F401
from sim_comm_free_los import SysConfig, Scene2D  # noqa: F401

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROBOT_COLORS = ["#D62728", "#1F77B4", "#2CA02C", "#FF7F0E"]
ROBOT_LABELS = ["Leader 0 (Map+Goal)", "Follower 1 (Anon.)", "Follower 2 (Anon.)", "Follower 3 (Anon.)"]


def draw_scene(ax, scene: Scene2D):
    xmin, xmax, ymin, ymax = scene.bounds
    ax.set_xlim(xmin - 0.08, xmax + 0.08)
    ax.set_ylim(ymin - 0.08, ymax + 0.08)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                           fill=False, edgecolor="#222222", linewidth=1.7))
    for cx, cy, hx, hy in scene.rects:
        ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy,
                               facecolor="#4A4F55", edgecolor="#1E2226", lw=1.0, zorder=3))
    for cx, cy, rad in scene.circles:
        ax.add_patch(Circle((cx, cy), rad,
                            facecolor="#5B6168", edgecolor="#1E2226", lw=1.0, zorder=3))
    if scene.goal_switch is not None:
        g0, g1 = scene.goal, scene.goal_switch[1]
        ax.scatter([g0[0]], [g0[1]], marker="x", s=65, color="#888888", linewidths=1.8, zorder=4)
        ax.text(g0[0], g0[1] - 0.24, "Old Goal", fontsize=7.2, color="#666666", ha="center")
        ax.scatter([g1[0]], [g1[1]], marker="*", s=155, color="#D62728", edgecolor="black", lw=0.6, zorder=6)
    else:
        g = scene.goal
        ax.scatter([g[0]], [g[1]], marker="*", s=155, color="#D62728", edgecolor="black", lw=0.6, zorder=6)


def make_dense_comparison_fig(det_runs: dict, mc_stats: dict, out_dir: str):
    scenes = [
        ("DensePillar_Forest16", "Scene A: 16-Pillar Forest"),
        ("MixedScattered_Clutter", "Scene B: Mixed Blocks & Pillars"),
        ("DenseField_DynamicSwitch", "Scene C: 12-Pillar + Goal Switch"),
    ]
    modes = [
        ("naive_follow", "Naive Shortest-Path"),
        ("pdf_buggy", "Unfixed PDF RWPC"),
        ("proposed_v1", "Proposed v1 (Single-q*)"),
        ("proposed", "Proposed v2 (Dual-Slit + Homotopy)"),
    ]

    fig = plt.figure(figsize=(15.5, 13.8), dpi=180)
    gs = fig.add_gridspec(4, 4, height_ratios=[1.0, 1.0, 1.0, 0.72], hspace=0.28, wspace=0.18)

    for r, (sc_name, sc_title) in enumerate(scenes):
        for c, (md_name, md_title) in enumerate(modes):
            ax = fig.add_subplot(gs[r, c])
            res = det_runs[(sc_name, md_name)]
            sc, h, s, cfg = res["scene"], res["hist"], res["summary"], res["cfg"]
            draw_scene(ax, sc)

            pos_hist = h["pos"]
            T = pos_hist.shape[0]
            mid_k = min(T - 1, int(0.55 * T))
            for i in range(pos_hist.shape[1]):
                ax.plot(pos_hist[:, i, 0], pos_hist[:, i, 1], color=ROBOT_COLORS[i],
                        lw=2.0 if i == 0 else 1.35, alpha=0.9 if i == 0 else 0.78, zorder=4)
                ax.add_patch(Circle(pos_hist[0, i], cfg.r_robot * 0.72, fill=False,
                                    edgecolor=ROBOT_COLORS[i], ls="--", lw=0.9, zorder=5))
                ax.add_patch(Circle(pos_hist[mid_k, i], cfg.r_robot,
                                    facecolor=ROBOT_COLORS[i], edgecolor="white", lw=0.75, zorder=7))

            par_mid = h["parent_world"][mid_k]
            adj_mid = h["adj"][mid_k]
            for i in range(1, pos_hist.shape[1]):
                u = int(par_mid[i])
                if 0 <= u < pos_hist.shape[1] and u != i:
                    ok = bool(adj_mid[i, u])
                    ax.add_patch(FancyArrowPatch(
                        pos_hist[mid_k, i], pos_hist[mid_k, u],
                        arrowstyle="-|>", mutation_scale=9.5,
                        color="#16A34A" if ok else "#DC2626", ls="-" if ok else ":", lw=1.5, zorder=8
                    ))

            if r == 0:
                ax.set_title(md_title, fontsize=10.2, fontweight="bold", pad=7)
            if c == 0:
                ax.set_ylabel(sc_title + "\ny (m)", fontsize=9.2, fontweight="bold")
            if r == 2:
                ax.set_xlabel("x (m)", fontsize=8.8)

            st = "ARRIVED" if s["arrived"] else ("DISCONN." if not s["cont_all_time_root_LoS"] else "STALLED")
            bg = "#DCFCE7" if s["arrived"] else ("#FEE2E2" if not s["cont_all_time_root_LoS"] else "#FEF3C7")
            fg = "#166534" if s["arrived"] else ("#991B1B" if not s["cont_all_time_root_LoS"] else "#92400E")
            txt = f"{st} | LoS:{s['step_root_LoS_pct']:.0f}%\nCyc:{s['total_cycles']} | Err:{s['leader_goal_err_m']:.2f}m"
            ax.text(0.03, 0.97, txt, transform=ax.transAxes, fontsize=7.3, va="top", ha="left",
                    color=fg, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=bg, edgecolor=fg, alpha=0.90), zorder=10)
            ax.tick_params(labelsize=7.5)

    # Bottom row: 20-Seed Random Dense Scattered Pillar Monte Carlo Bar Chart
    ax_mc = fig.add_subplot(gs[3, :])
    metrics = ["Collision-Free\nSafety (%)", "All-Time Continuous\nRoot LoS (%)",
               "Zero-Cycle\nEpisodes (%)", "Joint Connected\nArrival (%)"]
    x = np.arange(len(metrics))
    width = 0.19
    bar_cols = ["#EF4444", "#9CA3AF", "#3B82F6", "#16A34A"]

    for idx, (md_name, md_title) in enumerate(modes):
        rows = mc_stats[md_name]
        vals = [
            float(np.mean([r["cont_all_safe"] for r in rows]) * 100.0),
            float(np.mean([r["cont_all_time_root_LoS"] for r in rows]) * 100.0),
            float(np.mean([r["total_cycles"] == 0 for r in rows]) * 100.0),
            float(np.mean([r["arrived"] and r["cont_all_safe"] and r["cont_all_time_root_LoS"] for r in rows]) * 100.0),
        ]
        rects = ax_mc.bar(x + (idx - 1.5) * width, vals, width, label=md_title, color=bar_cols[idx], alpha=0.90)
        for b in rects:
            hv = b.get_height()
            ax_mc.text(b.get_x() + b.get_width() / 2.0, hv + 1.5, f"{hv:.0f}%",
                       ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax_mc.set_xticks(x)
    ax_mc.set_xticklabels(metrics, fontsize=9.8, fontweight="bold")
    ax_mc.set_ylim(0, 128)
    ax_mc.set_ylabel("Percentage (%)", fontsize=9.5)
    ax_mc.set_title("20-Seed Random Dense Scattered Pillar Forest Monte Carlo (15 Random Pillars per Map, 0-Comm)",
                    fontsize=10.8, fontweight="bold")
    ax_mc.legend(loc="upper center", ncol=4, fontsize=9.0, frameon=True)
    ax_mc.grid(axis="y", alpha=0.25)

    out_path = os.path.join(out_dir, "fig3_dense_clutter_comparison.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_dense_gif(det_runs: dict, out_dir: str):
    scene_keys = [
        ("DensePillar_Forest16", "16-Pillar Dense Forest"),
        ("MixedScattered_Clutter", "Mixed Blocks & Pillars"),
        ("DenseField_DynamicSwitch", "12-Pillar + Goal Switch @ 7.5s"),
    ]
    runs = [det_runs[(k, "proposed")] for k, _ in scene_keys]
    max_T = max(r["hist"]["pos"].shape[0] for r in runs)
    frame_indices = np.linspace(0, max_T - 1, 72).astype(int)

    frames = []
    for k_global in frame_indices:
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=115)
        for idx, ((_, title), res) in enumerate(zip(scene_keys, runs)):
            ax = axes[idx]
            sc, h, cfg = res["scene"], res["hist"], res["cfg"]
            k = min(k_global, h["pos"].shape[0] - 1)
            draw_scene(ax, sc)
            cur_g = h["goal"][k]
            ax.scatter([cur_g[0]], [cur_g[1]], marker="*", s=180, color="#EF4444", edgecolor="black", lw=0.8, zorder=9)

            for i in range(4):
                ax.plot(h["pos"][:k + 1, i, 0], h["pos"][:k + 1, i, 1],
                        color=ROBOT_COLORS[i], lw=1.8 if i == 0 else 1.3, alpha=0.75, zorder=4)
                p_now = h["pos"][k, i]
                ax.add_patch(Circle(p_now, cfg.r_robot, facecolor=ROBOT_COLORS[i],
                                    edgecolor="black" if i == 0 else "white", lw=1.1, zorder=7))
                psi_i = h["psi"][k, i]
                tip = p_now + cfg.r_robot * 1.15 * np.array([np.cos(psi_i), np.sin(psi_i)])
                ax.plot([p_now[0], tip[0]], [p_now[1], tip[1]], color="white" if i > 0 else "yellow", lw=1.2, zorder=8)

            par_k, adj_k = h["parent_world"][k], h["adj"][k]
            for i in range(1, 4):
                u = int(par_k[i])
                if 0 <= u < 4 and u != i:
                    ax.add_patch(FancyArrowPatch(
                        h["pos"][k, i], h["pos"][k, u], arrowstyle="-|>", mutation_scale=11,
                        color="#16A34A" if bool(adj_k[i, u]) else "#DC2626", lw=1.85, zorder=8
                    ))
            ax.set_title(f"{title}\nt = {h['t'][k]:.1f} s | Depth = {h['tree_depth'][k]} hops", fontsize=9.6, fontweight="bold")
            ax.tick_params(labelsize=7.5)

        plt.tight_layout()
        fig.canvas.draw()
        w, h_px = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h_px, w, 3)
        frames.append(Image.fromarray(buf).convert("P", palette=Image.ADAPTIVE, colors=128))
        plt.close(fig)

    gif_path = os.path.join(out_dir, "dense_clutter_3scenes_demo.gif")
    frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                   duration=[95] * (len(frames) - 1) + [1200], loop=0, optimize=True)
    return gif_path


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    with open(os.path.join(out_dir, "dense_clutter_results.pkl"), "rb") as f:
        data = pickle.load(f)
    p_fig = make_dense_comparison_fig(data["det_runs"], data["mc_stats"], out_dir)
    p_gif = make_dense_gif(data["det_runs"], out_dir)
    print("Generated:", p_fig, p_gif)
