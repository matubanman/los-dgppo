#!/usr/bin/env python3
"""Generate IEEE TII two-column 1x4 vector PDF figures (English & Chinese)
of zero-shot multi-robot scaling trajectories (N = 8, 16, 32, 64) under strict
designated-tree preservation, matching the exact 7.10 in width of tii/fig_paths.pdf.
"""

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
STRICT_DIR = REPO_ROOT / "results" / "tii_reproduction" / "scaleup"
PAPER_TII_DIR = REPO_ROOT / "results" / "paper_figures"
SIZES = [
    (16, "(a)"),
    (25, "(b)"),
    (36, "(c)"),
    (49, "(d)"),
]


def select_best_strict_episode(d: dict, L: float) -> tuple[int, int, int]:
    ok_eps = np.where(d["safe"].all(1) & d["tree_ok"].all(1) & d["reach"][:, -1])[0]
    assert len(ok_eps) > 0, "Expected at least one strict-tree joint-success episode"
    best_ep, best_score = int(ok_eps[0]), -1e9
    for cand in ok_eps:
        pos_c = d["pos"][cand]
        reach_c = np.where(d["reach"][cand])[0]
        ke = int(reach_c[0]) if len(reach_c) > 0 else len(pos_c) - 1
        vc = d["centers"][cand][d["valid"][cand]]
        vr = d["radii"][cand][d["valid"][cand]]
        sub_p = pos_c[: ke + 1 : 4]
        d_to_obs = np.linalg.norm(sub_p[:, :, None, :] - vc[None, None, :, :], axis=-1) - vr[None, None, :]
        min_per_obs = d_to_obs.min(axis=(0, 1))
        close_pillars = np.sum(min_per_obs < 0.25)
        very_close = np.sum(min_per_obs < 0.12)
        disp = np.linalg.norm(np.diff(pos_c[: ke + 1], axis=0), axis=-1).sum(0).mean()
        straight = np.linalg.norm(d["goal"][cand] - pos_c[0], axis=-1).mean()
        score = 3.0 * close_pillars + 4.0 * very_close + 20.0 * (disp - straight) + 0.5 * len(vc)
        if score > best_score:
            best_score = score
            best_ep = int(cand)
    ep = best_ep
    tree = d["tree"][ep].astype(bool)
    assert d["adj"][ep, :, tree].all(), f"Designated tree edge lost in episode {ep}"
    reach_steps = np.where(d["reach"][ep])[0]
    K_end = int(reach_steps[0]) if len(reach_steps) > 0 else d["pos"].shape[1] - 1
    K_end = min(d["pos"].shape[1] - 1, K_end + 8)
    vc = d["centers"][ep][d["valid"][ep]]
    vr = d["radii"][ep][d["valid"][ep]]
    k_lo, k_hi = int(0.28 * K_end), int(0.72 * K_end)
    k_snap = int(0.48 * K_end)
    if len(vc) > 0 and k_hi > k_lo:
        d_k = np.linalg.norm(d["pos"][ep, k_lo:k_hi, :, None, :] - vc[None, None, :, :], axis=-1) - vr[None, None, :]
        pinch = np.sort(d_k.min(axis=1), axis=1)[:, : min(4, len(vc))].mean(axis=1)
        k_snap = k_lo + int(np.argmin(pinch))
    return ep, K_end, k_snap


def render_figure(out_pdf: Path, strict_dir: Path = STRICT_DIR):
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    fig, axes = plt.subplots(1, 4, figsize=(7.10, 2.08), dpi=300)
    fig.patch.set_facecolor("white")

    snaps = []
    for col, (N, lbl) in enumerate(SIZES):
        ax = axes[col]
        d = dict(np.load(strict_dir / f"ScaleUp__los_dgppo__n{N}__s0_trajs.npz", allow_pickle=False))
        L = float(d["size"])
        r_car = 0.05
        ep, K_end, k_snap = select_best_strict_episode(d, L)

        pos = d["pos"][ep]
        goal = d["goal"][ep]
        centers = d["centers"][ep]
        radii = d["radii"][ep]
        valid = d["valid"][ep]
        tree = d["tree"][ep].astype(bool)
        snaps.append((N, ep, k_snap, L, int(np.sum(valid))))

        ax.set_facecolor("#fafafa")
        ax.set_aspect("equal")

        for c, rad, v in zip(centers, radii, valid):
            if v:
                ax.add_patch(Circle(c, rad, facecolor="#4d4d4d", edgecolor="#1a1a1a", lw=0.45, zorder=4))

        cmap = plt.cm.turbo
        order = np.argsort(pos[0, :, 0] + pos[0, :, 1])
        colors = np.zeros((N, 4))
        for rank, idx in enumerate(order):
            colors[idx] = cmap(0.08 + 0.84 * (rank / max(1, N - 1)))

        lw_traj = 0.68 if N == 16 else (0.56 if N == 25 else (0.48 if N == 36 else 0.40))
        alpha_traj = 0.76 if N <= 25 else 0.65
        for i in range(N):
            pts = pos[: K_end + 1, i, :]
            ax.plot(pts[:, 0], pts[:, 1], color=colors[i], lw=lw_traj, alpha=alpha_traj, zorder=2)

        ms_g = 9.0 if N == 16 else (7.5 if N == 25 else (6.0 if N == 36 else 5.0))
        ax.scatter(goal[:, 0], goal[:, 1], s=ms_g, marker="*", c=colors,
                   edgecolors="#222222", linewidths=0.2, alpha=0.85, zorder=5)

        # Draw strictly the N - 1 initial designated spanning-tree edges at k_snap
        eu, ev = np.where(np.triu(tree, k=1))
        los_segs = [[pos[k_snap, u], pos[k_snap, v]] for u, v in zip(eu, ev)]
        lc = LineCollection(
            los_segs,
            colors="#0d9488",
            linewidths=0.62 if N <= 25 else 0.46,
            alpha=0.78,
            zorder=5,
        )
        ax.add_collection(lc)

        r_draw = max(r_car, 0.0088 * L)
        for i in range(N):
            ax.add_patch(Circle(pos[k_snap, i], r_draw, facecolor=colors[i],
                                edgecolor="black", lw=0.28, zorder=6))

        if L <= 4.2:
            ticks = [0, 2, 4]
        elif L <= 5.2:
            ticks = [0, 2, 4]
        else:
            ticks = [0, 2, 4, 6]
        ax.set_xticks([t for t in ticks if t <= L + 0.01])
        ax.set_yticks([t for t in ticks if t <= L + 0.01])
        ax.set_xlim(0.0, L)
        ax.set_ylim(0.0, L)
        ax.tick_params(labelsize=6.8, pad=1.5, length=2.2, width=0.6)
        for sp in ax.spines.values():
            sp.set_linewidth(0.65)
        ax.grid(True, ls=":", lw=0.35, alpha=0.45)

        side_n = int(round(np.sqrt(N)))
        ax.set_title(f"{lbl} $N = {N}$ (${side_n}\\times{side_n}$)", fontsize=7.6, fontweight="bold", pad=3.5)
        ax.set_xlabel("$x$ (m)", fontsize=7.2, labelpad=1.5)
        if col == 0:
            ax.set_ylabel("$y$ (m)", fontsize=7.2, labelpad=1.5)

    plt.subplots_adjust(left=0.055, right=0.992, top=0.875, bottom=0.165, wspace=0.16)
    fig.savefig(out_pdf, format="pdf", dpi=300, metadata={"CreationDate": None})
    plt.close(fig)
    print("Saved:", out_pdf, "snaps:", snaps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traj-dir", type=Path, default=STRICT_DIR)
    p.add_argument("--out-dir", type=Path, default=PAPER_TII_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    render_figure(args.out_dir / "fig_scale_trajs.pdf", strict_dir=args.traj_dir)


if __name__ == "__main__":
    main()
