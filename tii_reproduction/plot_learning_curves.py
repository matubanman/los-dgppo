#!/usr/bin/env python3
"""Reproduce IEEE TII Fig. 5 held-out 3-seed validation learning curves directly from
bundled training logs (`pretrained/*/metrics.jsonl` or `runs/RandomClutter/*/metrics.jsonl`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_ckpt_root(user_root: Path | None) -> Path:
    if user_root is not None:
        return user_root
    pre = REPO_ROOT / "pretrained"
    if (pre / "los_dgppo_n4_s0" / "metrics.jsonl").is_file():
        return pre
    return REPO_ROOT / "runs" / "RandomClutter"


def load_eval(ckpt_root: Path, name: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    rows = [
        json.loads(line)
        for line in (ckpt_root / name / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    erows = [r for r in rows if r.get("kind") == "eval"]
    steps = np.array([r["step"] for r in erows], dtype=float)
    vals = np.array([r[key] for r in erows], dtype=float)
    return steps, vals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-root", type=Path, default=None, help="directory containing *_n4_s* folders")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "paper_figures")
    args = p.parse_args()

    ckpt_root = resolve_ckpt_root(args.ckpt_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 7.6,
        "axes.linewidth": 0.55,
        "axes.edgecolor": "#222222",
        "pdf.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 2, figsize=(3.48, 1.82), dpi=300)
    fig.subplots_adjust(left=0.118, right=0.978, top=0.755, bottom=0.228, wspace=0.165)

    metrics = [
        ("safe_los_reach_pct", "(a) Joint LoS-reach (%)"),
        ("safety_pct", "(b) Collision-free (%)"),
    ]
    c_ours = "#0072BD"
    c_mappo = "#D95319"

    for i, (ax, (key, title)) in enumerate(zip(axes, metrics)):
        s0, y0 = load_eval(ckpt_root, "los_dgppo_n4_s0", key)
        s1, y1 = load_eval(ckpt_root, "los_dgppo_n4_s1", key)
        s2, y2 = load_eval(ckpt_root, "los_dgppo_n4_s2", key)
        Y = np.stack([y0, y1, y2], axis=0)
        mean = Y.mean(axis=0)
        sd = Y.std(axis=0, ddof=1)
        sm, ym = load_eval(ckpt_root, "gnn_ppo_penalty_n4_s0", key)

        x = s0 / 1000.0
        xm = sm / 1000.0
        ax.axhline(95.0, color="#888888", ls="--", lw=0.55, zorder=1)
        ax.fill_between(x, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100), color=c_ours, alpha=0.18, lw=0)
        ax.plot(x, mean, color=c_ours, lw=1.15, zorder=4)
        ax.plot(xm, ym, color=c_mappo, lw=0.95, ls="-.", zorder=3)

        ax.set_title(title, fontsize=7.6, fontweight="bold", pad=3.5)
        ax.set_xlabel(r"Updates ($\times10^3$)", fontsize=7.3, labelpad=2.0)
        if i == 0:
            ax.set_ylabel("Validation rate (%)", fontsize=7.3, labelpad=2.0)
        else:
            ax.set_yticklabels([])
        ax.set_xlim(0.0, 3.0)
        ax.set_ylim(0.0, 103.0)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(True, ls=":", lw=0.35, alpha=0.5)

    handles = [
        Line2D([0], [0], color=c_ours, lw=1.15, label="LoS-DGPPO (3 seeds, ±SD)"),
        Line2D([0], [0], color=c_mappo, lw=0.95, ls="-.", label="MAPPO (1 seed)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.995), ncol=2, frameon=False, fontsize=7.0)

    out_pdf = args.out_dir / "fig_training.pdf"
    out_png = args.out_dir / "fig_training.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=240)
    plt.close(fig)
    print(f"Saved held-out validation curves: {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
