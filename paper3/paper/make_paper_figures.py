"""Generate publication-grade IEEE vector PDF plots from saved experiment logs.
No simulations are executed.
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "het_los_dgppo"
FIG_DIR = Path(__file__).resolve().parent / "figure"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> list[dict]:
    with path.open("r") as f:
        return list(csv.DictReader(f))


def build_quant_figure(lang: str = "en"):
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.8,
        "legend.fontsize": 7.4,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
    })
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

    lgg_csv = load_csv(BASE / "runs" / "lgg_minimal_s0" / "metrics.csv")
    rwpc_csv = load_csv(BASE / "runs" / "het_los_dgppo_s0" / "metrics.csv")
    lgg_stress = json.loads((BASE / "lgg_stress_outputs" / "lgg_density_stress_summary.json").read_text())
    rwpc_stress = json.loads((BASE / "stress_outputs" / "density_stress_summary.json").read_text())
    scaleup = json.loads((BASE / "scaleup_outputs" / "scaleup_summary.json").read_text())
    dense_su = json.loads((BASE / "dense_scaleup_outputs" / "dense_scaleup_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.65), dpi=220)

    # Panel (a): Training convergence (0..240 updates comparison + full RWPC up to 240)
    ax = axes[0]
    u_lgg = [int(r["update"]) for r in lgg_csv]
    j_lgg = [float(r["eval_joint_mean"]) for r in lgg_csv]
    u_rwpc = [int(r["update"]) for r in rwpc_csv if int(r["update"]) <= 240]
    j_rwpc = [float(r["eval_joint_mean"]) for r in rwpc_csv if int(r["update"]) <= 240]

    lbl_lgg = "LGG-Het-DGPPO (Stateless Smooth)" if lang == "en" else "LGG-Het-DGPPO（无状态光滑）"
    lbl_rwpc = "RWPC-Het-DGPPO (160-Line Boolean)" if lang == "en" else "RWPC-Het-DGPPO（布尔有向树）"
    ax.plot(u_lgg, j_lgg, "-o", color="#1D4ED8", linewidth=2.2, markersize=5.5, label=lbl_lgg)
    ax.plot(u_rwpc, j_rwpc, "--s", color="#64748B", linewidth=1.8, markersize=5.0, label=lbl_rwpc)
    ax.axhline(100.0, color="#16A34A", linestyle=":", linewidth=1.1, alpha=0.8)
    ax.set_xlim(0, 250)
    ax.set_ylim(-4, 106)
    ax.grid(True, linestyle=":", alpha=0.55)
    if lang == "en":
        ax.set_xlabel("Training Updates (x 81,920 env steps)")
        ax.set_ylabel("3-Scenario Mean Joint Success (%)")
        ax.set_title("(a) Training Convergence & Stability", fontweight="bold")
    else:
        ax.set_xlabel("训练更新轮次（每轮 81,920 交互步）")
        ax.set_ylabel("三场景平均联合成功率 (%)")
        ax.set_title("(a) 训练收敛速度与稳定性对比", fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.92)

    # Panel (b): Zero-shot obstacle density stress test (N=4, 10 -> 24.1 placed pillars)
    ax = axes[1]
    x_obs = [r["mean_obs"] for r in lgg_stress]
    ax.plot(x_obs, [r["acyc_step"] for r in lgg_stress], "-^", color="#7C3AED", linewidth=1.9, markersize=5.2,
            label="LGG <=> G_LoS Equiv. %" if lang == "en" else "LGG 连通等价率 (%)")
    ax.plot(x_obs, [r["reach"] for r in lgg_stress], "-.D", color="#D97706", linewidth=1.8, markersize=4.8,
            label="LGG Team Reach %" if lang == "en" else "LGG 团队到达率 (%)")
    ax.plot(x_obs, [r["joint_success"] for r in lgg_stress], "-o", color="#1D4ED8", linewidth=2.2, markersize=5.5,
            label="LGG Joint Success %" if lang == "en" else "LGG 联合成功率 (%)")
    ax.plot([r["mean_obs"] for r in rwpc_stress], [r["joint_success"] for r in rwpc_stress],
            "--s", color="#64748B", linewidth=1.6, markersize=4.8,
            label="RWPC Joint Success %" if lang == "en" else "RWPC 联合成功率 (%)")
    ax.axvline(13.0, color="#334155", linestyle="--", linewidth=1.1)
    ax.text(13.25, 53.0, "Train Max\n(13 pillars)", fontsize=7.4, color="#334155", fontweight="bold")
    ax.set_ylim(0, 106)
    ax.grid(True, linestyle=":", alpha=0.55)
    if lang == "en":
        ax.set_xlabel("Actual Placed Pillars in 4m x 4m Arena")
        ax.set_ylabel("Zero-Shot Rate (%)")
        ax.set_title("(b) Zero-Shot Obstacle Density Stress (N=4)", fontweight="bold")
    else:
        ax.set_xlabel("4m x 4m 场地实放障碍柱均值")
        ax.set_ylabel("零样本测试指标 (%)")
        ax.set_title("(b) 障碍密度递增零样本测试 (N=4)", fontweight="bold")
    ax.legend(loc="lower left", framealpha=0.92)

    # Panel (c): Multi-robot scale-up crossover (3-scene mean + N=8 dense forest)
    ax = axes[2]
    cats = (
        ["3-Scene\nN=4", "3-Scene\nN=6", "3-Scene\nN=8", "N=8\n14-Pil", "N=8\n20-Pil", "N=8\n26-Pil"]
        if lang == "en"
        else ["三场景\nN=4", "三场景\nN=6", "三场景\nN=8", "N=8\n14柱", "N=8\n20柱", "N=8\n26柱"]
    )
    lgg_vals = [
        scaleup["LGG-Minimalist"]["4"]["Mean"]["joint_success"],
        scaleup["LGG-Minimalist"]["6"]["Mean"]["joint_success"],
        scaleup["LGG-Minimalist"]["8"]["Mean"]["joint_success"],
        dense_su["LGG-Minimalist"]["8"]["D1: 14 Pillars"]["joint_success"],
        dense_su["LGG-Minimalist"]["8"]["D2: 20 Pillars"]["joint_success"],
        dense_su["LGG-Minimalist"]["8"]["D3: 26 Pillars"]["joint_success"],
    ]
    rwpc_vals = [
        scaleup["Boolean-RWPC"]["4"]["Mean"]["joint_success"],
        scaleup["Boolean-RWPC"]["6"]["Mean"]["joint_success"],
        scaleup["Boolean-RWPC"]["8"]["Mean"]["joint_success"],
        dense_su["Boolean-RWPC"]["8"]["D1: 14 Pillars"]["joint_success"],
        dense_su["Boolean-RWPC"]["8"]["D2: 20 Pillars"]["joint_success"],
        dense_su["Boolean-RWPC"]["8"]["D3: 26 Pillars"]["joint_success"],
    ]
    xi = np.arange(len(cats))
    w = 0.35
    b1 = ax.bar(xi - w / 2, lgg_vals, width=w, color="#1D4ED8", alpha=0.92,
                label="LGG-Het-DGPPO" if lang == "en" else "极简光滑 LGG")
    b2 = ax.bar(xi + w / 2, rwpc_vals, width=w, color="#94A3B8", edgecolor="#475569", linewidth=0.7,
                label="RWPC-Het-DGPPO" if lang == "en" else "布尔树 RWPC")
    for rect in b1:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5,
                f"{rect.get_height():.0f}", ha="center", va="bottom", fontsize=7.0,
                fontweight="bold", color="#1E3A8A")
    for rect in b2:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5,
                f"{rect.get_height():.0f}", ha="center", va="bottom", fontsize=7.0, color="#334155")
    ax.axvline(2.5, color="#475569", linestyle=":", linewidth=1.0)
    ax.set_xticks(xi)
    ax.set_xticklabels(cats, fontsize=7.5)
    ax.set_ylim(0, 114)
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    if lang == "en":
        ax.set_ylabel("Zero-Shot Joint Success (%)")
        ax.set_title("(c) Team Scale-Up & High-Density Crossover", fontweight="bold")
    else:
        ax.set_ylabel("零样本联合成功率 (%)")
        ax.set_title("(c) 多机规模扩展与高密反超对比", fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.92)

    fig.tight_layout()
    suffix = "" if lang == "en" else "_zh"
    fig.savefig(FIG_DIR / f"fig_quant_analysis{suffix}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"fig_quant_analysis{suffix}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    # Copy existing rendered trajectory figures (zero simulation!)
    shutil.copy2(BASE / "lgg_eval_outputs" / "lgg_minimal_3scenes.png", FIG_DIR / "fig_lgg_3scenes.png")
    shutil.copy2(BASE / "eval_outputs" / "het_rl_3scenes.png", FIG_DIR / "fig_rwpc_3scenes.png")
    shutil.copy2(BASE / "scaleup_outputs" / "scaleup_n8_3scenes.png", FIG_DIR / "fig_scaleup_n8.png")
    shutil.copy2(BASE / "dense_scaleup_outputs" / "dense_scaleup_3x3.png", FIG_DIR / "fig_dense_scaleup_3x3.png")

    build_quant_figure("en")
    print("Prepared all paper figures in", FIG_DIR)


if __name__ == "__main__":
    main()
