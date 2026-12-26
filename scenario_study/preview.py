"""Plot study layouts without running a policy."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
import numpy as np

from .maps import layouts, check_all


OUT = Path(__file__).resolve().parents[1] / "results/scenario_study/preview"
CJK_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
COLORS = ["#1972b1", "#e87b17", "#119363", "#8c54b6"]
TITLES = [
    ("Switchback", "场景二   连续六弯通道"),
    ("Inspection", "场景三   分散巡检"),
]


def plot(ax, case, title):
    states, levels = layouts(case, 20261213, 5)
    i = {"Switchback": 1, "SwitchbackFilled": 1, "Inspection": 3, "DigitTwo": 1}[case]
    margins = np.asarray(check_all(states))[i]
    assert (margins[:,0] >= .072).all() and (margins[:,1] >= .122).all()
    assert (margins[:,2] <= .44).all() and (margins[:,3] >= .05).all()
    sc = states.scene
    size = float(sc.area_size[i])
    ax.set_aspect("equal")
    ax.set(xlim=(0, size), ylim=(0, size), facecolor="#f6f9fa")
    ax.set_axisbelow(True)
    ticks = np.arange(0,size,.5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.grid(color="#dce6e9", linewidth=.5)
    ax.tick_params(length=0, labelsize=8, colors="#5c717b", pad=4)
    for side in ax.spines.values():
        side.set_color("#536675")
    title_font = FontProperties(fname=CJK_FONT, size=13) if CJK_FONT.is_file() else None
    ax.set_title(title, loc="left", fontsize=13, color="#132e40", pad=9, fontproperties=title_font)
    for c, wh, valid in zip(sc.rect_centers[i], sc.rect_wh[i], sc.rect_valid[i]):
        if valid:
            ax.add_patch(Rectangle(c-wh/2, *wh, color="#758591", lw=0))
    for index, (c, r, valid) in enumerate(zip(sc.circle_centers[i], sc.circle_radii[i], sc.circle_valid[i])):
        if valid:
            color = "#BC6843" if case == "SwitchbackFilled" and index >= 2 else "#526574"
            ax.add_patch(Circle(c, float(r), color=color, lw=0))
    start = np.asarray(states.pos[i])
    for u, v in zip(*np.where(np.triu(states.tree[i],1))):
        ax.plot(*start[[u,v]].T, color="#21665e", lw=1.6, zorder=3)
    for index, (p, g, color) in enumerate(zip(start, states.goal[i], COLORS), 1):
        ax.add_patch(Circle(p, .05, ec="white", fc=color, lw=1.0, zorder=5))
        ax.scatter(*g, marker="D" if case == "DigitTwo" else "*",
                   s=172 if case == "Inspection" else 52 if case == "DigitTwo" else 105, c=color,
                   edgecolors="#203345", linewidths=.55, zorder=5)
        if case == "DigitTwo":
            offset = -8 if index % 2 else 8
            for point in (p, g):
                ax.annotate(str(index), point, xytext=(offset, 0), textcoords="offset points",
                            ha="right" if offset < 0 else "left", va="center", color=color)
    if case == "DigitTwo":
        h = levels[i]/2
        for x,y,dx,dy in [(3.74,size-h,.22,0), (size-h,3.75,0,-.23),
                          (2.22,size/2,-.25,0), (h,1.68,0,-.24), (2.49,h,.24,0)]:
            ax.annotate("", (x+dx,y+dy), (x,y),
                        arrowprops={"arrowstyle": "-|>", "color": "#708798", "lw": 1.4})
    desc = "两组内侧工位间距" if case == "Inspection" else "通道宽度"
    label_font = FontProperties(fname=CJK_FONT, size=9.5) if CJK_FONT.is_file() else None
    ax.set_xlabel(f"{size:.1f} m × {size:.1f} m     |     {desc} {levels[i]:.2f} m",
                  fontsize=9.5, color="#3e5866", labelpad=5, fontproperties=label_font)
    print(title, "start and goal checks", margins.round(3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--digit-two", action="store_true")
    mode.add_argument("--filled-switchback", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
                         "axes.unicode_minus": False, "pdf.fonttype": 3})
    if args.filled_switchback:
        titles = [("SwitchbackFilled", "六弯通道 · 补齐墙体并新增一根立柱")]
        name = "six_turn_filled"
    elif args.digit_two:
        titles = [("DigitTwo", "数字 2 形转弯通道 · 起终点均为 2 × 2 方阵")]
        name = "digit_two"
    else:
        titles, name = TITLES, "layouts"
    fig, axes = plt.subplots(1, len(titles), figsize=(6.6 if len(titles) == 1 else 11.6, 6.6),
                             squeeze=False)
    fig.subplots_adjust(top=.847, bottom=.1, left=.044, right=.977, wspace=.13)
    handles = [Line2D([],[],ls="", marker="o",color=COLORS[0], ms=9,label="起点"),
               Line2D([],[],ls="",marker="D" if args.digit_two else "*",
                      color=COLORS[0],ms=8 if args.digit_two else 13,label="同色目标"),
               Line2D([],[],color="#21665e",label="初始树边"),
               Patch(color="#758591",label="障碍物")]
    if args.filled_switchback:
        handles.append(Line2D([],[],ls="",marker="o",color="#BC6843",ms=7,label="新增立柱"))
    legend_font = FontProperties(fname=CJK_FONT, size=10) if CJK_FONT.is_file() else None
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.51,.951), ncol=len(handles),
               handlelength=1.4, columnspacing=1.3, fontsize=10, prop=legend_font, frameon=False)
    for ax, spec in zip(axes.flat, titles):
        plot(ax, *spec)
    for ext in ("png","pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
