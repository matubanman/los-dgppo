"""Plot matched four-robot rollouts. No simulation or outcome-based selection.

Usage: python plot_figure4.py RESULTS_DIR [--indices 0 0 0]
Indices are zero-based, in DenseClutter, Switchback, Inspection order.
Green segments form a spanning forest of the final physical graph.
Red dashes are links lost across components at the first disconnection.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np


SCENES = {"DenseClutter": "Dense Clutter", "Switchback": "Six-turn aisle",
          "Inspection": "Distributed inspection"}
METHODS = {"vanilla_dgppo": "Vanilla DGPPO", "dec_cbf_qp": "DecCBF-QP+LoS",
           "gnn_ppo_penalty": "GNN-PPO-Penalty", "los_dgppo": "LoS-DGPPO"}
COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd")
GEOMETRY = ("goal", "centers", "radii", "valid", "rect", "wh", "rect_valid")


def load_row(folder, scene, index):
    row = []
    for method in METHODS:
        path = folder / f"{scene}__{method}.npz"
        with np.load(path, allow_pickle=False) as archive:
            fields = GEOMETRY + ("pos", "tree", "adj", "safe", "connected", "reach")
            data = {k: archive[k][index] for k in fields}
            data["size"] = archive["size"].item()
        if row:
            for key in GEOMETRY + ("size",):
                np.testing.assert_allclose(data[key], row[0][key], atol=1e-6,
                                           err_msg=f"Different {key}: {path}")
            np.testing.assert_allclose(data["pos"][0], row[0]["pos"][0], atol=1e-6,
                                       err_msg=f"Different starts: {path}")
        row.append(data)
    return row


def outcome(d):
    collision = not d["safe"].all()
    disconnected = not d["connected"].all()
    if collision:
        return ("Collision + LoS loss" if disconnected else "Collision"), "#b62329"
    if disconnected:
        return "LoS Broken", "#bc510b"
    if not d["reach"][-1]:
        return "Timeout", "#92591a"
    return "Safe & LoS Reached", "#18773b"


def forest(adj, tree, pos):
    """Prefer valid initial tree edges; include replacement links as needed."""
    component = np.arange(len(pos))
    edges = []
    candidates = zip(*np.where(np.triu(adj, 1)))
    for i, j in sorted(candidates, key=lambda pair: (
            not tree[pair], np.linalg.norm(pos[pair[0]] - pos[pair[1]]))):
        if component[i] != component[j]:
            edges.append((i, j))
            component[component == component[i]] = component[j]
    return edges, component


def label_corner(row):
    # Reflections can put goals in the default label area. Keep a shared
    # corner across methods and allow labels over walls, never over goals.
    points = np.vstack([d["pos"].reshape(-1, 2) for d in row]) / row[0]["size"]
    goals = row[0]["goal"] / row[0]["size"]
    corners = [(False, False), (True, False), (False, True), (True, True)]

    def overlap(corner):
        def count(xy, pad):
            xy = np.where(corner, 1 - xy, xy)
            return np.sum((xy[:, 0] < .55 + pad) & (xy[:, 1] > .915 - pad))
        return count(goals, .042) * (len(points) + 1) + count(points, .023)
    return min(corners, key=overlap)


def draw_panel(ax, d, corner):
    size = d["size"]
    marker_scale = min(1., 2.2 / size)
    ax.set(xlim=(0, size), ylim=(0, size), aspect="equal", xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(color="#494d54", linewidth=.75)
    obstacle = dict(fc="#616b7d", ec="#394151", lw=.57)
    for c, wh, valid in zip(d["rect"], d["wh"], d["rect_valid"]):
        if valid:
            ax.add_patch(Rectangle(c-wh/2, *wh, **obstacle))
    for c, r, valid in zip(d["centers"], d["radii"], d["valid"]):
        if valid:
            ax.add_patch(Circle(c, r, **obstacle))
    p, adj = d["pos"], d["adj"].astype(bool)
    tree = d["tree"].astype(bool)
    tree = tree | tree.T
    for path, color in zip(p.transpose(1, 0, 2), COLORS):
        ax.plot(*path.T, color=color, lw=1.23, alpha=.88, solid_capstyle="round")
    ax.scatter(*p[0].T, s=15*marker_scale, c=COLORS, alpha=.48, ec="white", lw=.4, zorder=3)

    # Show lost links at the first actual split, not at the last failed step.
    split = np.flatnonzero(~d["connected"].astype(bool))
    if split.size:
        t = split[0]
        _, comp = forest(adj[t], tree, p[t])
        previous = adj[t-1] if t else tree
        lost = previous & (comp[:, None] != comp[None, :])
        for i, j in zip(*np.where(np.triu(lost, 1))):
            ax.plot(*p[t, [i, j]].T, color="#d61927", lw=1.5,
                    ls=(0, (2.8, 1.4)), zorder=4)
        ax.scatter(*p[t].T, s=23*marker_scale, c=COLORS, ec="#333", alpha=.54, lw=.4, zorder=5)
    elif not d["safe"].all():
        t = np.flatnonzero(~d["safe"].astype(bool))[0]
        ax.scatter(*p[t].T, s=23*marker_scale, c=COLORS, ec="#333", alpha=.54, lw=.4, zorder=5)

    edges, _ = forest(adj[-1], tree, p[-1])
    for i, j in edges:
        ax.plot(*p[-1, [i, j]].T, color="#069667", lw=1.45, zorder=5)
    ax.scatter(*d["goal"].T, c=COLORS, marker="*", s=85*marker_scale, ec="black", lw=.57, zorder=6)
    ax.scatter(*p[-1].T, c=COLORS, s=23*marker_scale, ec="black", lw=.57, zorder=7)
    text, bg = outcome(d)
    right, lower = corner
    ax.text(.977 if right else .023, .022 if lower else .978, text,
            transform=ax.transAxes, va="bottom" if lower else "top",
            ha="right" if right else "left", color="white",
            fontsize=7.45, bbox=dict(boxstyle="round,pad=.12", fc=bg, ec="none"),
            zorder=8)


def render(rows, target):
    side, gap, left, top, margin = 1.72, .044, .225, .205, .026
    width = left + 4*side + 3*gap + margin
    height = top + len(rows)*side + (len(rows)-1)*gap + margin
    fig = plt.figure(figsize=(width, height))
    for r, (scene, data) in enumerate(rows.items()):
        bottom = height - top - (r+1)*side - r*gap
        corner = label_corner(data)
        fig.text(.103/width, (bottom + side/2)/height,
                 rf"{SCENES[scene]} ($N=4$)", rotation=90,
                 fontsize=8.35, ha="center", va="center")
        for c, (title, d) in enumerate(zip(METHODS.values(), data)):
            x = left + c*(side+gap)
            if not r:
                fig.text((x + side/2)/width, 1-.099/height, title,
                         ha="center", va="center", fontsize=9.4)
            ax = fig.add_axes([x/width, bottom/height, side/width, side/height])
            draw_panel(ax, d, corner)
    fig.savefig(target.with_suffix(".pdf"))
    fig.savefig(target.with_suffix(".png"), dpi=480)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--aisle-example", type=int, help="Optional extra illustrated trial, zero-based")
    parser.add_argument("--indices", nargs=3, type=int, default=(0, 0, 0),
                        metavar=("DENSE", "SWITCHBACK", "INSPECTION"))
    args = parser.parse_args()
    if min(args.indices) < 0:
        parser.error("Episode indices must be nonnegative.")
    plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "path.simplify": False})
    rows = {}
    for scene, index in zip(SCENES, args.indices):
        rows[scene] = load_row(args.results_dir, scene, index)
        print(f"{scene}[{index}]:", " | ".join(outcome(d)[0] for d in rows[scene]))
    render(rows, args.results_dir / "figure4")
    for scene, data in rows.items():
        render({scene: data}, args.results_dir / f"figure4_{scene}")
    if args.aisle_example is not None:
        extra = load_row(args.results_dir, "Switchback", args.aisle_example)
        print(f"Switchback[{args.aisle_example}]:", " | ".join(outcome(d)[0] for d in extra))
        render({"Switchback": extra}, args.results_dir / "aisle_example")


if __name__ == "__main__":
    main()
