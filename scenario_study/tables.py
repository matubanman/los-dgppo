"""Validate a formal scenario_study.run output and write table.md, table.tex and table.csv."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from .tree_metrics import tree_intact
else:
    from tree_metrics import tree_intact


CASES = {
    "DenseClutter": ("Dense clutter", "密集随机障碍物"),
    "Switchback": ("Six-turn aisle", "连续六弯通道"),
    "Inspection": ("Distributed inspection", "分散巡检"),
}
OURS = "los_dgppo"
METHODS = {
    "vanilla_dgppo": "Vanilla DGPPO",
    "dec_cbf_qp": "DecCBF-QP+LoS",
    "gnn_ppo_penalty": "GNN-PPO-Penalty",
    OURS: "LoS-DGPPO",
}
SCENE_KEYS = ("goal", "tree", "size", "centers", "radii", "valid", "rect", "wh",
              "rect_valid", "level")


def read_run(folder):
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    n = protocol["n"]
    # Preserve the original run manifest when reporting a subset of its methods.
    if (protocol["pilot"] is not False or n <= 0 or sorted(protocol["cases"]) != sorted(CASES)
            or not set(METHODS).issubset(protocol["methods"])):
        raise ValueError("Expected a complete, non-pilot run with three cases and four methods")
    rows = {}
    with (folder / "results.csv").open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row["method"] not in METHODS and row["method"] in protocol["methods"]:
                continue
            key = (row["case"], row["method"])
            if key in rows:
                raise ValueError(f"Duplicate results.csv entry: {key}")
            rows[key] = row
    expected = {(case, method) for case in CASES for method in METHODS}
    if rows.keys() != expected:
        raise ValueError(f"Missing or unexpected results.csv entries: {rows.keys() ^ expected}")

    results = {}
    for case in CASES:
        steps = protocol[case]["steps"]
        if steps <= 0 or len({rows[case, m]["variant"] for m in METHODS}) != 1:
            raise ValueError(f"{case}: inconsistent protocol or variants")
        reference = None
        for method in METHODS:
            path = folder / f"{case}__{method}.npz"
            with np.load(path, allow_pickle=False) as data:
                pos = data["pos"]
                scene = {k: data[k] for k in SCENE_KEYS}
                scene["start"] = pos[:, 0].copy()
                for key, value in scene.items():
                    if (key != "size" and len(value) != n) or not np.isfinite(value).all():
                        raise ValueError(f"{path.name}: invalid {key}")
                    if reference is not None and not np.array_equal(reference[key], value):
                        raise ValueError(f"{path.name}: unpaired {key} or episode order")
                if reference is None:
                    reference = scene
                stats, joint = recompute(data, pos, n, steps, path.name)
            row = rows[case, method]
            for key, value in stats.items():
                if key in ("tree", "tree_joint", "tree_steps") and key not in row:
                    # Historical CSVs lack tree metrics. Derive them from the saved rollout.
                    continue
                # CSV contains NumPy's decimal representation of the float32 mean.
                match = (math.isclose(float(row[key]), value, rel_tol=1e-7, abs_tol=1e-8)
                         if key == "cost" else int(row[key]) == value)
                if not match:
                    raise ValueError(f"{path.name}: {key}={value}, results.csv has {row[key]}")
            results[case, method] = dict(stats, episodes=joint, variant=row["variant"])
    return protocol, results


def recompute(data, pos, n, steps, name):
    safe, connected, reach = (data[k] for k in ("safe", "connected", "reach"))
    cost, adj = data["cost"], data["adj"]
    if (pos.shape != (n, steps, 4, 2) or cost.shape != (n, steps)
            or adj.shape != (n, steps, 4, 4) or adj.dtype != bool
            or any(a.shape != (n, steps) or a.dtype != bool for a in (safe, connected, reach))
            or not np.isfinite(pos).all() or not np.isfinite(cost).all()):
        raise ValueError(f"{name}: invalid rollout shape, type or nonfinite values")
    # With self-loops every connected pair of four vertices has a walk of length three.
    closure = np.linalg.matrix_power(adj | np.eye(4, dtype=bool), 3)
    if not np.array_equal(closure.all((-1, -2)), connected):
        raise ValueError(f"{name}: adjacency and connectivity disagree")
    s, l, r = safe.all(1), connected.all(1), reach[:, -1]
    intact = tree_intact(data["tree"], adj)
    tree = intact.all(1)
    joint = s & tree & r
    wall = ((pos < .05) | (pos > float(data["size"]) - .05)).any((1, 2, 3))
    stats = dict(n=n, safe=int(s.sum()), los=int(l.sum()), reach=int(r.sum()),
                 tree=int(tree.sum()), tree_joint=int(joint.sum()), tree_steps=int(intact.sum()),
                 joint=int((s & l & r).sum()), cost=float(cost.sum(1).mean()), wall_contact=int(wall.sum()))
    return stats, joint


def paired(results):
    for case in CASES:
        ours = results[case, OURS]["episodes"]
        best = max(results[case, m]["tree_joint"] for m in METHODS if m != OURS)
        for m in METHODS:
            if m == OURS or results[case, m]["tree_joint"] != best:
                continue
            other = results[case, m]["episodes"]
            b, c = int((ours & ~other).sum()), int((~ours & other).sum())
            # Two-sided exact McNemar test, conditional on the discordant pairs.
            tail = sum(math.comb(b + c, i) for i in range(min(b, c) + 1))
            p = min(1., 2 * tail / (1 << (b + c)))
            yield case, m, b, c, 100 * (b - c) / len(ours), p


def cells(results, case, method, bold):
    row = results[case, method]
    values = [f"{100 * row[k] / row['n']:.1f}" for k in ("safe", "tree", "tree_joint")]
    values.append(f"{row['cost']:.2f}")
    for key, index, optimum in (("tree_joint", 2, max), ("cost", 3, min)):
        if row[key] == optimum(results[case, m][key] for m in METHODS):
            values[index] = bold % values[index]
    return values


def markdown(protocol, results):
    lines = ["# 四机器人三场景导航结果", "",
             f"每个场景使用相同的 {protocol['n']} 组配对回合，测试种子为 {protocol['seed']}。"
             "安全和固定树保持均要求全程满足。任一初始树边失效即判定未保持固定树。联合成功还要求最后一次采样时全员到达目标。"
             "任务成本为各回合累计成本的均值。粗体表示场景内最高联合成功率和最低任务成本。", "",
             "| 场景 | 方法 | 安全率 (%) | 固定树保持率 (%) | 联合成功率 (%) | 任务成本 |",
             "| :-- | :-- | --: | --: | --: | --: |"]
    for case, (_, title) in CASES.items():
        for method in METHODS:
            vals = cells(results, case, method, "**%s**")
            lines.append("| " + " | ".join([title, METHODS[method], *vals]) + " |")
    lines += ["", "## 联合成功率的配对诊断", "",
              "各场景选取联合成功率最高的基线，并列时全部列出。差值为 LoS-DGPPO 减去基线。"
              "双侧精确 McNemar 检验的 p 值未校正多重比较或基线选择，仅供诊断。", "",
              "| 场景 | 基线 | 仅 LoS-DGPPO 成功 | 仅基线成功 | 差值（百分点） | p 值 |",
              "| :-- | :-- | --: | --: | --: | --: |"]
    for case, m, b, c, diff, p in paired(results):
        lines.append(f"| {CASES[case][1]} | {METHODS[m]} | {b} | {c} | {diff:+.2f} | {p:.4g} |")
    return "\n".join(lines) + "\n"


def latex(protocol, results):
    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Four-Robot Navigation in Three Environments "
             rf"({protocol['n']} Episodes per Environment; Rates in Percent)}}",
             r"\label{tab:results}", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{12}{r}@{}}", r"\toprule",
             "".join(rf"& \multicolumn{{4}}{{c}}{{{en}}} " for en, _ in CASES.values()) + r"\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
             "Method" + r" & Safe & Tree & Joint & Cost" * 3 + r" \\",
             r"\midrule"]
    for m, name in METHODS.items():
        if m == OURS:
            lines.append(r"\midrule")
        values = [v for case in CASES for v in cells(results, case, m, r"\textbf{%s}")]
        lines.append(" & ".join([name, *values]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
              r"\begin{minipage}{\textwidth}\scriptsize",
              r"Tree requires all initial tree edges at every sample. Joint requires safety, tree preservation, and final team arrival. "
              r"Bold entries indicate the highest joint success rate and lowest mean task cost "
              r"in each environment. Paired comparisons with the best baseline by joint success "
              r"rate (LoS-DGPPO only / baseline only, difference in percentage points, "
              r"two-sided exact McNemar $p$, unadjusted; exploratory):"]
    notes = []
    for case, m, b, c, diff, p in paired(results):
        pval = f"{p:.4g}"
        if "e" in pval:
            mantissa, exp = pval.split("e")
            pval = rf"{mantissa}\times 10^{{{int(exp)}}}"
        notes.append(r"%s vs.\ %s (%d/%d, $%+.2f$, $%s$)" %
                     (CASES[case][0], METHODS[m], b, c, diff, pval))
    lines += ["; ".join(notes) + ".", r"\end{minipage}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    folder = parser.parse_args().results_dir
    protocol, results = read_run(folder)
    (folder / "table.md").write_text(markdown(protocol, results), encoding="utf-8")
    (folder / "table.tex").write_text(latex(protocol, results), encoding="utf-8")
    with (folder / "table.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["case", "variant", "method", "n", "safe_pct", "tree_pct", "reach_pct",
                         "tree_joint_pct", "global_los_pct", "global_joint_pct", "mean_task_cost", "wall_contact_pct"])
        for (case, m), row in results.items():
            rates = [100 * row[k] / row["n"] for k in ("safe", "tree", "reach", "tree_joint", "los", "joint")]
            writer.writerow([case, row["variant"], METHODS[m], row["n"], *rates,
                             row["cost"], 100 * row["wall_contact"] / row["n"]])
    print(f"Validated {len(results)} runs; wrote {folder}/table.{{md,tex,csv}}")


if __name__ == "__main__":
    main()
