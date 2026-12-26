"""Aggregate evaluation JSONs and export focused Paper Tables I, II, and III.

Restructured into three single-focus experimental tables:
  - Table I   (table1_main.tex):     Side-by-side main baseline comparison across Random Clutter,
                                     Narrow Doorway, and Nonconvex L-Corridor (N=4, 5 rows).
  - Table II  (table2_ablation.tex): Targeted component ablation split by each module's target
                                     physical challenge: Part A (Nonconvex L-Corridor, N=4) and
                                     Part B (Multi-Hop Clutter, N=16 & N=32).
  - Table III (table3_scaleup.tex):  Multi-method Zero-Shot Scale-Up comparison (N = 4 -> 16, 32, 64, 128)
                                     comparing GNN-PPO-Penalty, w/o LoS Buffer Cost, and LoS-DGPPO (ours).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

import numpy as np


TABLE1_SCENARIOS = [
    ("RandomClutter", "Random Clutter"),
    ("NarrowDoorway", "Narrow Doorway"),
    ("LCorridor", "Nonconvex L-Corridor"),
]

TABLE1_METHODS = [
    ("vanilla_dgppo", "Vanilla DGPPO [2]", r"Vanilla DGPPO \cite{zhang2025dgppo}"),
    ("dec_cbf_qp", "DecCBF-QP+LoS", "DecCBF-QP+LoS"),
    ("gnn_ppo_penalty", "GNN-PPO-Penalty [4]", r"GNN-PPO-Penalty \cite{choi2026safe}"),
    ("los_dgppo", "LoS-DGPPO (ours)", r"\textbf{\textsc{LoS-DGPPO} (ours)}"),
]

TABLE2A_VARIANTS = [
    ("los_dgppo", "LoS-DGPPO (full)", r"\textbf{\textsc{LoS-DGPPO} (full)}"),
    ("w_o_los_dgcbf", "w/o LoS-DGCBF (h^(3:4))", r"w/o LoS-DGCBF ($h_i^{(3:4)}$)"),
    ("w_o_occlusion_head", "w/o Occlusion Head h^(4) (Range-Only)", r"w/o Occlusion Head $h_i^{(4)}$ (Range-Only)"),
    ("w_o_role_cutoff", "w/o Tree Weighting & Occlusion Edge", r"w/o Tree Weighting \& Occlusion Edge"),
]

TABLE2B_VARIANTS = [
    ("los_dgppo", "LoS-DGPPO (full)", r"\textbf{\textsc{LoS-DGPPO} (full)}"),
    ("w_o_los_cost", "w/o LoS Buffer Cost l_LoS", r"w/o LoS Buffer Cost $l_{\mathrm{LoS}}$"),
    ("w_o_role_cutoff", "w/o Tree Weighting & Occlusion Edge", r"w/o Tree Weighting \& Occlusion Edge"),
]

SCALEUP_SIZES = [4, 16, 32, 64, 128]
SCALEUP_METHODS = [
    ("gnn_ppo_penalty", "GNN-PPO-Penalty [4]", r"GNN-PPO-Penalty \cite{choi2026safe}"),
    ("w_o_los_cost", "w/o LoS Buffer Cost l_LoS", r"w/o LoS Buffer Cost $l_{\mathrm{LoS}}$"),
    ("los_dgppo", "LoS-DGPPO (ours)", r"\textbf{\textsc{LoS-DGPPO} (ours)}"),
]

METRICS_SPEC = [
    ("safety_pct", "Safety (%)", True, 1),
    ("los_pct", "LoS (%)", True, 1),
    ("safe_los_reach_pct", "Safe-LoS Reach (%)", True, 1),
    ("task_cost", "Task Cost", False, 2),
]


def load_eval_records(eval_dir: Path) -> list[dict]:
    records = []
    if not eval_dir.exists():
        return records
    for path in sorted(eval_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        parts = path.stem.split("__")
        if len(parts) == 4 and parts[2].startswith("n") and parts[3].startswith("s"):
            sc, var = parts[0], parts[1]
            n_ag = int(parts[2][1:])
            seed = int(parts[3][1:])
        else:
            sc = data.get("scenario", "Unknown")
            var = data.get("variant", "unknown")
            n_ag = int(data.get("num_agents", 4))
            seed = int(data.get("train_seed", 0))
        if var == "dec_cbf_qp" and data.get("variant") != "dec_cbf_qp":
            raise ValueError(f"{path}: expected a DecCBF-QP+LoS evaluation, not a renamed historical result")
        rec = dict(data)
        rec["scenario_key"] = sc
        rec["variant_key"] = var
        rec["num_agents"] = n_ag
        rec["seed"] = seed
        rec["source_file"] = path.name
        records.append(rec)
    return records


def _stats(vals: list[float]) -> Optional[tuple[float, float, int]]:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mean, std, int(arr.size)


def _fmt_md(st: Optional[tuple[float, float, int]], decimals: int, bold: bool = False) -> str:
    if st is None:
        return "–"
    mean, std, n = st
    s = f"{mean:.{decimals}f} ± {std:.{decimals}f}" if n >= 2 else f"{mean:.{decimals}f}"
    return f"**{s}**" if bold else s


def _fmt_tex(st: Optional[tuple[float, float, int]], decimals: int, bold: bool = False) -> str:
    if st is None:
        return "--"
    mean, std, n = st
    s = f"{mean:.{decimals}f} $\\pm$ {std:.{decimals}f}" if n >= 2 else f"{mean:.{decimals}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _get_stats_map(records: list[dict], scenario: str, variant: str, num_agents: int,
                   extra_keys: tuple[str, ...] = ()) -> tuple[int, dict]:
    matched = [
        r for r in records
        if r["scenario_key"] == scenario and r["variant_key"] == variant and r["num_agents"] == num_agents
    ]
    by_seed = {r["seed"]: r for r in matched}
    recs = [by_seed[s] for s in sorted(by_seed)]
    st_map = {}
    all_keys = [m[0] for m in METRICS_SPEC] + list(extra_keys)
    for k in all_keys:
        vals = [float(r[k]) for r in recs if k in r]
        st_map[k] = _stats(vals)
    return len(recs), st_map


def _best_indices(stats_list: list[dict], spec: list[tuple[str, bool]]) -> dict[str, set[int]]:
    best: dict[str, set[int]] = {}
    for m_key, higher_better in spec:
        present = [(idx, rs[m_key][0]) for idx, rs in enumerate(stats_list) if rs.get(m_key) is not None]
        if len(present) < 2:
            best[m_key] = set()
            continue
        target = max(v for _, v in present) if higher_better else min(v for _, v in present)
        best[m_key] = {idx for idx, v in present if abs(v - target) <= 1e-6}
    return best


def export_all(eval_dir: Path = Path("results/eval_json"),
               out_dir: Path = Path("results/paper_tables")) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [r for r in load_eval_records(eval_dir) if r["variant_key"] != "mappo_lagrangian"]

    # 1. Flat CSV
    csv_path = out_dir / "all_metrics.csv"
    csv_fields = [
        "scenario_key", "variant_key", "num_agents", "seed", "episodes",
        "safety_pct", "los_pct", "safe_los_reach_pct", "safe_los_visit_pct",
        "reach_pct", "agent_safety_pct", "los_step_pct", "agent_reach_pct",
        "task_cost", "stage_cost",
        "step_inference_ms", "per_robot_inference_ms", "source_file",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for r in sorted(records, key=lambda x: (x["scenario_key"], x["num_agents"], x["variant_key"], x["seed"])):
            writer.writerow(r)

    # 2. Table I: Compact horizontal 3-scenario main comparison (N=4)
    t1_data = {sc: [] for sc, _ in TABLE1_SCENARIOS}
    for sc, _ in TABLE1_SCENARIOS:
        for var_key, md_lab, tex_lab in TABLE1_METHODS:
            n_s, stm = _get_stats_map(records, sc, var_key, 4)
            t1_data[sc].append(dict(var_key=var_key, md_label=md_lab, tex_label=tex_lab, n_seeds=n_s, stats=stm))
    t1_best = {
        sc: _best_indices([x["stats"] for x in t1_data[sc]], [(k, hb) for k, _, hb, _ in METRICS_SPEC])
        for sc, _ in TABLE1_SCENARIOS
    }

    t1_tex_lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Main Comparative Results Across Three Navigation Scenarios ($N=4$, $256$ Test Episodes per Scenario).}",
        r"\label{tab:results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l cccc cccc cccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{Dense Random Clutter ($N=4$)}} & \multicolumn{4}{c}{\textbf{Narrow Doorway ($N=4$)}} & \multicolumn{4}{c}{\textbf{Nonconvex L-Corridor ($N=4$)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
        r"Method & Safe$\uparrow$ & LoS$\uparrow$ & Reach$_{\mathrm{SL}}\uparrow$ & Cost$\downarrow$ & Safe$\uparrow$ & LoS$\uparrow$ & Reach$_{\mathrm{SL}}\uparrow$ & Cost$\downarrow$ & Safe$\uparrow$ & LoS$\uparrow$ & Reach$_{\mathrm{SL}}\uparrow$ & Cost$\downarrow$ \\",
        r"\midrule",
    ]
    for r_idx, (_, _, tex_lab) in enumerate(TABLE1_METHODS):
        if r_idx == len(TABLE1_METHODS) - 1:
            t1_tex_lines.append(r"\midrule")
        row_cells = []
        for sc, _ in TABLE1_SCENARIOS:
            stm = t1_data[sc][r_idx]["stats"]
            for m_key, _, _, dec in METRICS_SPEC:
                row_cells.append(_fmt_tex(stm[m_key], dec, bold=(r_idx in t1_best[sc][m_key])))
        t1_tex_lines.append(f"{tex_lab} & " + " & ".join(row_cells) + r" \\")
    t1_tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    t1_path = out_dir / "table1_main.tex"
    t1_path.write_text("\n".join(t1_tex_lines))

    # 3. Table II: Targeted Component Ablation (Part A: L-Corridor N=4; Part B: Multi-Hop Clutter N=16 & N=32)
    t2a_rows = []
    for var_key, md_lab, tex_lab in TABLE2A_VARIANTS:
        n_s, stm = _get_stats_map(records, "LCorridor", var_key, 4)
        t2a_rows.append(dict(var_key=var_key, md_label=md_lab, tex_label=tex_lab, n_seeds=n_s, stats=stm))
    t2a_best = _best_indices([x["stats"] for x in t2a_rows], [(k, hb) for k, _, hb, _ in METRICS_SPEC])

    t2b_rows = {16: [], 32: []}
    for n_ag in (16, 32):
        for var_key, md_lab, tex_lab in TABLE2B_VARIANTS:
            n_s, stm = _get_stats_map(records, "ScaleUp", var_key, n_ag, extra_keys=("agent_reach_pct",))
            t2b_rows[n_ag].append(dict(var_key=var_key, md_label=md_lab, tex_label=tex_lab, n_seeds=n_s, stats=stm))
    t2b_spec = [("safety_pct", True), ("los_pct", True), ("safe_los_reach_pct", True), ("agent_reach_pct", True), ("task_cost", False)]
    t2b_best = {n_ag: _best_indices([x["stats"] for x in t2b_rows[n_ag]], t2b_spec) for n_ag in (16, 32)}

    t2_tex_lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Targeted Component Ablation Study Matched to Each Module's Target Geometric or Topological Challenge.}",
        r"\label{tab:ablation}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\multicolumn{5}{@{}l}{\textit{Part A: Nonconvex Visibility \& Barrier Certification (\textbf{L-Corridor}, $N=4$)}} \\",
        r"\midrule",
        r"Variant & Safety (\%) $\uparrow$ & LoS (\%) $\uparrow$ & Safe-LoS Reach (\%) $\uparrow$ & Task Cost $\downarrow$ \\",
        r"\midrule",
    ]
    for idx, r in enumerate(t2a_rows):
        cells = [_fmt_tex(r["stats"][k], dec, bold=(idx in t2a_best[k])) for k, _, _, dec in METRICS_SPEC]
        t2_tex_lines.append(f"{r['tex_label']} & " + " & ".join(cells) + r" \\")
    t2_tex_lines.extend([
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\textit{Part B: Multi-Hop Tree Elasticity \& Neighbor Switching (\textbf{Zero-Shot Clutter}, $N=16 / 32$)}} \\",
        r"\midrule",
        r"Variant ($N=16\;/\;N=32$) & Team Safe $\uparrow$ & All-Time LoS $\uparrow$ & Safe-LoS Reach $\uparrow$ & Agent Reach $\uparrow$ \\",
        r"\midrule",
    ])
    for idx, (var_key, _, tex_lab) in enumerate(TABLE2B_VARIANTS):
        r16, r32 = t2b_rows[16][idx]["stats"], t2b_rows[32][idx]["stats"]
        pairs = []
        for k in ("safety_pct", "los_pct", "safe_los_reach_pct", "agent_reach_pct"):
            s16 = _fmt_tex(r16[k], 1, bold=(idx in t2b_best[16][k]))
            s32 = _fmt_tex(r32[k], 1, bold=(idx in t2b_best[32][k]))
            pairs.append(f"{s16} / {s32}" if (r16[k] is not None or r32[k] is not None) else "--")
        t2_tex_lines.append(f"{tex_lab} & " + " & ".join(pairs) + r" \\")
    t2_tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    t2_path = out_dir / "table2_ablation.tex"
    t2_path.write_text("\n".join(t2_tex_lines))

    # 4. Table III: Multi-method Zero-Shot Scale-Up (N = 4 -> 16, 32, 64, 128)
    t3_tex_lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Zero-Shot Team-Size Generalization From $N=4$ Training to $N\in\{16,32,64,128\}$ Robots ($\Delta(\mathcal{T})\leq 3$).}",
        r"\label{tab:scaleup}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}ll cccccccc@{}}",
        r"\toprule",
        r"Team Size & Method & Agent Safety (\%) $\uparrow$ & Step LoS (\%) $\uparrow$ & Agent Reach (\%) $\uparrow$ & Team Safety (\%) $\uparrow$ & All-Time LoS (\%) $\uparrow$ & Safe-LoS Reach (\%) $\uparrow$ & Task Cost $\downarrow$ & Time/Robot (ms) $\downarrow$ \\",
        r"\midrule",
    ]
    md_t3_rows = []
    for n_idx, n_ag in enumerate(SCALEUP_SIZES):
        sc_target = "RandomClutter" if n_ag == 4 else "ScaleUp"
        sz_rows = []
        for var_key, md_lab, tex_lab in SCALEUP_METHODS:
            n_s, stm = _get_stats_map(
                records, sc_target, var_key, n_ag,
                extra_keys=("agent_safety_pct", "los_step_pct", "agent_reach_pct", "per_robot_inference_ms"),
            )
            sz_rows.append(dict(var_key=var_key, md_label=md_lab, tex_label=tex_lab, n_seeds=n_s, stats=stm))
        sz_best = _best_indices(
            [x["stats"] for x in sz_rows],
            [("agent_safety_pct", True), ("los_step_pct", True), ("agent_reach_pct", True),
             ("safety_pct", True), ("los_pct", True), ("safe_los_reach_pct", True), ("task_cost", False)],
        )
        for m_idx, sr in enumerate(sz_rows):
            tag_tex = (f"$N={n_ag}$" + (" (train)" if n_ag == 4 else "")) if m_idx == 0 else ""
            tag_md = f"N = {n_ag}" + (" (train)" if n_ag == 4 else " (zero-shot)")
            st = sr["stats"]
            c_tex = [
                _fmt_tex(st["agent_safety_pct"], 1, bold=(m_idx in sz_best["agent_safety_pct"])),
                _fmt_tex(st["los_step_pct"], 1, bold=(m_idx in sz_best["los_step_pct"])),
                _fmt_tex(st["agent_reach_pct"], 1, bold=(m_idx in sz_best["agent_reach_pct"])),
                _fmt_tex(st["safety_pct"], 1, bold=(m_idx in sz_best["safety_pct"])),
                _fmt_tex(st["los_pct"], 1, bold=(m_idx in sz_best["los_pct"])),
                _fmt_tex(st["safe_los_reach_pct"], 1, bold=(m_idx in sz_best["safe_los_reach_pct"])),
                _fmt_tex(st["task_cost"], 2, bold=(m_idx in sz_best["task_cost"])),
                _fmt_tex(st["per_robot_inference_ms"], 3),
            ]
            t3_tex_lines.append(f"{tag_tex} & {sr['tex_label']} & " + " & ".join(c_tex) + r" \\")
            c_md = [
                _fmt_md(st["agent_safety_pct"], 1, bold=(m_idx in sz_best["agent_safety_pct"])),
                _fmt_md(st["los_step_pct"], 1, bold=(m_idx in sz_best["los_step_pct"])),
                _fmt_md(st["agent_reach_pct"], 1, bold=(m_idx in sz_best["agent_reach_pct"])),
                _fmt_md(st["safety_pct"], 1, bold=(m_idx in sz_best["safety_pct"])),
                _fmt_md(st["los_pct"], 1, bold=(m_idx in sz_best["los_pct"])),
                _fmt_md(st["safe_los_reach_pct"], 1, bold=(m_idx in sz_best["safe_los_reach_pct"])),
                _fmt_md(st["task_cost"], 2, bold=(m_idx in sz_best["task_cost"])),
                _fmt_md(st["per_robot_inference_ms"], 3),
            ]
            md_t3_rows.append(f"| {tag_md} | {sr['md_label']} | " + " | ".join(c_md) + " |")
        if n_idx < len(SCALEUP_SIZES) - 1:
            t3_tex_lines.append(r"\midrule")
    t3_tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    t3_path = out_dir / "table3_scaleup.tex"
    t3_path.write_text("\n".join(t3_tex_lines))

    # 5. Focused Live Markdown Dashboard
    md_lines = [
        "# LoS-DGPPO Paper Experimental Results (Focused 3-Table Layout)",
        "",
        f"- Total evaluated JSON records: **{len(records)}**",
        f"- LaTeX Table I (Main Comparison): `{t1_path}`",
        f"- LaTeX Table II (Targeted Ablation): `{t2_path}`",
        f"- LaTeX Table III (Zero-Shot Scale-Up Comparison): `{t3_path}`",
        f"- Raw CSV: `{csv_path}`",
        "",
        "---",
        "",
        "## Table I — Main Baseline Comparison Across Three Scenarios ($N=4$)",
        "",
        "| Method | RC Safe ↑ | RC LoS ↑ | RC Safe-LoS Reach ↑ | RC Cost ↓ | ND Safe ↑ | ND LoS ↑ | ND Safe-LoS Reach ↑ | ND Cost ↓ | LC Safe ↑ | LC LoS ↑ | LC Safe-LoS Reach ↑ | LC Cost ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r_idx, (_, md_lab, _) in enumerate(TABLE1_METHODS):
        cells = []
        for sc, _ in TABLE1_SCENARIOS:
            stm = t1_data[sc][r_idx]["stats"]
            for m_key, _, _, dec in METRICS_SPEC:
                cells.append(_fmt_md(stm[m_key], dec, bold=(r_idx in t1_best[sc][m_key])))
        md_lines.append(f"| {md_lab} | " + " | ".join(cells) + " |")

    md_lines.extend([
        "",
        "---",
        "",
        "## Table II — Targeted Component Ablation Study",
        "",
        "### Part A: Nonconvex Visibility & Barrier Certification (`Nonconvex L-Corridor`, $N=4$)",
        "",
        "| Variant | Safety (%) ↑ | LoS (%) ↑ | Safe-LoS Reach (%) ↑ | Task Cost ↓ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for idx, r in enumerate(t2a_rows):
        cells = [_fmt_md(r["stats"][k], dec, bold=(idx in t2a_best[k])) for k, _, _, dec in METRICS_SPEC]
        md_lines.append(f"| {r['md_label']} | " + " | ".join(cells) + " |")

    md_lines.extend([
        "",
        "### Part B: Multi-Hop Tree Elasticity & Dynamic Neighbor Switching (`Zero-Shot Clutter`, $N=16$ / $N=32$)",
        "",
        "| Variant | N=16 Team Safe ↑ | N=16 LoS ↑ | N=16 Safe-LoS Reach ↑ | N=16 Agent Reach ↑ | N=32 Safe-LoS Reach ↑ | N=32 Agent Reach ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for idx, (_, md_lab, _) in enumerate(TABLE2B_VARIANTS):
        r16, r32 = t2b_rows[16][idx]["stats"], t2b_rows[32][idx]["stats"]
        md_lines.append(
            f"| {md_lab} | "
            f"{_fmt_md(r16['safety_pct'], 1, bold=(idx in t2b_best[16]['safety_pct']))} | "
            f"{_fmt_md(r16['los_pct'], 1, bold=(idx in t2b_best[16]['los_pct']))} | "
            f"{_fmt_md(r16['safe_los_reach_pct'], 1, bold=(idx in t2b_best[16]['safe_los_reach_pct']))} | "
            f"{_fmt_md(r16['agent_reach_pct'], 1, bold=(idx in t2b_best[16]['agent_reach_pct']))} | "
            f"{_fmt_md(r32['safe_los_reach_pct'], 1, bold=(idx in t2b_best[32]['safe_los_reach_pct']))} | "
            f"{_fmt_md(r32['agent_reach_pct'], 1, bold=(idx in t2b_best[32]['agent_reach_pct']))} |"
        )

    md_lines.extend([
        "",
        "---",
        "",
        "## Table III — Zero-Shot Team-Size Generalization Comparison (`N = 4 -> 16, 32, 64, 128`)",
        "",
        "| Team Size | Method | Agent Safety (%) ↑ | Step LoS (%) ↑ | Agent Reach (%) ↑ | Team Safety (%) ↑ | All-Time LoS (%) ↑ | Safe-LoS Reach (%) ↑ | Task Cost ↓ | Time / Robot (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    md_lines.extend(md_t3_rows)
    md_lines.append("")

    md_path = out_dir / "paper_tables_summary.md"
    md_path.write_text("\n".join(md_lines))
    return dict(markdown=md_path, table1_tex=t1_path, table2_tex=t2_path, table3_tex=t3_path, csv=csv_path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", type=Path, default=Path("results/eval_json"))
    p.add_argument("--out-dir", type=Path, default=Path("results/paper_tables"))
    args = p.parse_args()
    paths = export_all(args.eval_dir, args.out_dir)
    for k, v in paths.items():
        print(f"[export] {k}: {v}")


if __name__ == "__main__":
    main()
