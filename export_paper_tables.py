"""Aggregate evaluation JSONs and export Paper Table I, Table II, and Scale-Up tables.

Outputs written to results/paper_tables/ (by default):
  - paper_tables_summary.md  (live Markdown dashboard + all 3 tables)
  - table1_main.tex          (IEEE booktabs LaTeX for Paper Table I)
  - table2_ablation.tex      (IEEE booktabs LaTeX for Paper Table II)
  - table3_scaleup.tex       (IEEE booktabs LaTeX for Zero-Shot Scale-Up N=4..128)
  - all_metrics.csv          (flat CSV of every evaluated seed & scenario)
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
    ("vanilla_dgppo", "Vanilla DGPPO [7]", r"Vanilla DGPPO \cite{zhang2025dgppo}"),
    ("gnn_ppo_penalty", "GNN-PPO-Penalty [2]", r"GNN-PPO-Penalty \cite{choi2026safe}"),
    ("mappo_lagrangian", "MAPPO-Lagrangian [2]", r"MAPPO-Lagrangian \cite{choi2026safe}"),
    ("reactive_cbf_qp", "Reactive LoS-CBF-QP [8]", r"Reactive LoS-CBF-QP \cite{sa2026graph}"),
    ("los_dgppo", "LOS-DGPPO (ours)", r"\textbf{LOS-DGPPO (ours)}"),
]

TABLE2_SCENARIOS = [
    ("LCorridor", "Nonconvex L-Corridor"),
    ("RandomClutter", "Random Clutter"),
]

TABLE2_VARIANTS = [
    ("los_dgppo", "LOS-DGPPO (full)", r"\textbf{LOS-DGPPO (full)}"),
    ("w_o_los_dgcbf", "w/o LoS-DGCBF (h^(3:4))", r"w/o LoS-DGCBF ($h_i^{(3:4)}$)"),
    ("w_o_los_cost", "w/o Cooperative Cost l_LoS", r"w/o Cooperative Cost $l_{\mathrm{LoS}}$"),
    ("w_o_occlusion_head", "w/o Occlusion Head h^(4) (Range-Only)", r"w/o Occlusion Head $h_i^{(4)}$ (Range-Only)"),
    ("w_o_role_cutoff", "w/o Role Cutoff & Occluder Edge", r"w/o Role Cutoff \& Occluder Edge"),
]

SCALEUP_SIZES = [4, 16, 32, 64, 128]

METRICS_SPEC = [
    ("safety_pct", "Safety (%)", True, 1),
    ("los_pct", "LoS (%)", True, 1),
    ("safe_los_reach_pct", "Safe-LoS Reach (%)", True, 1),
    ("task_cost", "Task Cost", False, 2),
]


def load_eval_records(eval_dir: Path) -> list[dict]:
    """Load all evaluation JSON records from results/eval_json/."""
    records = []
    if not eval_dir.exists():
        return records

    for path in sorted(eval_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue

        # Filename convention: {scenario}__{variant}__n{N}__s{seed}.json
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
    s = f"{mean:.{decimals}f} ± {std:.{decimals}f}" if n >= 2 else f"{mean:.{decimals}f} *(n=1)*"
    return f"**{s}**" if bold else s


def _fmt_tex(st: Optional[tuple[float, float, int]], decimals: int, bold: bool = False) -> str:
    if st is None:
        return "--"
    mean, std, n = st
    s = f"{mean:.{decimals}f} $\\pm$ {std:.{decimals}f}" if n >= 2 else f"{mean:.{decimals}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _best_row_indices(row_stats: list[dict[str, Optional[tuple[float, float, int]]]]) -> dict[str, set[int]]:
    """Determine best row index(es) per metric column for bolding."""
    best: dict[str, set[int]] = {}
    for m_key, _, higher_better, _ in METRICS_SPEC:
        present = [(idx, rs[m_key][0]) for idx, rs in enumerate(row_stats) if rs.get(m_key) is not None]
        if len(present) < 2:
            best[m_key] = set()
            continue
        target = max(v for _, v in present) if higher_better else min(v for _, v in present)
        best[m_key] = {idx for idx, v in present if abs(v - target) <= 1e-6}
    return best


def _collect_scenario_rows(records: list[dict], scenario: str,
                           row_defs: list[tuple[str, str, str]], num_agents: int = 4):
    rows = []
    for var_key, md_label, tex_label in row_defs:
        matched = [
            r for r in records
            if r["scenario_key"] == scenario and r["variant_key"] == var_key and r["num_agents"] == num_agents
        ]
        # Deduplicate by seed (keep latest)
        by_seed = {r["seed"]: r for r in matched}
        recs = [by_seed[s] for s in sorted(by_seed)]
        st_map = {}
        for m_key, _, _, _ in METRICS_SPEC:
            vals = [float(r[m_key]) for r in recs if m_key in r]
            st_map[m_key] = _stats(vals)
        rows.append(dict(
            var_key=var_key,
            md_label=md_label,
            tex_label=tex_label,
            n_seeds=len(recs),
            stats=st_map,
        ))
    return rows


def _collect_macro_average_rows(records: list[dict], scenarios: list[tuple[str, str]],
                                row_defs: list[tuple[str, str, str]], num_agents: int = 4):
    """Macro-average across scenarios per seed (only seeds present across all listed scenarios,
    falling back to pooling scenario means if partial)."""
    rows = []
    sc_keys = [s for s, _ in scenarios]
    for var_key, md_label, tex_label in row_defs:
        by_sc_seed: dict[str, dict[int, dict]] = {s: {} for s in sc_keys}
        all_seeds = set()
        for r in records:
            if r["scenario_key"] in by_sc_seed and r["variant_key"] == var_key and r["num_agents"] == num_agents:
                by_sc_seed[r["scenario_key"]][r["seed"]] = r
                all_seeds.add(r["seed"])

        complete_seeds = sorted(s for s in all_seeds if all(s in by_sc_seed[sc] for sc in sc_keys))
        st_map = {}
        for m_key, _, _, _ in METRICS_SPEC:
            if complete_seeds:
                seed_means = [
                    float(np.mean([float(by_sc_seed[sc][s][m_key]) for sc in sc_keys]))
                    for s in complete_seeds
                ]
                st_map[m_key] = _stats(seed_means)
            else:
                st_map[m_key] = None
        rows.append(dict(
            var_key=var_key,
            md_label=md_label,
            tex_label=tex_label,
            n_seeds=len(complete_seeds),
            stats=st_map,
        ))
    return rows


def _render_md_block(title: str, rows: list[dict]) -> list[str]:
    best = _best_row_indices([r["stats"] for r in rows])
    lines = [
        f"### {title}",
        "",
        "| Method / Variant | Seeds | Safety (%) ↑ | LoS (%) ↑ | Safe-LoS Reach (%) ↑ | Task Cost ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for idx, r in enumerate(rows):
        cells = [
            _fmt_md(r["stats"][m_key], dec, bold=(idx in best[m_key]))
            for m_key, _, _, dec in METRICS_SPEC
        ]
        lines.append(f"| {r['md_label']} | {r['n_seeds']} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _render_tex_table(caption: str, label: str, first_col_header: str,
                      sections: list[tuple[str, list[dict]]]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        f"{first_col_header} & Safety (\\%) $\\uparrow$ & LoS (\\%) $\\uparrow$ & Safe-LoS Reach (\\%) $\\uparrow$ & Task Cost $\\downarrow$ \\\\",
        r"\midrule",
    ]
    for sec_idx, (sec_title, rows) in enumerate(sections):
        if sec_title:
            lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{sec_title}}}}} \\\\")
        best = _best_row_indices([r["stats"] for r in rows])
        for idx, r in enumerate(rows):
            cells = [
                _fmt_tex(r["stats"][m_key], dec, bold=(idx in best[m_key]))
                for m_key, _, _, dec in METRICS_SPEC
            ]
            lines.append(f"{r['tex_label']} & " + " & ".join(cells) + r" \\")
        if sec_idx < len(sections) - 1:
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ])
    return "\n".join(lines)


def _collect_scaleup_rows(records: list[dict]):
    rows = []
    for n_ag in SCALEUP_SIZES:
        sc_target = "RandomClutter" if n_ag == 4 else "ScaleUp"
        matched = [
            r for r in records
            if r["scenario_key"] == sc_target and r["variant_key"] == "los_dgppo" and r["num_agents"] == n_ag
        ]
        by_seed = {r["seed"]: r for r in matched}
        recs = [by_seed[s] for s in sorted(by_seed)]
        st_map = {}
        for m_key, _, _, _ in METRICS_SPEC:
            vals = [float(r[m_key]) for r in recs if m_key in r]
            st_map[m_key] = _stats(vals)
        for extra_key in ("agent_safety_pct", "los_step_pct", "agent_reach_pct"):
            vals = [float(r[extra_key]) for r in recs if extra_key in r]
            st_map[extra_key] = _stats(vals)
        lat_vals = [float(r["per_robot_inference_ms"]) for r in recs if "per_robot_inference_ms" in r]
        step_lat_vals = [float(r["step_inference_ms"]) for r in recs if "step_inference_ms" in r]
        rows.append(dict(
            num_agents=n_ag,
            scenario=sc_target,
            n_seeds=len(recs),
            stats=st_map,
            per_robot_ms=_stats(lat_vals),
            step_ms=_stats(step_lat_vals),
        ))
    return rows


def export_all(eval_dir: Path = Path("results/eval_json"),
               out_dir: Path = Path("results/paper_tables")) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_eval_records(eval_dir)

    # 1. Flat CSV export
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

    # 2. Table I (per-scenario + macro-average)
    t1_sections = []
    for sc_key, sc_title in TABLE1_SCENARIOS:
        t1_sections.append((f"Scenario: {sc_title} ($N=4$)", _collect_scenario_rows(records, sc_key, TABLE1_METHODS, 4)))
    t1_macro = _collect_macro_average_rows(records, TABLE1_SCENARIOS, TABLE1_METHODS, 4)
    t1_sections_with_avg = t1_sections + [("Macro-Average Across All Three Scenarios", t1_macro)]

    t1_tex = _render_tex_table(
        caption="Main Comparative Results Across Cluttered LiDAR-LoS Scenarios (Mean $\\pm$ Std Over Five Seeds).",
        label="tab:main_comparison",
        first_col_header="Method",
        sections=t1_sections_with_avg,
    )
    t1_path = out_dir / "table1_main.tex"
    t1_path.write_text(t1_tex)

    # 3. Table II (L-Corridor + Random Clutter + macro-average)
    t2_sections = []
    for sc_key, sc_title in TABLE2_SCENARIOS:
        t2_sections.append((f"Benchmark: {sc_title} ($N=4$)", _collect_scenario_rows(records, sc_key, TABLE2_VARIANTS, 4)))
    t2_macro = _collect_macro_average_rows(records, TABLE2_SCENARIOS, TABLE2_VARIANTS, 4)
    t2_sections_with_avg = t2_sections + [("Macro-Average (L-Corridor \\& Random Clutter)", t2_macro)]

    t2_tex = _render_tex_table(
        caption="Ablation Study on the Nonconvex L-Corridor and Random Clutter Benchmarks (Mean $\\pm$ Std Over Five Seeds).",
        label="tab:ablation",
        first_col_header="Variant",
        sections=t2_sections_with_avg,
    )
    t2_path = out_dir / "table2_ablation.tex"
    t2_path.write_text(t2_tex)

    # 4. Table III: Zero-Shot Scale-Up (N = 4 -> 16, 32, 64, 128)
    scale_rows = _collect_scaleup_rows(records)
    t3_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Zero-Shot Team-Size Scale-Up of LOS-DGPPO Trained Only on $N=4$ Robots.}",
        r"\label{tab:scaleup}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Team Size $N$ & Agent Safety (\%) $\uparrow$ & Step LoS (\%) $\uparrow$ & Agent Reach (\%) $\uparrow$ & Team Safety (\%) $\uparrow$ & All-Time LoS (\%) $\uparrow$ & Task Cost $\downarrow$ & Time/Robot (ms) \\",
        r"\midrule",
    ]
    for sr in scale_rows:
        tag = f"$N={sr['num_agents']}$" + (" (train)" if sr["num_agents"] == 4 else " (zero-shot)")
        ag_s = _fmt_tex(sr["stats"].get("agent_safety_pct"), 1)
        st_l = _fmt_tex(sr["stats"].get("los_step_pct"), 1)
        ag_r = _fmt_tex(sr["stats"].get("agent_reach_pct"), 1)
        tm_s = _fmt_tex(sr["stats"]["safety_pct"], 1)
        tm_l = _fmt_tex(sr["stats"]["los_pct"], 1)
        tc = _fmt_tex(sr["stats"]["task_cost"], 2)
        lat_str = _fmt_tex(sr["per_robot_ms"], 3)
        t3_lines.append(f"{tag} & {ag_s} & {st_l} & {ag_r} & {tm_s} & {tm_l} & {tc} & {lat_str} \\\\")
    t3_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    t3_path = out_dir / "table3_scaleup.tex"
    t3_path.write_text("\n".join(t3_lines))

    # 5. Live Markdown summary
    md_lines = [
        "# LOS-DGPPO Paper Experimental Results (Auto-Generated)",
        "",
        f"- Total evaluated JSON records: **{len(records)}**",
        f"- LaTeX Table I: `{t1_path}`",
        f"- LaTeX Table II: `{t2_path}`",
        f"- LaTeX Scale-Up Table: `{t3_path}`",
        f"- Raw CSV: `{csv_path}`",
        "",
        "---",
        "",
        "## Table I — Main Comparative Results",
        "",
    ]
    for title, rows in t1_sections_with_avg:
        md_lines.extend(_render_md_block(title, rows))

    md_lines.extend([
        "---",
        "",
        "## Table II — Ablation Study",
        "",
    ])
    for title, rows in t2_sections_with_avg:
        md_lines.extend(_render_md_block(title, rows))

    md_lines.extend([
        "---",
        "",
        "## Zero-Shot Scale-Up (`N = 4 -> 16, 32, 64, 128`)",
        "",
        "| Team Size | Seeds | Agent Safety (%) ↑ | Step LoS (%) ↑ | Agent Reach (%) ↑ | Team Safety (%) ↑ | All-Time LoS (%) ↑ | Task Cost ↓ | Time / Robot (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sr in scale_rows:
        tag = f"N = {sr['num_agents']}" + (" (train)" if sr["num_agents"] == 4 else " (zero-shot)")
        ag_s = _fmt_md(sr["stats"].get("agent_safety_pct"), 1)
        st_l = _fmt_md(sr["stats"].get("los_step_pct"), 1)
        ag_r = _fmt_md(sr["stats"].get("agent_reach_pct"), 1)
        tm_s = _fmt_md(sr["stats"]["safety_pct"], 1)
        tm_l = _fmt_md(sr["stats"]["los_pct"], 1)
        tc = _fmt_md(sr["stats"]["task_cost"], 2)
        lat_md = _fmt_md(sr["per_robot_ms"], 3)
        md_lines.append(f"| {tag} | {sr['n_seeds']} | {ag_s} | {st_l} | {ag_r} | {tm_s} | {tm_l} | {tc} | {lat_md} |")
    md_lines.append("")

    md_path = out_dir / "paper_tables_summary.md"
    md_path.write_text("\n".join(md_lines))

    return dict(
        markdown=md_path,
        table1_tex=t1_path,
        table2_tex=t2_path,
        table3_tex=t3_path,
        csv=csv_path,
    )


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
