"""Automated Batch Experiment Runner for LOS-DGPPO Paper Section V (Tables I, II & Scale-Up).

Features:
  1. Seed-First Wave Ordering: completes seed 0 across ALL requested tables first (so every
     cell in Table I, Table II, and Scale-Up is populated as early as possible), then waves
     seed 1, seed 2, seed 3, seed 4 to refine Mean +/- Std.
  2. Automatic Resume / Checkpoint Reuse: skips any training run whose final & best checkpoints
     already exist (including existing runs/RandomClutter/los_dgppo_n4_s0) and skips any
     evaluation JSON already computed unless --force-train / --force-eval is given.
  3. Isolated Subprocesses: spawns each train.py / evaluate.py job in a fresh Python process so
     XLA compilation caches and GPU VRAM are 100% released between jobs.
  4. Live Paper Tables: regenerates results/paper_tables/{paper_tables_summary.md, table1_main.tex,
     table2_ablation.tex, table3_scaleup.tex, all_metrics.csv} immediately after every evaluation.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from export_paper_tables import export_all


ROOT_DIR = Path(__file__).resolve().parent

TABLE1_SCENARIOS = ["RandomClutter", "NarrowDoorway", "LCorridor"]
TABLE1_RL_METHODS = ["los_dgppo", "vanilla_dgppo", "gnn_ppo_penalty"]
TABLE2_SCENARIOS = ["LCorridor", "RandomClutter"]
TABLE2_ABLATIONS = ["w_o_los_dgcbf", "w_o_los_cost", "w_o_occlusion_head", "w_o_role_cutoff"]
SCALEUP_TARGETS = [
    # (num_agents, episodes, batch_size)
    (16, 64, 16),
    (32, 64, 16),
    (64, 32, 8),
    (128, 32, 4),
]


@dataclass(frozen=True)
class Job:
    kind: str                 # "train_only" | "ckpt_eval" | "dec_cbf_eval" | "reactive_eval"
    scenario: str             # evaluation scenario (or training scenario for train_only)
    variant: str
    num_agents: int
    seed: int
    eval_episodes: int
    eval_batch_size: int
    train_scenario: str = "RandomClutter"
    measure_latency: bool = False

    @property
    def run_dir(self) -> Path:
        return ROOT_DIR / "runs" / self.train_scenario / f"{self.variant}_n4_s{self.seed}"

    @property
    def eval_json_path(self) -> Path:
        return ROOT_DIR / "results" / "eval_json" / f"{self.scenario}__{self.variant}__n{self.num_agents}__s{self.seed}.json"

    @property
    def job_id(self) -> str:
        if self.kind == "train_only":
            return f"TRAIN:{self.train_scenario}/{self.variant}/n4/s{self.seed}"
        return f"EVAL:{self.scenario}/{self.variant}/n{self.num_agents}/s{self.seed}"


def build_job_queue(
    suite: str,
    seeds: list[int],
    scenario_filter: Optional[set[str]],
    eval_episodes: int,
    eval_batch_size: int,
    mode: str = "single_policy",
    variant_filter: Optional[set[str]] = None,
) -> list[Job]:
    """Construct deduplicated seed-first wave queue.

    mode == 'single_policy' (default, Way 1):
      Trains each RL variant ONCE on RandomClutter (N=4) and evaluates that single universal
      checkpoint zero-shot across RandomClutter, NarrowDoorway, LCorridor, and ScaleUp (N=16..128).
    mode == 'per_scenario':
      Trains separate checkpoints per scenario.
    """
    jobs: list[Job] = []
    seen: set[tuple[str, str, str, int, int]] = set()

    def add_train(train_sc: str, variant: str, seed: int):
        if variant_filter is not None and variant not in variant_filter:
            return
        key = ("train_only", train_sc, variant, 4, seed)
        if key not in seen:
            seen.add(key)
            jobs.append(Job(
                kind="train_only",
                scenario=train_sc,
                variant=variant,
                num_agents=4,
                seed=seed,
                eval_episodes=0,
                eval_batch_size=eval_batch_size,
                train_scenario=train_sc,
            ))

    def add_eval(kind: str, eval_sc: str, variant: str, n_ag: int, seed: int,
                 ep_cnt: int, b_sz: int, train_sc: str = "RandomClutter", latency: bool = False):
        if variant_filter is not None and variant not in variant_filter:
            return
        if scenario_filter is not None and eval_sc not in scenario_filter:
            return
        key = (kind, eval_sc, variant, n_ag, seed)
        if key not in seen:
            seen.add(key)
            jobs.append(Job(
                kind=kind,
                scenario=eval_sc,
                variant=variant,
                num_agents=n_ag,
                seed=seed,
                eval_episodes=ep_cnt,
                eval_batch_size=b_sz,
                train_scenario=train_sc,
                measure_latency=latency,
            ))

    def t_sc(eval_sc: str) -> str:
        return "RandomClutter" if mode == "single_policy" else eval_sc

    for seed in seeds:
        # 1. Main method LOS-DGPPO (ours)
        if suite in ("all", "ours", "table1"):
            for sc in TABLE1_SCENARIOS:
                if scenario_filter is None or sc in scenario_filter:
                    add_train(t_sc(sc), "los_dgppo", seed)
                    add_eval("ckpt_eval", sc, "los_dgppo", 4, seed, eval_episodes, eval_batch_size,
                             train_sc=t_sc(sc), latency=(sc == "RandomClutter"))
        elif suite == "table2":
            for sc in TABLE2_SCENARIOS:
                if scenario_filter is None or sc in scenario_filter:
                    add_train(t_sc(sc), "los_dgppo", seed)
                    add_eval("ckpt_eval", sc, "los_dgppo", 4, seed, eval_episodes, eval_batch_size,
                             train_sc=t_sc(sc), latency=(sc == "RandomClutter"))
        elif suite == "scaleup":
            add_train("RandomClutter", "los_dgppo", seed)
            add_eval("ckpt_eval", "RandomClutter", "los_dgppo", 4, seed, eval_episodes, eval_batch_size,
                     train_sc="RandomClutter", latency=True)

        # 2. Zero-Shot Scale-Up (N = 16, 32, 64, 128)
        if suite in ("all", "ours", "scaleup"):
            for n_ag, ep_cnt, b_sz in SCALEUP_TARGETS:
                add_eval("ckpt_eval", "ScaleUp", "los_dgppo", n_ag, seed,
                         min(eval_episodes, ep_cnt), min(eval_batch_size, b_sz),
                         train_sc="RandomClutter", latency=True)

        # 3. DecCBF-QP+LoS; the legacy two-step controller is opt-in only.
        if suite in ("all", "ours", "table1", "dec_cbf_qp", "reactive"):
            kind, variant = (("reactive_eval", "reactive_cbf_qp") if suite == "reactive"
                             else ("dec_cbf_eval", "dec_cbf_qp"))
            # One deterministic QP run per held-out set, independent of training seeds.
            for sc in TABLE1_SCENARIOS:
                add_eval(kind, sc, variant, 4, seed if suite == "reactive" else 0,
                         eval_episodes, eval_batch_size, train_sc=sc, latency=False)

        # 4. Table I RL Baselines
        if suite in ("all", "table1"):
            for var in TABLE1_RL_METHODS:
                if var == "los_dgppo":
                    continue
                for sc in TABLE1_SCENARIOS:
                    if scenario_filter is None or sc in scenario_filter:
                        add_train(t_sc(sc), var, seed)
                        add_eval("ckpt_eval", sc, var, 4, seed, eval_episodes, eval_batch_size,
                                 train_sc=t_sc(sc))

        # 5. Table III Targeted Ablations (N=4 scenarios + Multi-Hop ScaleUp for tree/graph ablations)
        if suite in ("all", "table2"):
            for var in TABLE2_ABLATIONS:
                for sc in TABLE2_SCENARIOS:
                    if scenario_filter is None or sc in scenario_filter:
                        add_train(t_sc(sc), var, seed)
                        add_eval("ckpt_eval", sc, var, 4, seed, eval_episodes, eval_batch_size,
                                 train_sc=t_sc(sc))
                if var in ("w_o_los_cost", "w_o_role_cutoff"):
                    for n_ag, ep_cnt, b_sz in SCALEUP_TARGETS:
                        add_eval("ckpt_eval", "ScaleUp", var, n_ag, seed,
                                 min(eval_episodes, ep_cnt), min(eval_batch_size, b_sz),
                                 train_sc="RandomClutter", latency=True)

    return jobs


def is_train_done(run_dir: Path, updates: int) -> bool:
    best_ok = (run_dir / "checkpoints" / "best" / "checkpoint.pkl").exists()
    final_ok = (run_dir / "checkpoints" / str(updates) / "checkpoint.pkl").exists()
    # Also accept runs trained with >= updates (e.g. 3000 when testing with smaller --updates)
    any_completed_best = best_ok and (run_dir / "best.json").exists()
    return best_ok and (final_ok or (any_completed_best and (run_dir / "checkpoints" / "3000" / "checkpoint.pkl").exists()))


def estimate_job_minutes(job: Job, updates: int, need_run: bool) -> float:
    if not need_run:
        return 0.0
    if job.kind == "train_only":
        sec_per_upd = 1.55 if job.variant == "gnn_ppo_penalty" else 2.70
        return (updates * sec_per_upd + 25.0) / 60.0
    return 1.2 if job.num_agents >= 64 else 0.6


def child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    return env


def run_subprocess(cmd: list[str], log_path: Path, env: dict[str, str]) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as lf:
        lf.write(f"\n=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
        return proc.wait()


def enrich_eval_json(json_path: Path, job: Job, eval_seed: int):
    if not json_path.exists():
        return
    data = json.loads(json_path.read_text())
    data["variant"] = job.variant
    data["train_seed"] = job.seed
    data["eval_seed"] = eval_seed
    json_path.write_text(json.dumps(data, indent=2) + "\n")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["single_policy", "per_scenario"], default="single_policy",
                   help="single_policy (default): train once on RandomClutter & zero-shot evaluate across all scenarios")
    p.add_argument("--suite", choices=["all", "ours", "table1", "table2", "scaleup", "dec_cbf_qp", "reactive"],
                   default="all", help="reactive reproduces the legacy two-step controller (not a QP)")
    p.add_argument("--seeds", type=str, default="0,1,2,3,4",
                   help="comma-separated seeds in wave execution order (e.g. '0' or '0,1,2' or '0,1,2,3,4')")
    p.add_argument("--scenarios", type=str, default=None,
                   help="optional comma-separated filter, e.g. 'RandomClutter,LCorridor'")
    p.add_argument("--variants", type=str, default=None,
                   help="optional comma-separated variant filter, e.g. 'los_dgppo,gnn_ppo_penalty'")
    p.add_argument("--updates", type=int, default=3000, help="training updates T_upd per RL run (default: 3000)")
    p.add_argument("--n-env", type=int, default=128, help="parallel JAX training environments (default: 128)")
    p.add_argument("--n-eval-val", type=int, default=64, help="validation episodes during training")
    p.add_argument("--eval-episodes", type=int, default=256, help="independent blind-test episodes per N=4 model")
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--eval-random-clutter-obs", type=int, default=14,
                   help="obstacle count for N=4 RandomClutter evaluation benchmark (default: 14 dense clutter)")
    p.add_argument("--eval-random-clutter-steps", type=int, default=240,
                   help="episode steps for N=4 dense RandomClutter evaluation benchmark (default: 240)")
    p.add_argument("--eval-seed", type=int, default=2026, help="held-out blind test seed (disjoint from train & val)")
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine")
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--force-train", action="store_true", help="re-train even if completed checkpoint exists")
    p.add_argument("--force-eval", action="store_true", help="re-evaluate even if eval JSON exists")
    p.add_argument("--keep-going", action="store_true", default=True,
                   help="continue remaining jobs if a single job fails (default: True)")
    p.add_argument("--dry-run", action="store_true", help="print job plan & time estimate without executing")
    return p.parse_args()


def main():
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    sc_filter = {s.strip() for s in args.scenarios.split(",") if s.strip()} if args.scenarios else None
    var_filter = {v.strip() for v in args.variants.split(",") if v.strip()} if args.variants else None

    jobs = build_job_queue(
        suite=args.suite,
        seeds=seeds,
        scenario_filter=sc_filter,
        eval_episodes=args.eval_episodes,
        eval_batch_size=args.eval_batch_size,
        mode=args.mode,
        variant_filter=var_filter,
    )

    log_dir = ROOT_DIR / "logs" / "batch"
    log_dir.mkdir(parents=True, exist_ok=True)
    master_log = log_dir / "master_progress.log"

    def log_msg(msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with master_log.open("a") as mf:
            mf.write(line + "\n")

    # Run ready evaluations (e.g. DecCBF-QP+LoS and already-trained baselines)
    # before long new training jobs so paper_tables_summary.md populates baselines immediately.
    pre_train_dirs = {
        j.run_dir for j in jobs
        if j.kind == "train_only" and (args.force_train or not is_train_done(j.run_dir, args.updates))
    }
    ready_jobs = [
        j for j in jobs
        if j.kind != "train_only" and not (j.kind == "ckpt_eval" and j.run_dir in pre_train_dirs)
    ]
    train_wave_jobs = [
        j for j in jobs
        if j.kind == "train_only" or (j.kind == "ckpt_eval" and j.run_dir in pre_train_dirs)
    ]
    jobs = ready_jobs + train_wave_jobs

    # Summarize queue & estimated wall-clock hours
    total_est_min = 0.0
    todo_train_cnt = 0
    todo_eval_cnt = 0
    plan_lines = []
    will_train_dirs: set[Path] = set()
    for idx, job in enumerate(jobs, start=1):
        if job.kind == "train_only":
            need_run = args.force_train or (not is_train_done(job.run_dir, args.updates))
            if need_run:
                todo_train_cnt += 1
                will_train_dirs.add(job.run_dir)
            status = "TRAIN" if need_run else "DONE"
        else:
            parent_retrained = (job.kind == "ckpt_eval") and (job.run_dir in will_train_dirs)
            need_run = args.force_eval or parent_retrained or (not job.eval_json_path.exists())
            if need_run:
                todo_eval_cnt += 1
            status = "EVAL" if need_run else "DONE"
        est_m = estimate_job_minutes(job, args.updates, need_run)
        total_est_min += est_m
        plan_lines.append(f"  [{idx:3d}/{len(jobs):3d}] {status:8s} | {job.job_id:48s} | est ~{est_m:5.1f} min")

    print(
        f"=== LOS-DGPPO Paper Batch Plan (mode={args.mode}, suite={args.suite}, "
        f"seeds={seeds}, updates={args.updates}) ==="
    )
    for pl in plan_lines:
        print(pl)
    print(
        f"Summary: {len(jobs)} total jobs | {todo_train_cnt} trainings to run | "
        f"{todo_eval_cnt} evaluations to run | Estimated GPU time: ~{total_est_min / 60.0:.1f} hours"
    )

    if args.dry_run:
        export_all(ROOT_DIR / "results" / "eval_json", ROOT_DIR / "results" / "paper_tables")
        return

    lock_file = (log_dir / "batch_runner.lock").open("w")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_file.write(f"pid={os.getpid()} started={time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        lock_file.flush()
    except BlockingIOError:
        print(
            "[abort] 已有另一个 run_paper_experiments.py 批量任务正在后台运行！"
            "请用 `tail -f logs/batch/master_progress.log` 查看进度，无需重复启动。",
            flush=True,
        )
        sys.exit(1)

    env = child_env()
    py = sys.executable
    failures: list[str] = []
    freshly_trained_dirs: set[Path] = set()
    failed_train_dirs: set[Path] = set()
    t_batch_start = time.time()

    log_msg(
        f"Batch started: mode={args.mode} suite={args.suite} seeds={seeds} updates={args.updates} "
        f"todo_train={todo_train_cnt} todo_eval={todo_eval_cnt}"
    )

    for idx, job in enumerate(jobs, start=1):
        if job.kind == "train_only":
            pause_sentinel = log_dir / "PAUSE_NEXT_TRAIN"
            if pause_sentinel.exists():
                pause_sentinel.unlink(missing_ok=True)
                log_msg(f"[{idx}/{len(jobs)}] PAUSED before {job.job_id} (PAUSE_NEXT_TRAIN sentinel consumed)")
                break
            job_log = log_dir / f"TRAIN__{job.train_scenario}__{job.variant}__n4__s{job.seed}.log"
            if not args.force_train and is_train_done(job.run_dir, args.updates):
                log_msg(f"[{idx}/{len(jobs)}] SKIP (already trained): {job.job_id}")
                continue
            t0 = time.time()
            log_msg(f"[{idx}/{len(jobs)}] START {job.job_id} -> log: {job_log}")
            train_cmd = [
                py, "train.py",
                "--scenario", job.train_scenario,
                "--variant", job.variant,
                "-n", "4",
                "--n-env", str(args.n_env),
                "--n-eval", str(args.n_eval_val),
                "--updates", str(args.updates),
                "--lr-schedule", args.lr_schedule,
                "--eval-interval", str(args.eval_interval),
                "--log-interval", str(args.log_interval),
                "--seed", str(job.seed),
                "--out", str(job.run_dir),
            ]
            rc = run_subprocess(train_cmd, job_log, env)
            dt_min = (time.time() - t0) / 60.0
            if rc != 0:
                log_msg(f"[{idx}/{len(jobs)}] FAILED ({dt_min:.1f}m, rc={rc}): {job.job_id}")
                failures.append(job.job_id)
                failed_train_dirs.add(job.run_dir)
                if not args.keep_going:
                    sys.exit(rc)
                continue
            freshly_trained_dirs.add(job.run_dir)
            log_msg(f"[{idx}/{len(jobs)}] DONE ({dt_min:.1f}m): {job.job_id}")
            continue

        # Evaluation job
        job_log = log_dir / f"EVAL__{job.scenario}__{job.variant}__n{job.num_agents}__s{job.seed}.log"
        force_this_eval = args.force_eval or (job.kind == "ckpt_eval" and job.run_dir in freshly_trained_dirs)
        if not force_this_eval and job.eval_json_path.exists():
            log_msg(f"[{idx}/{len(jobs)}] SKIP (already evaluated): {job.job_id}")
            continue

        if job.kind == "ckpt_eval" and job.run_dir in failed_train_dirs:
            log_msg(f"[{idx}/{len(jobs)}] SKIPPED (parent training failed): {job.job_id}")
            failures.append(f"FAILED_PARENT:{job.job_id}")
            continue

        if job.kind == "ckpt_eval" and not (job.run_dir / "checkpoints" / "best" / "checkpoint.pkl").exists():
            log_msg(f"[{idx}/{len(jobs)}] SKIPPED (missing source checkpoint {job.run_dir}): {job.job_id}")
            failures.append(f"MISSING_CKPT:{job.job_id}")
            continue

        eff_eval_seed = (args.eval_seed + 100 * job.seed) if job.kind == "reactive_eval" else args.eval_seed
        eval_cmd = [
            py, "evaluate.py",
            "--scenario", job.scenario,
            "-n", str(job.num_agents),
            "--episodes", str(job.eval_episodes),
            "--batch-size", str(job.eval_batch_size),
            "--seed", str(eff_eval_seed),
            "--out", str(job.eval_json_path),
        ]
        if job.scenario == "RandomClutter" and job.num_agents == 4:
            eval_cmd.extend([
                "--obs", str(args.eval_random_clutter_obs),
                "--max-steps", str(args.eval_random_clutter_steps),
            ])
        if job.kind == "dec_cbf_eval":
            eval_cmd.append("--dec-cbf-qp")
        elif job.kind == "reactive_eval":
            eval_cmd.append("--reactive-cbf-qp")
        else:
            eval_cmd.extend(["--run", str(job.run_dir)])

        if job.measure_latency:
            eval_cmd.append("--measure-latency")

        t0 = time.time()
        log_msg(f"[{idx}/{len(jobs)}] START {job.job_id} ({job.eval_episodes} eps, seed={eff_eval_seed})")
        rc = run_subprocess(eval_cmd, job_log, env)
        dt_sec = time.time() - t0
        if rc != 0:
            log_msg(f"[{idx}/{len(jobs)}] FAILED ({dt_sec:.1f}s, rc={rc}): {job.job_id}")
            failures.append(job.job_id)
            if not args.keep_going:
                sys.exit(rc)
            continue

        enrich_eval_json(job.eval_json_path, job, eff_eval_seed)
        rep = json.loads(job.eval_json_path.read_text())
        log_msg(
            f"[{idx}/{len(jobs)}] DONE ({dt_sec:.1f}s): {job.job_id} -> "
            f"Safety={rep['safety_pct']:.1f}% LoS={rep['los_pct']:.1f}% "
            f"SafeLoSReach={rep['safe_los_reach_pct']:.1f}% TaskCost={rep['task_cost']:.2f}"
        )

        # Immediately refresh Markdown / LaTeX / CSV paper tables
        export_all(ROOT_DIR / "results" / "eval_json", ROOT_DIR / "results" / "paper_tables")

    paths = export_all(ROOT_DIR / "results" / "eval_json", ROOT_DIR / "results" / "paper_tables")
    total_hr = (time.time() - t_batch_start) / 3600.0
    log_msg(f"Batch finished in {total_hr:.2f}h | failures={len(failures)} | summary={paths['markdown']}")
    if failures:
        log_msg(f"Failed jobs: {failures}")


if __name__ == "__main__":
    main()
