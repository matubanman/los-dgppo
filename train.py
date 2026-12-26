"""Standalone training entry point for LOS-DGPPO (strictly aligned with paper/main.pdf).

Supports all 4 scenarios (RandomClutter, NarrowDoorway, LCorridor, ScaleUp),
all Table I baselines, and all Table II ablations via --variant.
"""

import argparse
import json
import time
from pathlib import Path

import jax.random as jr
import yaml

from los_dgppo.algo import AlgoConfig, LosDgppoAlgo, summarize_paper_metrics
from los_dgppo.env import make_env


VARIANT_PRESETS = {
    # Full proposed method (Table I & Table II row 1)
    "los_dgppo": dict(
        algo="los_dgppo",
        use_los_dgcbf=True,
        use_occlusion_head=True,
        use_los_cost=True,
        use_occluder_graph=True,
    ),
    # Table II Ablation 1: w/o LoS-DGCBF (h^{(3:4)})
    "w_o_los_dgcbf": dict(
        algo="los_dgppo",
        use_los_dgcbf=False,
        use_occlusion_head=False,
        use_los_cost=True,
        use_occluder_graph=True,
    ),
    # Table II Ablation 2: w/o Cooperative Cost l_LoS
    "w_o_los_cost": dict(
        algo="los_dgppo",
        use_los_dgcbf=True,
        use_occlusion_head=True,
        use_los_cost=False,
        use_occluder_graph=True,
    ),
    # Table II Ablation 3: w/o Occlusion Head h^{(4)} (Range-Only)
    "w_o_occlusion_head": dict(
        algo="los_dgppo",
        use_los_dgcbf=True,
        use_occlusion_head=False,
        use_los_cost=True,
        use_occluder_graph=True,
    ),
    # Table III Ablation 4: w/o Tree Weighting & Occlusion Edge (reverts to DGPPO [2] uniform smooth cutoff sigma(d_ij) & standard relative edges)
    "w_o_role_cutoff": dict(
        algo="los_dgppo",
        use_los_dgcbf=True,
        use_occlusion_head=True,
        use_los_cost=True,
        use_occluder_graph=False,
        use_smooth_cutoff=True,
    ),
    # Table I Baseline 1: Vanilla DGPPO [7]
    "vanilla_dgppo": dict(
        algo="vanilla_dgppo",
        use_los_dgcbf=False,
        use_occlusion_head=False,
        use_los_cost=False,
        use_occluder_graph=False,
    ),
    # Table I Baseline 2: GNN-PPO-Penalty [2] (base disk graph + soft constraint penalty, w/o our Sec. III-B/IV-B modules)
    "gnn_ppo_penalty": dict(
        algo="gnn_ppo_penalty",
        use_los_dgcbf=True,
        use_occlusion_head=True,
        use_los_cost=False,
        use_occluder_graph=False,
    ),
    # Table I Baseline 3: MAPPO-Lagrangian [2] (base disk graph + primal-dual Lagrangian, w/o our Sec. III-B/IV-B modules)
    "mappo_lagrangian": dict(
        algo="mappo_lagrangian",
        use_los_dgcbf=True,
        use_occlusion_head=True,
        use_los_cost=False,
        use_occluder_graph=False,
    ),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", choices=["RandomClutter", "NarrowDoorway", "LCorridor", "ScaleUp"],
                   default="RandomClutter")
    p.add_argument("--variant", choices=list(VARIANT_PRESETS.keys()), default="los_dgppo",
                   help="LOS-DGPPO full model, Table I baseline, or Table II ablation")
    p.add_argument("-n", "--num-agents", type=int, default=4)
    p.add_argument("--obs", type=int, default=None, help="number of cylindrical obstacles (default per scenario)")
    p.add_argument("--area-size", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--n-rays", type=int, default=32)

    # Paper Sec. V-A hyperparameters
    p.add_argument("--updates", type=int, default=3000, help="total dual-rollout updates T_upd")
    p.add_argument("--n-env", type=int, default=128, help="vectorized JAX environments (Paper Sec. V-A: 128)")
    p.add_argument("--n-eval", type=int, default=64, help="fixed-seed validation episodes")
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--lr-actor", type=float, default=3e-4)
    p.add_argument("--lr-vl", type=float, default=1e-3)
    p.add_argument("--lr-vh", type=float, default=1e-3)
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine",
                   help="cosine LR decay prevents late-stage oscillation after nu_t doubles at 50%%/75%%")
    p.add_argument("--lr-end-factor", type=float, default=0.15)
    p.add_argument("--gamma-cbf", type=float, default=0.30, help="DGCBF decay gamma (Paper Sec. V-A: 0.3)")
    p.add_argument("--beta-cbf", type=float, default=0.95, help="max-Bellman beta_cbf (Paper Sec. V-A: 0.95)")
    p.add_argument("--vh-gae-lambda", type=float, default=0.90, help="0.0 = 1-step Eq. (40), 0.9 = multi-step trace")
    p.add_argument("--nu-0", type=float, default=6.0, help="initial barrier weight nu_0")
    p.add_argument("--no-nu-schedule", action="store_true")
    p.add_argument("--eta-d", type=float, default=0.75)
    p.add_argument("--eta-c", type=float, default=2.50)
    p.add_argument("--w-dist", type=float, default=0.30)
    p.add_argument("--w-occ", type=float, default=0.50)
    p.add_argument("--coef-ent", type=float, default=0.008)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--out", type=Path, default=None, help="output run directory (default: runs/<scenario>/<variant>_s<seed>)")
    p.add_argument("--resume", type=Path, default=None, help="optional checkpoint directory to load")
    p.add_argument("--skip-existing", action="store_true",
                   help="exit immediately if final & best checkpoints already exist in --out")
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--eval-interval", type=int, default=100)
    return p.parse_args()


def main():
    args = parse_args()
    pause_sentinel = Path(__file__).resolve().parent / "logs" / "batch" / "PAUSE_NEXT_TRAIN"
    if pause_sentinel.exists():
        pause_sentinel.unlink(missing_ok=True)
        print(f"[pause] PAUSE_NEXT_TRAIN detected — pausing cleanly before starting {args.variant}.", flush=True)
        raise SystemExit(130)
    preset = VARIANT_PRESETS[args.variant]

    out_dir = args.out or (Path("runs") / args.scenario / f"{args.variant}_n{args.num_agents}_s{args.seed}")
    out_dir = out_dir.resolve()
    best_ckpt_file = out_dir / "checkpoints" / "best" / "checkpoint.pkl"
    final_ckpt_file = out_dir / "checkpoints" / str(args.updates) / "checkpoint.pkl"
    if args.skip_existing and best_ckpt_file.exists() and final_ckpt_file.exists():
        print(f"[skip] completed run already exists at {out_dir}", flush=True)
        return
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    env = make_env(
        scenario=args.scenario,
        num_agents=args.num_agents,
        n_obs=args.obs,
        area_size=args.area_size,
        max_steps=args.max_steps,
        n_rays=args.n_rays,
        eta_d=args.eta_d,
        eta_c=args.eta_c,
        w_dist=args.w_dist,
        w_occ=args.w_occ,
        use_los_dgcbf=preset["use_los_dgcbf"],
        use_occlusion_head=preset["use_occlusion_head"],
        use_los_cost=preset["use_los_cost"],
        use_occluder_graph=preset["use_occluder_graph"],
        use_smooth_cutoff=preset.get("use_smooth_cutoff", True),
    )

    algo_cfg = AlgoConfig(
        algo=preset["algo"],
        seed=args.seed,
        lr_actor=args.lr_actor,
        lr_vl=args.lr_vl,
        lr_vh=args.lr_vh,
        lr_schedule=args.lr_schedule,
        lr_end_factor=args.lr_end_factor,
        gamma_cbf=args.gamma_cbf,
        beta_cbf=args.beta_cbf,
        vh_gae_lambda=args.vh_gae_lambda,
        nu_0=args.nu_0,
        nu_schedule=not args.no_nu_schedule,
        coef_ent=args.coef_ent,
        ppo_epochs=args.ppo_epochs,
        minibatches=args.minibatches,
        total_updates=args.updates,
    )
    algo = LosDgppoAlgo(env, algo_cfg)
    if args.resume is not None:
        algo.load(args.resume)
        print(f"[resume] loaded {args.resume}", flush=True)

    config_dump = dict(
        variant=args.variant,
        env_cfg=env.cfg._asdict(),
        algo_cfg=algo_cfg._asdict(),
        n_env=args.n_env,
        n_eval=args.n_eval,
    )
    (out_dir / "config.yaml").write_text(yaml.safe_dump(config_dump, sort_keys=False))

    # Fixed validation keys (disjoint seed range from training)
    eval_keys = jr.split(jr.PRNGKey(900_000 + args.seed), args.n_eval)
    best_rank = (-1.0, -1.0, -1.0, -1e9)
    best_step = 0
    log_file = (out_dir / "metrics.jsonl").open("a")

    def evaluate_and_save(step: int):
        nonlocal best_rank, best_step
        eval_batch = algo.collect_deterministic(algo.actor_state.params, eval_keys)
        m = summarize_paper_metrics(eval_batch)
        algo.save(out_dir / "checkpoints", step)
        rank = (
            m["safe_los_reach_pct"],
            0.5 * (m["safety_pct"] + m["los_pct"]),
            m["reach_pct"],
            -m["task_cost"],
        )
        if rank > best_rank:
            best_rank = rank
            best_step = step
            algo.save(out_dir / "checkpoints", "best")
            (out_dir / "best.json").write_text(json.dumps(dict(step=step, **m), indent=2) + "\n")
        rec = dict(kind="eval", step=step, best_step=best_step, **m)
        log_file.write(json.dumps(rec) + "\n")
        log_file.flush()
        print(
            f"[eval] step={step:5d} | Safety={m['safety_pct']:5.1f}%  LoS={m['los_pct']:5.1f}%  "
            f"SafeLoS-Reach={m['safe_los_reach_pct']:5.1f}% (Visit={m['safe_los_visit_pct']:5.1f}%)  "
            f"Reach={m['reach_pct']:5.1f}%  TaskCost={m['task_cost']:6.2f} | best={best_step}",
            flush=True,
        )

    print(
        f"=== LOS-DGPPO Training | scenario={args.scenario} variant={args.variant} "
        f"N={env.num_agents} n_cost={env.n_cost} n_env={args.n_env} updates={args.updates} ===",
        flush=True,
    )
    t0 = time.time()
    evaluate_and_save(0)

    for upd in range(1, args.updates + 1):
        train_info, det_or_stoch = algo.step_train(upd - 1, args.n_env)
        if upd == 1 or upd % args.log_interval == 0:
            tm = summarize_paper_metrics(det_or_stoch)
            elapsed = time.time() - t0
            rec = dict(kind="train", step=upd, elapsed_s=round(elapsed, 1), **train_info, **tm)
            log_file.write(json.dumps(rec) + "\n")
            log_file.flush()
            print(
                f"upd={upd:5d} t={elapsed:5.0f}s | "
                f"Safe={tm['safety_pct']:5.1f}% LoS={tm['los_pct']:5.1f}% "
                f"SafeLoSReach={tm['safe_los_reach_pct']:5.1f}% Reach={tm['reach_pct']:5.1f}% "
                f"TaskCost={tm['task_cost']:6.2f} | "
                f"safe_d={train_info['safe_data']:.2f} vh_loss={train_info['vh_loss']:.4f} "
                f"std={train_info['policy_std']:.2f} nu={train_info['nu_t']:.1f}",
                flush=True,
            )
        if upd % args.eval_interval == 0 or upd == args.updates:
            evaluate_and_save(upd)

    log_file.close()
    print(f"Done. Best checkpoint (step {best_step}) saved at {out_dir / 'checkpoints' / 'best'}", flush=True)


if __name__ == "__main__":
    main()
