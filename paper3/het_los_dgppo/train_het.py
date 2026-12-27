"""GPU Training Script for Het-LoS-DGPPO (Pure Heterogeneous RL + 5-Head DGCBF, Zero Safety Filter)."""

import os
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/het_jax_cache")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from het_algo import HetAlgoConfig, HetLosDgppoAlgo, HetTrajectoryBatch  # noqa: E402
from het_env import HetEnvConfig, HetLosEnv  # noqa: E402


def summarize_batch(batch: HetTrajectoryBatch) -> dict[str, float]:
    ep_safe = ~jnp.any(batch.any_collision, axis=1)
    ep_los = jnp.all(batch.los_connected, axis=1)
    ep_acyc = jnp.all(batch.cycle_free, axis=1)
    ep_reach = batch.all_ever_goal[:, -1]
    ep_hold = batch.all_at_goal[:, -1]
    ep_joint = ep_reach & ep_safe & ep_los
    return dict(
        cost=float(jnp.mean(batch.stage_costs)),
        reach=float(jnp.mean(ep_reach)) * 100.0,
        hold=float(jnp.mean(ep_hold)) * 100.0,
        safe_ep=float(jnp.mean(ep_safe)) * 100.0,
        los_ep=float(jnp.mean(ep_los)) * 100.0,
        los_step=float(jnp.mean(batch.los_connected)) * 100.0,
        acyc_ep=float(jnp.mean(ep_acyc)) * 100.0,
        acyc_step=float(jnp.mean(batch.cycle_free)) * 100.0,
        joint_success=float(jnp.mean(ep_joint)) * 100.0,
        final_lead_d=float(jnp.mean(batch.lead_goal_dist[:, -1])),
    )


def main():
    parser = argparse.ArgumentParser(description="Train Het-LoS-DGPPO on MixedCurriculum")
    parser.add_argument("--algo", type=str, default="het_los_dgppo",
                        choices=["het_los_dgppo", "gnn_ppo_penalty", "mappo_lagrangian"])
    parser.add_argument("--scenario", type=str, default="MixedCurriculum")
    parser.add_argument("--num-agents", type=int, default=4)
    parser.add_argument("--n-env", type=int, default=128)
    parser.add_argument("--eval-episodes", type=int, default=64)
    parser.add_argument("--updates", type=int, default=1500)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nu-0", type=float, default=6.0)
    parser.add_argument("--lr-actor", type=float, default=3e-4)
    parser.add_argument("--no-heterogeneous", action="store_true")
    parser.add_argument("--no-exclusive-rwpc", action="store_true")
    parser.add_argument("--no-root-head", action="store_true")
    parser.add_argument("--no-los-cost", action="store_true")
    parser.add_argument("--out-dir", type=str,
                        default=str(_HERE / "runs" / "het_los_dgppo_s0"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    env_cfg = HetEnvConfig(
        scenario=args.scenario,
        num_agents=args.num_agents,
        use_exclusive_rwpc=not args.no_exclusive_rwpc,
        use_root_bottleneck_head=not args.no_root_head,
        use_los_cost=not args.no_los_cost,
    )
    algo_cfg = HetAlgoConfig(
        algo=args.algo,
        seed=args.seed,
        heterogeneous=not args.no_heterogeneous,
        nu_0=args.nu_0,
        lr_actor=args.lr_actor,
        total_updates=args.updates,
    )

    with (out_dir / "config.json").open("w") as f:
        json.dump({"env": env_cfg._asdict(), "algo": algo_cfg._asdict()}, f, indent=2)

    print(f"[Het-LoS-DGPPO] JAX devices: {jax.devices()}", flush=True)
    train_env = HetLosEnv(env_cfg)
    algo = HetLosDgppoAlgo(train_env, algo_cfg)

    # Build fast deterministic evaluators across all 3 scenarios
    eval_names = ["DenseForest", "DoubleBend", "CulDeSacT"]
    eval_collectors = {}
    for sc in eval_names:
        sc_env = HetLosEnv(env_cfg._replace(scenario=sc))
        eval_collectors[sc] = algo.build_rollout_collector(sc_env, deterministic=True, record_obs=False)
    eval_keys = {
        sc: jr.split(jr.PRNGKey(10000 + idx * 997 + args.seed), args.eval_episodes)
        for idx, sc in enumerate(eval_names)
    }

    csv_path = out_dir / "metrics.csv"
    fieldnames = [
        "update", "wall_s", "nu_t", "safe_data", "policy_loss", "vl_loss", "vh_loss", "policy_std",
        "train_cost", "train_joint", "train_reach", "train_safe", "train_los_ep", "train_acyc",
        "eval_joint_mean", "eval_reach_mean", "eval_safe_mean", "eval_los_ep_mean",
        "forest_joint", "forest_reach", "forest_safe", "forest_los",
        "bend_joint", "bend_reach", "bend_safe", "bend_los",
        "cul_joint", "cul_reach", "cul_safe", "cul_los",
    ]
    csv_file = csv_path.open("w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    best_score = -1e9
    t_start = time.time()

    for upd in range(1, args.updates + 1):
        m_upd, batch = algo.step_train(upd - 1, args.n_env)
        tr_sum = summarize_batch(batch)

        do_eval = (upd == 1) or (upd % args.eval_every == 0) or (upd == args.updates)
        if do_eval:
            ev = {}
            for sc in eval_names:
                eb = eval_collectors[sc](algo.actor_state.params, eval_keys[sc])
                ev[sc] = summarize_batch(eb)

            j_mean = float(np.mean([ev[s]["joint_success"] for s in eval_names]))
            r_mean = float(np.mean([ev[s]["reach"] for s in eval_names]))
            s_mean = float(np.mean([ev[s]["safe_ep"] for s in eval_names]))
            l_mean = float(np.mean([ev[s]["los_ep"] for s in eval_names]))
            c_mean = float(np.mean([ev[s]["cost"] for s in eval_names]))
            wall_s = time.time() - t_start

            print(
                f"[Upd {upd:4d}/{args.updates}] {wall_s:6.1f}s | nu={m_upd['nu_t']:4.1f} std={m_upd['policy_std']:.3f} "
                f"| Mean Joint={j_mean:5.1f}% (Reach={r_mean:5.1f}% Safe={s_mean:5.1f}% LoS={l_mean:5.1f}% Acyc={tr_sum['acyc_step']:5.1f}%) "
                f"| Forest={ev['DenseForest']['joint_success']:4.1f}% "
                f"Bend={ev['DoubleBend']['joint_success']:4.1f}% "
                f"CulT={ev['CulDeSacT']['joint_success']:4.1f}%",
                flush=True,
            )

            row = dict(
                update=upd,
                wall_s=round(wall_s, 2),
                nu_t=m_upd["nu_t"],
                safe_data=round(m_upd["safe_data"], 4),
                policy_loss=round(m_upd["policy_loss"], 5),
                vl_loss=round(m_upd["vl_loss"], 5),
                vh_loss=round(m_upd["vh_loss"], 5),
                policy_std=round(m_upd["policy_std"], 4),
                train_cost=round(tr_sum["cost"], 4),
                train_joint=round(tr_sum["joint_success"], 2),
                train_reach=round(tr_sum["reach"], 2),
                train_safe=round(tr_sum["safe_ep"], 2),
                train_los_ep=round(tr_sum["los_ep"], 2),
                train_acyc=round(tr_sum["acyc_step"], 3),
                eval_joint_mean=round(j_mean, 2),
                eval_reach_mean=round(r_mean, 2),
                eval_safe_mean=round(s_mean, 2),
                eval_los_ep_mean=round(l_mean, 2),
                forest_joint=round(ev["DenseForest"]["joint_success"], 2),
                forest_reach=round(ev["DenseForest"]["reach"], 2),
                forest_safe=round(ev["DenseForest"]["safe_ep"], 2),
                forest_los=round(ev["DenseForest"]["los_ep"], 2),
                bend_joint=round(ev["DoubleBend"]["joint_success"], 2),
                bend_reach=round(ev["DoubleBend"]["reach"], 2),
                bend_safe=round(ev["DoubleBend"]["safe_ep"], 2),
                bend_los=round(ev["DoubleBend"]["los_ep"], 2),
                cul_joint=round(ev["CulDeSacT"]["joint_success"], 2),
                cul_reach=round(ev["CulDeSacT"]["reach"], 2),
                cul_safe=round(ev["CulDeSacT"]["safe_ep"], 2),
                cul_los=round(ev["CulDeSacT"]["los_ep"], 2),
            )
            writer.writerow(row)
            csv_file.flush()

            # Composite model selection score prioritizing joint safe+LoS+goal success
            score = j_mean + 0.25 * (s_mean + l_mean) - 0.5 * c_mean
            if upd >= int(0.25 * args.updates) and score >= best_score:
                best_score = score
                algo.save(ckpt_dir, "best")

        if upd % args.save_every == 0:
            algo.save(ckpt_dir, upd)

    algo.save(ckpt_dir, "final")
    if not (ckpt_dir / "best").exists():
        algo.save(ckpt_dir, "best")
    csv_file.close()
    print(f"[Het-LoS-DGPPO] Finished {args.updates} updates in {time.time() - t_start:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
