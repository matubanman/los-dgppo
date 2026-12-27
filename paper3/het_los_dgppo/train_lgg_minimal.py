"""GPU Training Script for Theoretical Minimalist LGG-Het-DGPPO
(Zero Boolean RWPC Rules, Zero Parent/Escort Memory, Zero flow_trace, Zero Safety Filter).
"""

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
import jax.random as jr
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from het_algo import HetAlgoConfig, HetLosDgppoAlgo  # noqa: E402
from het_env import HetEnvConfig  # noqa: E402
from lgg_minimal_env import LggMinimalEnv  # noqa: E402
from train_het import summarize_batch  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Train Theoretical Minimalist LGG-Het-DGPPO")
    parser.add_argument("--updates", type=int, default=280)
    parser.add_argument("--n-env", type=int, default=128)
    parser.add_argument("--eval-episodes", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--save-every", type=int, default=140)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str,
                        default=str(_HERE / "runs" / "lgg_minimal_s0"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    env_cfg = HetEnvConfig(scenario="MixedCurriculum", num_agents=4)
    algo_cfg = HetAlgoConfig(seed=args.seed, total_updates=args.updates)

    with (out_dir / "config.json").open("w") as f:
        json.dump({"mode": "LGG-Minimalist", "env": env_cfg._asdict(), "algo": algo_cfg._asdict()}, f, indent=2)

    print(f"[LGG-Minimalist] JAX devices: {jax.devices()}", flush=True)
    train_env = LggMinimalEnv(env_cfg)
    algo = HetLosDgppoAlgo(train_env, algo_cfg)

    eval_names = ["DenseForest", "DoubleBend", "CulDeSacT"]
    eval_collectors = {
        sc: algo.build_rollout_collector(LggMinimalEnv(env_cfg._replace(scenario=sc)), deterministic=True, record_obs=False)
        for sc in eval_names
    }
    eval_keys = {
        sc: jr.split(jr.PRNGKey(10000 + idx * 997 + args.seed), args.eval_episodes)
        for idx, sc in enumerate(eval_names)
    }

    csv_path = out_dir / "metrics.csv"
    fieldnames = [
        "update", "wall_s", "nu_t", "safe_data", "vl_loss", "vh_loss", "policy_std",
        "train_cost", "train_joint", "eval_joint_mean", "eval_reach_mean", "eval_safe_mean", "eval_los_ep_mean",
        "lgg_equiv_pct", "forest_joint", "bend_joint", "cul_joint",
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
            ev = {sc: summarize_batch(eval_collectors[sc](algo.actor_state.params, eval_keys[sc])) for sc in eval_names}
            j_mean = float(np.mean([ev[s]["joint_success"] for s in eval_names]))
            r_mean = float(np.mean([ev[s]["reach"] for s in eval_names]))
            s_mean = float(np.mean([ev[s]["safe_ep"] for s in eval_names]))
            l_mean = float(np.mean([ev[s]["los_ep"] for s in eval_names]))
            eq_mean = float(np.mean([ev[s]["acyc_step"] for s in eval_names]))
            c_mean = float(np.mean([ev[s]["cost"] for s in eval_names]))
            wall_s = time.time() - t_start

            print(
                f"[Upd {upd:3d}/{args.updates}] {wall_s:6.1f}s | nu={m_upd['nu_t']:4.1f} "
                f"| Mean Joint={j_mean:5.1f}% (Reach={r_mean:5.1f}% Safe={s_mean:5.1f}% LoS={l_mean:5.1f}% LGG-Equiv={eq_mean:5.1f}%) "
                f"| Forest={ev['DenseForest']['joint_success']:4.1f}% "
                f"Bend={ev['DoubleBend']['joint_success']:4.1f}% "
                f"CulT={ev['CulDeSacT']['joint_success']:4.1f}%",
                flush=True,
            )

            writer.writerow(dict(
                update=upd, wall_s=round(wall_s, 2), nu_t=m_upd["nu_t"],
                safe_data=round(m_upd["safe_data"], 4),
                vl_loss=round(m_upd["vl_loss"], 5), vh_loss=round(m_upd["vh_loss"], 5),
                policy_std=round(m_upd["policy_std"], 4),
                train_cost=round(tr_sum["cost"], 4), train_joint=round(tr_sum["joint_success"], 2),
                eval_joint_mean=round(j_mean, 2), eval_reach_mean=round(r_mean, 2),
                eval_safe_mean=round(s_mean, 2), eval_los_ep_mean=round(l_mean, 2),
                lgg_equiv_pct=round(eq_mean, 3),
                forest_joint=round(ev["DenseForest"]["joint_success"], 2),
                bend_joint=round(ev["DoubleBend"]["joint_success"], 2),
                cul_joint=round(ev["CulDeSacT"]["joint_success"], 2),
            ))
            csv_file.flush()

            score = j_mean + 0.25 * (s_mean + l_mean) - 0.5 * c_mean
            if upd >= 80 and score >= best_score:
                best_score = score
                algo.save(ckpt_dir, "best")

        if upd % args.save_every == 0:
            algo.save(ckpt_dir, upd)

    algo.save(ckpt_dir, "final")
    if not (ckpt_dir / "best").exists():
        algo.save(ckpt_dir, "best")
    csv_file.close()
    print(f"[LGG-Minimalist] Finished {args.updates} updates in {time.time() - t_start:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
