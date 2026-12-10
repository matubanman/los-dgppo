"""Generate animated GIFs and static trajectory panels across all 4 LOS-DGPPO scenarios."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle as MplRect
import numpy as np
from PIL import Image
import yaml

from los_dgppo.algo import AlgoConfig, LosDgppoAlgo
from los_dgppo.env import make_env
from los_dgppo.env.geometry import pairwise_segment_clearance

JIT_SEG_CLR = jax.jit(pairwise_segment_clearance)


PALETTE = [
    "#1f77b4", "#d62728", "#2ca02c", "#9467bd",
    "#ff7f0e", "#17becf", "#e377c2", "#8c564b",
    "#bcbd22", "#393b79", "#637939", "#8c6d31",
    "#843c39", "#7b4173", "#3182bd", "#31a354",
]


def make_fast_rollout(env, act_fn):
    @jax.jit
    def _run(key):
        init_g = env.reset(key)

        def body(g, _):
            a = act_fn(g)
            ng, _, _, _, inf = env.step(g, a)
            return ng, (ng.env_state, inf)

        _, (next_states, infos) = jax.lax.scan(body, init_g, None, length=env.max_episode_steps)
        return init_g.env_state, next_states, infos

    def rollout(key):
        s0, s_seq, inf_seq = jax.device_get(_run(key))
        states = [s0] + [jax.tree.map(lambda x: x[t], s_seq) for t in range(env.max_episode_steps)]
        infos = [jax.tree.map(lambda x: x[t], inf_seq) for t in range(env.max_episode_steps)]
        return states, infos

    return rollout


def episode_outcome(states, infos, env):
    any_col = any(bool(inf["any_collision"]) for inf in infos)
    all_los = all(bool(inf["los_connected"]) for inf in infos)
    final_d = np.linalg.norm(states[-1].pos - states[-1].goal, axis=-1)
    reached_final = bool(np.all(final_d <= env.cfg.goal_radius))
    reached_visit = bool(infos[-1]["all_ever_reached"])
    return dict(
        safe=not any_col,
        los=all_los,
        reach_final=reached_final,
        reach_visit=reached_visit,
        mean_final_dist=float(np.mean(final_d)),
    )


def draw_scene_frame(ax, env, states, infos, t_idx: int, title: str):
    L = float(env.area_size)
    r = env.cfg.car_radius
    st = states[t_idx]
    inf = infos[min(t_idx, len(infos) - 1)]

    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_aspect("equal")
    ax.set_facecolor("#f8f9fb")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
    status_ok = (not bool(inf["any_collision"])) and bool(inf["los_connected"])
    ax.set_title(
        f"{title}\nt={t_idx:3d} | Safe={'YES' if not bool(inf['any_collision']) else 'COLLISION'} | "
        f"LoS={'CONNECTED' if bool(inf['los_connected']) else 'BROKEN'}",
        fontsize=9.5,
        color="#1b5e20" if status_ok else "#b71c1c",
        fontweight="bold",
    )

    # Static obstacles
    sc = st.scene
    for c, rad, val in zip(sc.circle_centers, sc.circle_radii, sc.circle_valid):
        if val:
            ax.add_patch(Circle(c, float(rad), facecolor="#455a64", edgecolor="#263238", lw=1.0, alpha=0.88, zorder=2))
    for c, wh, th, val in zip(sc.rect_centers, sc.rect_wh, sc.rect_theta, sc.rect_valid):
        if val:
            rect = MplRect(
                (c[0] - 0.5 * wh[0], c[1] - 0.5 * wh[1]),
                wh[0], wh[1],
                angle=float(np.degrees(th)),
                rotation_point="center",
                facecolor="#455a64", edgecolor="#263238", lw=1.0, alpha=0.88, zorder=2,
            )
            ax.add_patch(rect)

    # Trajectory history trails up to t_idx
    if t_idx > 0:
        hist = np.stack([states[k].pos for k in range(t_idx + 1)], axis=0)  # (t+1, N, 2)
        for i in range(env.num_agents):
            col = PALETTE[i % len(PALETTE)]
            ax.plot(hist[:, i, 0], hist[:, i, 1], color=col, lw=1.3, alpha=0.55, zorder=3)

    # Per-edge designated tree T_* LoS status
    tree = np.asarray(st.tree)
    seg_clr = np.asarray(JIT_SEG_CLR(jnp.asarray(st.pos), st.scene))
    for i in range(env.num_agents):
        for j in range(i + 1, env.num_agents):
            if tree[i, j]:
                d = float(np.linalg.norm(st.pos[i] - st.pos[j]))
                edge_ok = (d <= env.cfg.r_los_max) and (seg_clr[i, j] >= env.cfg.r_los_0)
                ax.plot(
                    [st.pos[i, 0], st.pos[j, 0]],
                    [st.pos[i, 1], st.pos[j, 1]],
                    color="#00897b" if edge_ok else "#e53935",
                    lw=2.0 if env.num_agents <= 8 else 1.3,
                    ls="-" if edge_ok else "--",
                    alpha=0.85,
                    zorder=4,
                )

    # Goals and robots
    for i in range(env.num_agents):
        col = PALETTE[i % len(PALETTE)]
        # Goal tolerance ring + star
        ax.add_patch(Circle(st.goal[i], env.cfg.goal_radius, facecolor="none",
                            edgecolor=col, lw=0.8, ls="--", alpha=0.5, zorder=2))
        ax.scatter(st.goal[i, 0], st.goal[i, 1], marker="*",
                   s=95 if env.num_agents <= 8 else 55,
                   color=col, edgecolors="k", linewidths=0.5, zorder=5)
        ax.add_patch(Circle(st.pos[i], r, facecolor=col, edgecolor="k", lw=0.9, alpha=0.92, zorder=6))


def save_gif(frames, paths, fps: int = 18):
    pil_frames = [Image.fromarray(f) for f in frames]
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        pil_frames[0].save(
            p,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(1000 / max(fps, 1)),
            loop=0,
        )
        print(f"Saved {p} ({p.stat().st_size // 1024} KB)", flush=True)


def pick_best_demo_episode(env, fast_rollout, n_candidates: int = 16, base_seed: int = 2026):
    best_score = (-1, -1, -1, -1, -1e9)
    best_pack = None
    safe_cnt, los_cnt, visit_cnt, final_cnt = 0, 0, 0, 0
    for idx in range(n_candidates):
        k = jr.PRNGKey(base_seed + idx)
        states, infos = fast_rollout(k)
        out = episode_outcome(states, infos, env)
        safe_cnt += int(out["safe"])
        los_cnt += int(out["los"])
        visit_cnt += int(out["safe"] and out["los"] and out["reach_visit"])
        final_cnt += int(out["safe"] and out["los"] and out["reach_final"])
        score = (
            int(out["safe"] and out["los"] and out["reach_final"]),
            int(out["safe"] and out["los"] and out["reach_visit"]),
            int(out["safe"] and out["los"]),
            int(out["safe"]),
            -out["mean_final_dist"],
        )
        if score > best_score:
            best_score = score
            best_pack = (k, states, infos, out)
    print(
        f"[{env.cfg.scenario} N={env.num_agents}] {n_candidates}-ep sample: "
        f"Safe={safe_cnt}/{n_candidates}, LoS={los_cnt}/{n_candidates}, "
        f"SafeLoS-Visit={visit_cnt}/{n_candidates}, SafeLoS-Final={final_cnt}/{n_candidates} | "
        f"picked outcome={best_pack[3]}",
        flush=True,
    )
    return best_pack


def main():
    p = argparse.ArgumentParser(description=__doc__)
    default_run = Path("pretrained/los_dgppo_n4_s0")
    if not default_run.exists():
        default_run = Path("runs/RandomClutter/los_dgppo_n4_s0")
    p.add_argument("--run", type=Path, default=default_run, help="trained run directory")
    p.add_argument("--out-dir", type=Path, default=Path("visualizations"), help="output visualization directory")
    args = p.parse_args()

    run_dir = args.run
    out_ws = args.out_dir
    out_ws.mkdir(parents=True, exist_ok=True)

    cfg_data = yaml.safe_load((run_dir / "config.yaml").read_text())
    best_meta = json.loads((run_dir / "best.json").read_text())
    trained_step = best_meta["step"]
    print(f"Loaded best checkpoint at step={trained_step}: {best_meta}", flush=True)

    # ------------------------------------------------------------------
    # 1. RandomClutter: Untrained vs Trained Best side-by-side GIF
    # ------------------------------------------------------------------
    env_rc = make_env("RandomClutter", num_agents=4)
    algo_rc = LosDgppoAlgo(env_rc, AlgoConfig(**cfg_data["algo_cfg"]))
    if (run_dir / "checkpoints" / "0" / "checkpoint.pkl").exists():
        algo_rc.load(run_dir / "checkpoints" / "0")
    params_0 = algo_rc.actor_state.params
    algo_rc.load(run_dir / "checkpoints" / "best")
    params_best = algo_rc.actor_state.params

    roll_0 = make_fast_rollout(env_rc, lambda g: algo_rc.act_deterministic(params_0, g))
    roll_best = make_fast_rollout(env_rc, lambda g: algo_rc.act_deterministic(params_best, g))

    key_rc, states_best, infos_best, out_best = pick_best_demo_episode(env_rc, roll_best, n_candidates=16, base_seed=3100)
    states_0, infos_0 = roll_0(key_rc)

    frames_rc = []
    stride = 4
    for t in list(range(0, env_rc.max_episode_steps, stride)) + [env_rc.max_episode_steps - 1]:
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7), dpi=95)
        draw_scene_frame(axes[0], env_rc, states_0, infos_0, t, "Step 0 (Untrained Policy)")
        draw_scene_frame(axes[1], env_rc, states_best, infos_best, t, f"LOS-DGPPO (Trained Step {trained_step})")
        fig.tight_layout()
        fig.canvas.draw()
        frames_rc.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)

    save_gif(frames_rc, [out_ws / "1_random_clutter_before_vs_after.gif"])

    # ------------------------------------------------------------------
    # 2. NarrowDoorway, 3. LCorridor, 4. ScaleUp (N=16) zero-shot rollouts
    # ------------------------------------------------------------------
    other_demos = {}
    specs = [
        ("NarrowDoorway", 4, "2_narrow_doorway_demo.gif", f"NarrowDoorway (N=4, Zero-Shot Step {trained_step})"),
        ("LCorridor", 4, "3_l_corridor_demo.gif", f"Nonconvex L-Corridor (N=4, Zero-Shot Step {trained_step})"),
        ("ScaleUp", 16, "4_scaleup_n16_zeroshot.gif", f"Zero-Shot Scale-Up (N=16 Robots, Step {trained_step})"),
    ]
    for sc_name, n_ag, fname, title in specs:
        env_s = make_env(sc_name, num_agents=n_ag)
        algo_s = LosDgppoAlgo(env_s, AlgoConfig(**cfg_data["algo_cfg"]))
        roll_s = make_fast_rollout(env_s, lambda g, a=algo_s: a.act_deterministic(params_best, g))
        _, st_s, inf_s, out_s = pick_best_demo_episode(
            env_s, roll_s, n_candidates=8 if n_ag <= 4 else 4, base_seed=4200
        )
        other_demos[sc_name] = (env_s, st_s, inf_s, out_s, title)

        frames_s = []
        st_stride = max(4, env_s.max_episode_steps // 48)
        for t in list(range(0, env_s.max_episode_steps, st_stride)) + [env_s.max_episode_steps - 1]:
            fig, ax = plt.subplots(figsize=(5.0, 5.0), dpi=95)
            draw_scene_frame(ax, env_s, st_s, inf_s, t, title)
            fig.tight_layout()
            fig.canvas.draw()
            frames_s.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
            plt.close(fig)

        save_gif(frames_s, [out_ws / fname])

    # ------------------------------------------------------------------
    # 5. Static 2x3 Overview Figure (4 Scenario Final Trails + Live Learning Curves)
    # ------------------------------------------------------------------
    metrics_path = run_dir / "metrics.jsonl"
    records = (
        [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
        if metrics_path.exists() else []
    )
    train_recs = [r for r in records if r["kind"] == "train"]
    eval_recs = [r for r in records if r["kind"] == "eval"]

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2), dpi=130)
    draw_scene_frame(axes[0, 0], env_rc, states_best, infos_best, len(infos_best) - 1,
                     f"(a) RandomClutter (N=4, Step {trained_step})")
    for idx_ax, sc_name, tag in [
        (axes[0, 1], "NarrowDoorway", "(b)"),
        (axes[0, 2], "LCorridor", "(c)"),
        (axes[1, 0], "ScaleUp", "(d)"),
    ]:
        env_s, st_s, inf_s, _, ttl = other_demos[sc_name]
        draw_scene_frame(idx_ax, env_s, st_s, inf_s, len(inf_s) - 1, f"{tag} {ttl}")

    # Learning curve 1: Safety %, LoS %, Safe-LoS Visit/Reach %
    ax_c1 = axes[1, 1]
    if train_recs:
        xs = [r["step"] for r in train_recs]
        ax_c1.plot(xs, [r["safety_pct"] for r in train_recs], label="Safety (%)", color="#1f77b4", lw=1.8)
        ax_c1.plot(xs, [r["los_pct"] for r in train_recs], label="LoS Connectivity (%)", color="#00897b", lw=1.8)
        ax_c1.plot(xs, [r["safe_los_visit_pct"] for r in train_recs], label="Safe-LoS Visit (%)", color="#ff7f0e", lw=1.8)
        ax_c1.plot(xs, [r["safe_los_reach_pct"] for r in train_recs], label="Safe-LoS Hold (%)", color="#d62728", lw=2.0)
    if eval_recs:
        exs = [r["step"] for r in eval_recs]
        ax_c1.scatter(exs, [r["safe_los_reach_pct"] for r in eval_recs], color="#d62728", zorder=5, s=28)
    ax_c1.set_title("(e) Live Training Safety / LoS / Reach Rates", fontsize=10, fontweight="bold")
    ax_c1.set_xlabel("Dual-Rollout Updates")
    ax_c1.set_ylabel("Percentage (%)")
    ax_c1.set_ylim(-3, 103)
    ax_c1.grid(True, linestyle=":", alpha=0.6)
    ax_c1.legend(loc="lower right", fontsize=8)

    # Learning curve 2: Cumulative Task Cost
    ax_c2 = axes[1, 2]
    if train_recs:
        xs = [r["step"] for r in train_recs]
        ax_c2.plot(xs, [r["task_cost"] for r in train_recs], label="Train Task Cost", color="#5e35b1", lw=1.8)
    if eval_recs:
        exs = [r["step"] for r in eval_recs]
        ax_c2.plot(exs, [r["task_cost"] for r in eval_recs], "o--", label="Val Task Cost", color="#e53935", lw=1.6)
    ax_c2.set_title("(f) Cumulative Task Cost (Lower is Better)", fontsize=10, fontweight="bold")
    ax_c2.set_xlabel("Dual-Rollout Updates")
    ax_c2.set_ylabel("Task Cost")
    ax_c2.grid(True, linestyle=":", alpha=0.6)
    ax_c2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    p = out_ws / "5_scenarios_overview_and_curves.png"
    fig.savefig(p)
    print(f"Saved {p} ({p.stat().st_size // 1024} KB)", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
