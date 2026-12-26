"""Evaluate trained checkpoints, DecCBF-QP+LoS, or the legacy two-step controller.

Supports zero-shot team-size scale-up (e.g. trained on N=4, evaluated on N=16, 32, 64, 128)
and optional trajectory GIF rendering showing obstacles, goals, and designated tree T_* LoS links.
"""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml

from los_dgppo.algo import (DEFAULT_DEC_CBF_ALPHA, AlgoConfig, LosDgppoAlgo, dec_cbf_qp_action,
                            rollout_baseline, summarize_paper_metrics)
from los_dgppo.algo.baselines import reactive_los_cbf_qp_action
from los_dgppo.env import make_env


def render_episode_gif(env, act_fn, key: jnp.ndarray, out_path: Path, fps: int = 20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle as MplRect
    from PIL import Image

    graph = env.reset(key)
    states = [jax.device_get(graph.env_state)]
    infos = []
    for _ in range(env.max_episode_steps):
        action = act_fn(graph)
        graph, _, _, _, info = env.step(graph, action)
        states.append(jax.device_get(graph.env_state))
        infos.append(jax.device_get(info))

    L = float(env.area_size)
    r = env.cfg.car_radius
    colors = plt.cm.tab20(np.linspace(0, 1, max(env.num_agents, 4)))
    frames = []
    stride = max(1, env.max_episode_steps // 80)

    for t in range(0, len(states) - 1, stride):
        st = states[t]
        inf = infos[t]
        fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=100)
        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
        ax.set_aspect("equal")
        ax.set_title(
            f"{env.cfg.scenario} (N={env.num_agents}) t={t} | "
            f"col={bool(inf['any_collision'])} LoS={bool(inf['los_connected'])}",
            fontsize=10,
        )

        # Draw static obstacles
        sc = st.scene
        for c, rad, val in zip(sc.circle_centers, sc.circle_radii, sc.circle_valid):
            if val:
                ax.add_patch(Circle(c, float(rad), color="#4a4a4a", alpha=0.85))
        for c, wh, th, val in zip(sc.rect_centers, sc.rect_wh, sc.rect_theta, sc.rect_valid):
            if val:
                rect = MplRect(
                    (c[0] - 0.5 * wh[0], c[1] - 0.5 * wh[1]),
                    wh[0], wh[1],
                    angle=float(np.degrees(th)),
                    rotation_point="center",
                    color="#4a4a4a", alpha=0.85,
                )
                ax.add_patch(rect)

        # Draw designated tree T_* edges
        tree = np.asarray(st.tree)
        for i in range(env.num_agents):
            for j in range(i + 1, env.num_agents):
                if tree[i, j]:
                    d = np.linalg.norm(st.pos[i] - st.pos[j])
                    ok = d <= env.cfg.r_los_max and bool(inf["tree_preserved"])
                    ax.plot(
                        [st.pos[i, 0], st.pos[j, 0]],
                        [st.pos[i, 1], st.pos[j, 1]],
                        color="#1b9e77" if ok else "#d95f02",
                        lw=1.8, ls="-" if ok else "--", alpha=0.8,
                    )

        # Draw goals & robots
        for i in range(env.num_agents):
            col = colors[i % len(colors)]
            ax.scatter(st.goal[i, 0], st.goal[i, 1], marker="*", s=90, color=col, edgecolors="k", linewidths=0.5)
            ax.add_patch(Circle(st.pos[i], r, facecolor=col, edgecolor="k", lw=0.8, alpha=0.9))

        fig.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        frames.append(buf)
        plt.close(fig)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(f) for f in frames]
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / max(fps, 1)),
        loop=0,
    )
    print(f"Saved animation to {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    controller = p.add_mutually_exclusive_group(required=True)
    controller.add_argument("--run", type=Path, help="run directory produced by train.py")
    controller.add_argument("--dec-cbf-qp", action="store_true", help="evaluate DecCBF-QP+LoS")
    controller.add_argument("--reactive-cbf-qp", action="store_true",
                            help="reproduce the legacy two-step predictive controller (not a QP)")
    p.add_argument("--dec-cbf-alpha", type=float, default=DEFAULT_DEC_CBF_ALPHA,
                   help="outer gain for DecCBF-QP+LoS (default: %(default)s)")
    p.add_argument("--checkpoint", type=str, default="best", help="checkpoint name ('best' or update step)")
    p.add_argument("--scenario", type=str, default=None, help="override scenario (e.g. ScaleUp)")
    p.add_argument("-n", "--num-agents", type=int, default=None, help="override N (e.g. 16, 32, 64, 128)")
    p.add_argument("--obs", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--episodes", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--measure-latency", action="store_true",
                   help="benchmark JIT-warmed single-step policy inference time (total & per-robot ms)")
    p.add_argument("--render-gif", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    controller_info = {}
    if args.run is not None:
        cfg_data = yaml.safe_load((args.run / "config.yaml").read_text())
        env_kw = dict(cfg_data["env_cfg"])
        if args.scenario is not None:
            env_kw["scenario"] = args.scenario
            env_kw.pop("area_size", None)
            env_kw.pop("max_steps", None)
            env_kw.pop("n_obs", None)
        if args.num_agents is not None and args.num_agents != env_kw["num_agents"]:
            env_kw["num_agents"] = args.num_agents
            env_kw.pop("area_size", None)
            env_kw.pop("max_steps", None)
            env_kw.pop("n_obs", None)
        if args.obs is not None:
            env_kw["n_obs"] = args.obs
        if args.max_steps is not None:
            env_kw["max_steps"] = args.max_steps
        scenario = env_kw.pop("scenario")
        num_agents = env_kw.pop("num_agents")
        env = make_env(scenario=scenario, num_agents=num_agents, **env_kw)

        algo_cfg = AlgoConfig(**cfg_data["algo_cfg"])
        algo = LosDgppoAlgo(env, algo_cfg)
        ckpt = args.run / "checkpoints" / str(args.checkpoint)
        algo.load(ckpt)
        collector = algo.build_rollout_collector(env, deterministic=True, record_obs=False)
        run_batch = lambda keys: collector(algo.actor_state.params, keys)
        act_single = jax.jit(lambda g: algo.act_deterministic(algo.actor_state.params, g))
        label = f"{cfg_data.get('variant', 'los_dgppo')} ({ckpt})"
    else:
        sc = args.scenario or "RandomClutter"
        n_ag = args.num_agents or 4
        env = make_env(scenario=sc, num_agents=n_ag, n_obs=args.obs, max_steps=args.max_steps)
        if args.dec_cbf_qp:
            if not np.isfinite(args.dec_cbf_alpha) or args.dec_cbf_alpha <= 0:
                p.error("--dec-cbf-alpha must be finite and positive")
            act_single = jax.jit(lambda g: dec_cbf_qp_action(env, g, args.dec_cbf_alpha)[0])
            label = "DecCBF-QP+LoS"
            controller_info = dict(variant="dec_cbf_qp", dec_cbf_alpha=args.dec_cbf_alpha)
        else:
            act_single = jax.jit(lambda g: reactive_los_cbf_qp_action(env, g))
            label = "Two-step controller (legacy, not a QP)"
            controller_info = dict(variant="reactive_cbf_qp")
        run_batch = lambda keys: rollout_baseline(env, keys, act_single)

    all_keys = jr.split(jr.PRNGKey(args.seed), args.episodes)
    batches = []
    for s in range(0, args.episodes, args.batch_size):
        b = run_batch(all_keys[s:s + args.batch_size])
        # Move only lightweight (B, K) metric arrays off GPU immediately so arbitrary episode
        # counts and N=128 scale-up never accumulate multi-GB observation sequences in VRAM.
        batches.append(b._replace(
            obs_seq=None,
            actions=None,
            log_pis=None,
            heads=None,
            stage_costs=np.asarray(b.stage_costs),
            task_costs=np.asarray(b.task_costs),
            any_collision=np.asarray(b.any_collision),
            los_connected=np.asarray(b.los_connected),
            tree_preserved=np.asarray(b.tree_preserved),
            all_at_goal=np.asarray(b.all_at_goal),
            all_ever_goal=np.asarray(b.all_ever_goal),
            agent_collision=np.asarray(b.agent_collision) if b.agent_collision is not None else None,
            agent_at_goal=np.asarray(b.agent_at_goal) if b.agent_at_goal is not None else None,
        ))

    merged = batches[0]._replace(
        stage_costs=jnp.asarray(np.concatenate([b.stage_costs for b in batches], axis=0)),
        task_costs=jnp.asarray(np.concatenate([b.task_costs for b in batches], axis=0)),
        any_collision=jnp.asarray(np.concatenate([b.any_collision for b in batches], axis=0)),
        los_connected=jnp.asarray(np.concatenate([b.los_connected for b in batches], axis=0)),
        tree_preserved=jnp.asarray(np.concatenate([b.tree_preserved for b in batches], axis=0)),
        all_at_goal=jnp.asarray(np.concatenate([b.all_at_goal for b in batches], axis=0)),
        all_ever_goal=jnp.asarray(np.concatenate([b.all_ever_goal for b in batches], axis=0)),
        agent_collision=(
            jnp.asarray(np.concatenate([b.agent_collision for b in batches], axis=0))
            if batches[0].agent_collision is not None else None
        ),
        agent_at_goal=(
            jnp.asarray(np.concatenate([b.agent_at_goal for b in batches], axis=0))
            if batches[0].agent_at_goal is not None else None
        ),
    )
    summary = summarize_paper_metrics(merged)
    latency_info = {}
    if args.measure_latency:
        sample_obs = env.reset(all_keys[0]).strip_env_state()
        for _ in range(10):
            jax.block_until_ready(act_single(sample_obs))
        n_timed = 200
        t0 = time.perf_counter()
        for _ in range(n_timed):
            jax.block_until_ready(act_single(sample_obs))
        step_ms = (time.perf_counter() - t0) * 1000.0 / n_timed
        latency_info = dict(
            step_inference_ms=round(step_ms, 4),
            per_robot_inference_ms=round(step_ms / max(env.num_agents, 1), 4),
        )
    report = dict(
        method=label,
        **controller_info,
        scenario=env.cfg.scenario,
        num_agents=env.num_agents,
        area_size=env.area_size,
        n_obs=env.cfg.n_obs,
        episodes=args.episodes,
        **summary,
        **latency_info,
    )
    print(json.dumps(report, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")

    if args.render_gif is not None:
        render_episode_gif(env, act_single, all_keys[0], args.render_gif)


if __name__ == "__main__":
    main()
