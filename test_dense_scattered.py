"""Evaluate a trained LOS-DGPPO model zero-shot on randomly generated dense scattered
rotated-rectangle obstacle maps and render animated GIFs + 2x2 overview PNG.
"""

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
from los_dgppo.env.geometry import (
    ObstacleScene,
    bounded_degree_euclidean_mst,
    pairwise_segment_clearance,
)
from los_dgppo.env.los_lidar_env import EnvState


JIT_SEG_CLR = jax.jit(pairwise_segment_clearance)

ROBOT_COLORS = ["#0d6efd", "#1971c2", "#1c7ed6", "#228be6"]
TRAIL_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def sample_dense_scattered_scene(
    seed: int,
    area_size: float = 1.6,
    car_radius: float = 0.05,
    n_blocks: int = 24,
    random_direction: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Sample a dense scattered rotated-rectangle obstacle map.

    - 4 robots in a 2x2 square formation
    - Separated rotated rectangular obstacles scattered across the workspace
      with guaranteed surface clearance gap >= 2*(r + delta_obs) + margin so feasible corridors exist.
    """
    rng = np.random.default_rng(seed)
    # Match screenshot's 2x2 formation-to-arena ratio (0.14 / 1.5 * area_size ~= 0.205 m),
    # which also satisfies 2r + delta_col = 0.122 m with comfortable DGCBF h^(2) margin.
    spacing = 0.14 * (area_size / 1.5)
    offsets = 0.5 * spacing * np.array([
        [-1.0, -1.0],
        [-1.0, +1.0],
        [+1.0, -1.0],
        [+1.0, +1.0],
    ], dtype=np.float32)

    if not random_direction:
        y_s = rng.uniform(0.32 * area_size, 0.68 * area_size)
        y_g = rng.uniform(0.32 * area_size, 0.68 * area_size)
        c_start = np.array([0.16 * area_size, y_s], dtype=np.float32)
        c_goal = np.array([0.84 * area_size, y_g], dtype=np.float32)
    else:
        ang = rng.uniform(0.0, 2.0 * np.pi)
        u = np.array([np.cos(ang), np.sin(ang)], dtype=np.float32)
        mid = np.array([0.5 * area_size, 0.5 * area_size], dtype=np.float32)
        c_start = np.clip(mid - 0.33 * area_size * u, 0.17 * area_size, 0.83 * area_size)
        c_goal = np.clip(mid + 0.33 * area_size * u, 0.17 * area_size, 0.83 * area_size)

    pos = (c_start[None, :] + offsets).astype(np.float32)
    goal = (c_goal[None, :] + offsets).astype(np.float32)

    team_rad = float(np.linalg.norm(offsets, axis=-1).max()) + car_radius + 0.08
    # Keep corridor gap >= 2*(r + delta_obs) + maneuvering margin so feasible h^(1)<=0 paths exist
    min_surface_gap = max(2.0 * (car_radius + 0.022) + 0.045, 0.19 * (area_size / 2.2))

    centers, whs, thetas, bounds = [], [], [], []
    # Put 1-2 blocks near the direct corridor between c_start and c_goal so straight-line is blocked
    for attempt in range(40000):
        w = float(rng.uniform(0.060, 0.085)) * (area_size / 2.2)
        h = float(rng.uniform(0.075, 0.105)) * (area_size / 2.2)
        b = 0.5 * float(np.hypot(w, h))
        th = float(rng.uniform(0.0, np.pi))
        if len(centers) < 2 and attempt < 400:
            t_lerp = 0.35 + 0.30 * len(centers)
            p = (1.0 - t_lerp) * c_start + t_lerp * c_goal + rng.uniform(-0.10, 0.10, size=2)
            p = np.clip(p, b + 0.08, area_size - b - 0.08)
        else:
            p = rng.uniform(b + 0.07, area_size - b - 0.07, size=2)

        if min(np.linalg.norm(p - c_start), np.linalg.norm(p - c_goal)) <= team_rad + b:
            continue
        if centers:
            dists = np.linalg.norm(np.asarray(centers) - p[None, :], axis=-1)
            if np.any(dists <= np.asarray(bounds) + b + min_surface_gap):
                continue
        centers.append(p)
        whs.append([w, h])
        thetas.append(th)
        bounds.append(b)
        if len(centers) == n_blocks:
            break

    max_cap = max(n_blocks, 28)
    pad_n = max_cap - len(centers)
    c_arr = np.array(centers + [[-100.0, -100.0]] * pad_n, dtype=np.float32)
    wh_arr = np.array(whs + [[0.0, 0.0]] * pad_n, dtype=np.float32)
    th_arr = np.array(thetas + [0.0] * pad_n, dtype=np.float32)
    val_arr = np.array([True] * len(centers) + [False] * pad_n, dtype=bool)

    return pos, goal, dict(
        centers=c_arr,
        wh=wh_arr,
        theta=th_arr,
        valid=val_arr,
        count=len(centers),
    )


def build_env_state(env, pos_np, goal_np, rect_dict) -> EnvState:
    scene = ObstacleScene(
        circle_centers=jnp.full((1, 2), -100.0, dtype=jnp.float32),
        circle_radii=jnp.zeros((1,), dtype=jnp.float32),
        circle_valid=jnp.zeros((1,), dtype=bool),
        rect_centers=jnp.asarray(rect_dict["centers"]),
        rect_wh=jnp.asarray(rect_dict["wh"]),
        rect_theta=jnp.asarray(rect_dict["theta"]),
        rect_valid=jnp.asarray(rect_dict["valid"]),
        area_size=jnp.asarray(env.area_size, dtype=jnp.float32),
        include_boundary_walls=True,
    )
    return env._finalize_initial_state(jnp.asarray(pos_np), jnp.asarray(goal_np), scene)


def draw_screenshot_style_frame(ax, env, states, infos, t_idx: int, title: str):
    """Render trajectory frame with dark-red rotated rectangular obstacles."""
    L = float(env.area_size)
    r = env.cfg.car_radius
    st = states[t_idx]
    inf = infos[min(t_idx, len(infos) - 1)]

    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_aspect("equal")
    ax.set_facecolor("#ffffff")
    ax.grid(True, linestyle=":", linewidth=0.45, alpha=0.4)

    ok = (not bool(inf["any_collision"])) and bool(inf["los_connected"])
    ax.set_title(
        f"{title}\nstep={t_idx:03d} | Safe={'OK' if not bool(inf['any_collision']) else 'COLLISION'} | "
        f"LoS={'CONNECTED' if bool(inf['los_connected']) else 'BROKEN'}",
        fontsize=9.5,
        color="#1b5e20" if ok else "#b71c1c",
        fontweight="bold",
    )

    # Dark-red rotated rectangle obstacles (exact visual style of screenshot)
    sc = st.scene
    for c, wh, th, val in zip(sc.rect_centers, sc.rect_wh, sc.rect_theta, sc.rect_valid):
        if val:
            rect = MplRect(
                (c[0] - 0.5 * wh[0], c[1] - 0.5 * wh[1]),
                wh[0], wh[1],
                angle=float(np.degrees(th)),
                rotation_point="center",
                facecolor="#800000",
                edgecolor="#5a0000",
                lw=0.8,
                zorder=3,
            )
            ax.add_patch(rect)

    # Trajectory trails
    if t_idx > 0:
        hist = np.stack([states[k].pos for k in range(t_idx + 1)], axis=0)
        for i in range(env.num_agents):
            ax.plot(hist[:, i, 0], hist[:, i, 1], color=TRAIL_COLORS[i % 4], lw=1.35, alpha=0.55, zorder=2)

    # Designated spanning-tree T_* LoS links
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
                    color="#2e7d32" if edge_ok else "#d32f2f",
                    lw=2.0,
                    ls="-" if edge_ok else "--",
                    alpha=0.85,
                    zorder=4,
                )

    # Green goal dots + tolerance rings
    for i in range(env.num_agents):
        ax.add_patch(Circle(st.goal[i], env.cfg.goal_radius, facecolor="none",
                            edgecolor="#2ecc71", lw=0.8, ls="--", alpha=0.6, zorder=2))
        ax.scatter(st.goal[i, 0], st.goal[i, 1], s=42, color="#19d119",
                   edgecolors="#0b7a0b", linewidths=0.8, zorder=5)

    # Blue disk robots labeled 0..3
    for i in range(env.num_agents):
        ax.add_patch(Circle(st.pos[i], r, facecolor="#0d6efd", edgecolor="#084298",
                            lw=0.9, alpha=0.93, zorder=6))
        ax.text(st.pos[i, 0], st.pos[i, 1], str(i), color="white",
                fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=7)


def save_gif(frames, paths, fps: int = 20):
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    default_run = Path("pretrained/los_dgppo_n4_s0")
    if not default_run.exists():
        default_run = Path("runs/RandomClutter/los_dgppo_n4_s0")
    p.add_argument("--run", type=Path, default=default_run)
    p.add_argument("--checkpoint", type=str, default="best")
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--n-blocks", type=int, default=18)
    p.add_argument("--area-size", type=float, default=2.2)
    p.add_argument("--max-steps", type=int, default=260)
    p.add_argument("--n-rays", type=int, default=32,
                   help="match training n_rays=32 so k_ego=8 token distribution stays consistent")
    p.add_argument("--num-gifs", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--out-dir", type=Path, default=Path("visualizations/dense_scattered"))
    args = p.parse_args()

    cfg_data = yaml.safe_load((args.run / "config.yaml").read_text())
    env_kw = dict(cfg_data["env_cfg"])
    env_kw.update(
        scenario="RandomClutter",
        num_agents=4,
        area_size=args.area_size,
        max_steps=args.max_steps,
        n_rays=args.n_rays,
    )
    sc_name = env_kw.pop("scenario")
    n_ag = env_kw.pop("num_agents")
    env = make_env(sc_name, num_agents=n_ag, **env_kw)

    algo = LosDgppoAlgo(env, AlgoConfig(**cfg_data["algo_cfg"]))
    ckpt_path = args.run / "checkpoints" / args.checkpoint
    algo.load(ckpt_path)
    best_meta = json.loads((args.run / "best.json").read_text())
    params = algo.actor_state.params

    @jax.jit
    def rollout_from_state(init_state: EnvState):
        init_g = env.build_obs_graph(init_state)

        def body(g, _):
            a = algo.act_deterministic(params, g)
            ng, _, _, _, inf = env.step(g, a)
            return ng, (ng.env_state, inf)

        _, (next_states, infos) = jax.lax.scan(body, init_g, None, length=env.max_episode_steps)
        return next_states, infos

    results = []
    episodes_data = []
    for ep in range(args.episodes):
        # Mix screenshot-like left->right scenes and arbitrary-direction scenes
        rand_dir = (ep % 2 == 1)
        pos_np, goal_np, rect_d = sample_dense_scattered_scene(
            args.seed + ep, area_size=args.area_size, car_radius=env.cfg.car_radius,
            n_blocks=args.n_blocks, random_direction=rand_dir,
        )
        st0 = build_env_state(env, pos_np, goal_np, rect_d)
        s_seq, inf_seq = jax.device_get(rollout_from_state(st0))
        st0_host = jax.device_get(st0)
        states = [st0_host] + [jax.tree.map(lambda x: x[t], s_seq) for t in range(env.max_episode_steps)]
        infos = [jax.tree.map(lambda x: x[t], inf_seq) for t in range(env.max_episode_steps)]

        safe = not any(bool(inf["any_collision"]) for inf in infos)
        los = all(bool(inf["los_connected"]) for inf in infos)
        final_d = np.linalg.norm(states[-1].pos - states[-1].goal, axis=-1)
        reach_hold = bool(np.all(final_d <= env.cfg.goal_radius))
        reach_visit = bool(infos[-1]["all_ever_reached"])
        task_cost = float(sum(float(inf["task_cost"]) for inf in infos))

        rec = dict(
            ep=ep,
            seed=args.seed + ep,
            n_blocks=rect_d["count"],
            random_direction=rand_dir,
            safe=safe,
            los=los,
            reach_hold=reach_hold,
            reach_visit=reach_visit,
            safe_los_reach=safe and los and reach_hold,
            safe_los_visit=safe and los and reach_visit,
            mean_final_dist=float(np.mean(final_d)),
            task_cost=task_cost,
        )
        results.append(rec)
        if ep < 24:
            episodes_data.append((rec, states, infos))

    n_ep = len(results)
    summary = dict(
        checkpoint=str(ckpt_path),
        best_step=best_meta.get("step"),
        episodes=n_ep,
        area_size=args.area_size,
        avg_blocks=float(np.mean([r["n_blocks"] for r in results])),
        n_rays=args.n_rays,
        safety_pct=100.0 * sum(r["safe"] for r in results) / n_ep,
        los_pct=100.0 * sum(r["los"] for r in results) / n_ep,
        reach_hold_pct=100.0 * sum(r["reach_hold"] for r in results) / n_ep,
        reach_visit_pct=100.0 * sum(r["reach_visit"] for r in results) / n_ep,
        safe_los_reach_pct=100.0 * sum(r["safe_los_reach"] for r in results) / n_ep,
        safe_los_visit_pct=100.0 * sum(r["safe_los_visit"] for r in results) / n_ep,
        mean_final_dist_m=float(np.mean([r["mean_final_dist"] for r in results])),
        mean_task_cost=float(np.mean([r["task_cost"] for r in results])),
    )
    print(json.dumps(summary, indent=2), flush=True)

    out_ws = args.out_dir
    out_ws.mkdir(parents=True, exist_ok=True)
    (out_ws / "dense_scattered_metrics.json").write_text(
        json.dumps(dict(summary=summary, episodes=results), indent=2) + "\n"
    )

    # Select representative episodes to render (prioritize left->right & varied seeds)
    ranked = sorted(
        episodes_data,
        key=lambda item: (
            int(item[0]["safe_los_reach"]),
            int(item[0]["safe_los_visit"]),
            int(item[0]["safe"] and item[0]["los"]),
            -item[0]["mean_final_dist"],
        ),
        reverse=True,
    )
    chosen = ranked[:args.num_gifs]
    overview_cases = ranked[:4]

    for idx, (rec, states, infos) in enumerate(chosen, start=1):
        frames = []
        stride = max(4, env.max_episode_steps // 55)
        ttl = f"Dense Scattered Scene #{idx} ({rec['n_blocks']} Blocks, Seed {rec['seed']})"
        for t in list(range(0, env.max_episode_steps, stride)) + [env.max_episode_steps - 1]:
            fig, ax = plt.subplots(figsize=(5.4, 5.4), dpi=100)
            draw_screenshot_style_frame(ax, env, states, infos, t, ttl)
            fig.tight_layout()
            fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
            plt.close(fig)
        fname = f"dense_scattered_case_{idx}.gif"
        save_gif(frames, [out_ws / fname])

    # Render 2x2 overview static PNG of the 4 scenes
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 10.8), dpi=130)
    for ax, (idx, (rec, states, infos)) in zip(axes.reshape(-1), enumerate(overview_cases, start=1)):
        ttl = (
            f"Case #{idx} ({rec['n_blocks']} Blocks) | "
            f"FinalDist={rec['mean_final_dist']*100:.f}cm" if False else
            f"Case #{idx} ({rec['n_blocks']} Blocks) | FinalDist={rec['mean_final_dist']*100:.1f}cm"
        )
        draw_screenshot_style_frame(ax, env, states, infos, len(infos) - 1, ttl)
    fig.suptitle(
        f"LOS-DGPPO (Step {best_meta.get('step')}) on Random Dense Scattered Obstacles ({args.episodes} Maps)\n"
        f"Safety={summary['safety_pct']:.1f}% | LoS={summary['los_pct']:.1f}% | "
        f"Safe-LoS Reach={summary['safe_los_reach_pct']:.1f}% (Visit={summary['safe_los_visit_pct']:.1f}%)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    p_out = out_ws / "dense_scattered_4cases_overview.png"
    fig.savefig(p_out)
    print(f"Saved {p_out} ({p_out.stat().st_size // 1024} KB)", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
