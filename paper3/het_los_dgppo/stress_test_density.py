"""Zero-Shot Obstacle Density Stress Test for Trained Het-LoS-DGPPO.

Evaluates the exact trained checkpoint (trained on <=13 pillars, gap >= 0.52 m)
without any retraining across progressively denser scattered obstacle forests:
  10 -> 15 -> 20 -> 25 -> 30 -> 36 pillars in the same 4.0 m x 4.0 m arena,
while tightening minimum inter-pillar slit width down to 0.32 m (1.6x car diameter).
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/het_jax_cache")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=1")

import argparse
import json
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

_LOS_DGPPO_ROOT = str(_HERE.parents[2] / "los_dgppo")
if _LOS_DGPPO_ROOT not in sys.path:
    sys.path.insert(0, _LOS_DGPPO_ROOT)

from los_dgppo.env.geometry import ObstacleScene, safe_norm  # noqa: E402
from het_algo import HetAlgoConfig, HetLosDgppoAlgo  # noqa: E402
from het_env import (  # noqa: E402
    GRID_N,
    MAX_RECTS,
    HetEnvConfig,
    HetLosEnv,
    HetObsGraph,
    extract_dual_waypoints_world,
)
from eval_render_het import AGENT_COLORS, AGENT_LABELS, compute_tree_depths, draw_obstacles  # noqa: E402
from train_het import summarize_batch  # noqa: E402

STRESS_MAX_CIRCLES = 48


class StressForestEnv(HetLosEnv):
    """HetLosEnv subclass supporting arbitrary obstacle count up to 48 and custom slit gap."""

    def __init__(self, cfg: HetEnvConfig, target_obs: int, min_gap: float,
                 r_min: float = 0.12, r_max: float = 0.16):
        super().__init__(cfg)
        self.target_obs = int(target_obs)
        self.min_gap = float(min_gap)
        self.r_min = float(r_min)
        self.r_max = float(r_max)

    def _gen_stress_forest(self, key: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, ObstacleScene]:
        cfg = self.cfg
        L = cfg.area_size
        k1, k2, k2b, k3, k4 = jr.split(key, 5)
        ang = jr.uniform(k1, (), minval=0.0, maxval=2.0 * jnp.pi)
        dir_u = jnp.array([jnp.cos(ang), jnp.sin(ang)])
        perp_u = jnp.array([-dir_u[1], dir_u[0]])

        c_mid = jnp.array([0.5 * L, 0.5 * L])
        c_start = jnp.clip(c_mid - 0.31 * L * dir_u, 0.65, L - 0.65)
        goal = jnp.clip(c_mid + 0.34 * L * dir_u + jr.uniform(k2, (2,), minval=-0.30, maxval=0.30), 0.42, L - 0.42)

        n = self.num_agents
        offs = [jnp.array([0.22, 0.0])]
        for idx in range(1, n):
            th_f = jnp.pi + ((idx - 1) - 0.5 * (n - 2)) * 0.68
            offs.append(jnp.array([0.22 + 0.46 * jnp.cos(th_f), 0.46 * jnp.sin(th_f)]))
        offs_arr = jnp.stack(offs, axis=0)
        pos = c_start[None, :] + offs_arr[:, 0:1] * dir_u[None, :] + offs_arr[:, 1:2] * perp_u[None, :]
        pos = jnp.clip(pos + jr.uniform(k2b, (n, 2), minval=-0.02, maxval=0.02), 0.30, L - 0.30)

        # Large candidate pool (400 draws) so high target_obs packs reliably
        pool_c = jr.uniform(k3, (400, 2), minval=0.28, maxval=L - 0.28)
        pool_r = jr.uniform(k4, (400,), minval=self.r_min, maxval=self.r_max)
        # Seed 3 centerline chicane pillars
        p_m0 = 0.50 * (c_start + goal)
        p_m1 = 0.66 * c_start + 0.34 * goal + 0.22 * perp_u
        p_m2 = 0.34 * c_start + 0.66 * goal - 0.22 * perp_u
        pool_c = pool_c.at[:3].set(jnp.stack([p_m0, p_m1, p_m2], axis=0))

        target_n = self.target_obs
        min_gap = self.min_gap

        def acc_fn(carry, inp):
            ac, ar, av, cnt = carry
            ci, ri = inp
            ok_s = jnp.all(safe_norm(pos - ci[None, :], axis=-1) > (ri + 0.36)) & (safe_norm(c_start - ci) > (ri + 0.58))
            ok_g = safe_norm(goal - ci) > (ri + 0.38)
            ds = safe_norm(ac - ci[None, :], axis=-1)
            ok_sep = jnp.all(jnp.where(av, ds > (ar + ri + min_gap), True))
            take = ok_s & ok_g & ok_sep & (cnt < target_n)
            sl = jnp.minimum(cnt, STRESS_MAX_CIRCLES - 1)
            return (
                jnp.where(take, ac.at[sl].set(ci), ac),
                jnp.where(take, ar.at[sl].set(ri), ar),
                jnp.where(take, av.at[sl].set(True), av),
                cnt + take.astype(jnp.int32),
            ), None

        init_c = (
            jnp.full((STRESS_MAX_CIRCLES, 2), -100.0, dtype=jnp.float32),
            jnp.zeros((STRESS_MAX_CIRCLES,), dtype=jnp.float32),
            jnp.zeros((STRESS_MAX_CIRCLES,), dtype=bool),
            jnp.asarray(0, dtype=jnp.int32),
        )
        (cc, cr, cv, _), _ = jax.lax.scan(acc_fn, init_c, (pool_c, pool_r))
        scene = ObstacleScene(
            circle_centers=cc, circle_radii=cr, circle_valid=cv,
            rect_centers=jnp.full((MAX_RECTS, 2), -100.0, dtype=jnp.float32),
            rect_wh=jnp.zeros((MAX_RECTS, 2), dtype=jnp.float32),
            rect_theta=jnp.zeros((MAX_RECTS,), dtype=jnp.float32),
            rect_valid=jnp.zeros((MAX_RECTS,), dtype=bool),
            area_size=jnp.asarray(L, dtype=jnp.float32),
            include_boundary_walls=True,
        )
        return pos, goal, scene

    def reset(self, key: jnp.ndarray) -> HetObsGraph:
        k_sc, k_st = jr.split(key)
        pos, goal, scene = self._gen_stress_forest(k_sc)
        return self._init_state_from_geom(k_st, pos, goal, scene)


def rollout_detailed(env: StressForestEnv, algo: HetLosDgppoAlgo, actor_params, seed: int):
    key = jr.PRNGKey(seed)
    k_reset, k_loop = jr.split(key)
    graph = env.reset(k_reset)
    step_keys = jr.split(k_loop, env.max_episode_steps)

    @jax.jit
    def step_fn(g, sk):
        act = algo.act_deterministic(actor_params, g)
        st = g.env_state
        wp1, wp2 = extract_dual_waypoints_world(st.pos[0], st.goal, st.geodesic, st.scene.area_size)
        ng, _, heads, _, info = env.step(g, act, sk)
        rec = dict(
            pos=st.pos, psi=st.psi, pi_parent=st.pi_parent,
            may_depend=st.may_depend, e_los=st.e_los, heads=heads,
            wp1=wp1, wp2=wp2,
            any_col=info["any_collision"], los_ok=info["los_connected"],
            cyc_ok=info["cycle_free"], at_goal=info["all_at_goal"],
            ever_goal=info["all_ever_reached"],
        )
        return ng, rec

    _, traj = jax.lax.scan(step_fn, graph, step_keys)
    return jax.device_get(graph.env_state), jax.device_get(traj)


def render_stress_figure(results: list[dict], demos: list[tuple[str, object, dict]],
                         cfg: HetEnvConfig, out_png: Path):
    fig = plt.figure(figsize=(16.5, 9.2), dpi=180)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1.0], hspace=0.30, wspace=0.22)

    # Top row: 4 representative trajectories across increasing obstacle densities
    for col, (title, st0, tr) in enumerate(demos):
        ax = fig.add_subplot(gs[0, col])
        draw_obstacles(ax, st0.scene, cfg.area_size)
        pos_seq = tr["pos"]
        T = pos_seq.shape[0]
        goal = st0.goal
        n_placed = int(np.sum(st0.scene.circle_valid))

        goal_frames = np.where(tr["at_goal"])[0]
        t_end = int(min(T - 1, goal_frames[0] + 10)) if len(goal_frames) > 0 else T - 1

        ax.add_patch(patches.Circle(goal, cfg.goal_radius, facecolor="#FEF3C7", edgecolor="#D97706",
                                    linestyle="--", linewidth=1.3, alpha=0.85, zorder=1))
        ax.scatter([goal[0]], [goal[1]], marker="*", s=165, color="#DC2626", zorder=6)

        pi_end = tr["pi_parent"][t_end]
        p_end = pos_seq[t_end]
        for i in range(cfg.num_agents):
            ax.plot(pos_seq[:t_end + 1, i, 0], pos_seq[:t_end + 1, i, 1],
                    color=AGENT_COLORS[i], linewidth=2.1 if i == 0 else 1.5,
                    alpha=0.92, zorder=3, label=AGENT_LABELS[i] if col == 0 else None)
            ax.scatter([pos_seq[0, i, 0]], [pos_seq[0, i, 1]], marker="s", s=30,
                       color=AGENT_COLORS[i], edgecolor="#0F172A", linewidth=0.7, zorder=5)
            ax.add_patch(patches.Circle(p_end[i], cfg.car_radius, facecolor=AGENT_COLORS[i],
                                        edgecolor="#0F172A", linewidth=1.0, alpha=0.92, zorder=6))
            if i > 0:
                p_idx = int(pi_end[i])
                ax.plot([p_end[i, 0], p_end[p_idx, 0]], [p_end[i, 1], p_end[p_idx, 1]],
                        color="#16A34A", linewidth=1.8, alpha=0.9, zorder=5)

        safe_ok = not bool(np.any(tr["any_col"]))
        los_ok = bool(np.all(tr["los_ok"]))
        reach_ok = bool(tr["ever_goal"][-1])
        hops = int(np.max(compute_tree_depths(tr["pi_parent"])))
        ax.set_title(
            f"{title} (n={n_placed})\nReach={'YES' if reach_ok else 'NO'} | Safe={'100%' if safe_ok else 'COL'} | LoS={'100%' if los_ok else 'DROP'} | Hop={hops}",
            fontsize=9.2, fontweight="bold", pad=6,
        )
        ax.set_xlabel("x (m)", fontsize=8.5)
        if col == 0:
            ax.set_ylabel("y (m)", fontsize=8.5)
            ax.legend(loc="upper left", fontsize=7.2, framealpha=0.9)

    # Bottom-left (cols 0-1): Metric degradation curves vs actual obstacle count
    ax_m = fig.add_subplot(gs[1, :2])
    xs = [r["mean_obs"] for r in results]
    ax_m.plot(xs, [r["joint_success"] for r in results], "-o", color="#2563EB", linewidth=2.4, markersize=7, label="Joint Success (Reach & Safe & 100% LoS)")
    ax_m.plot(xs, [r["reach"] for r in results], "--s", color="#D97706", linewidth=1.8, markersize=6, label="Team Reach %")
    ax_m.plot(xs, [r["safe_ep"] for r in results], "-.^", color="#DC2626", linewidth=1.8, markersize=6, label="Zero-Collision Episode %")
    ax_m.plot(xs, [r["los_ep"] for r in results], ":D", color="#059669", linewidth=2.0, markersize=6, label="100% Continuous Root-LoS Episode %")
    ax_m.axvline(13.0, color="#475569", linestyle="--", linewidth=1.2, alpha=0.8)
    ax_m.text(13.3, 18.0, "Training Max\n(13 pillars)", fontsize=8.2, color="#334155")
    ax_m.set_ylim(-3, 106)
    ax_m.set_xlabel("Actual Placed Obstacles in 4.0m x 4.0m Arena", fontsize=9.5, fontweight="bold")
    ax_m.set_ylabel("Episode Rate (%)", fontsize=9.5, fontweight="bold")
    ax_m.set_title("Zero-Shot Generalization Under Increasing Obstacle Density (64 Unseen Seeds / Level)", fontsize=10.0, fontweight="bold")
    ax_m.grid(True, linestyle=":", alpha=0.55)
    ax_m.legend(loc="lower left", fontsize=8.2, framealpha=0.92)

    # Bottom-right (cols 2-3): Step-level LoS, Acyclicity, and Obstacle Occupancy %
    ax_s = fig.add_subplot(gs[1, 2:])
    ax_s.plot(xs, [r["los_step"] for r in results], "-o", color="#059669", linewidth=2.2, label="Step-Level Root-LoS %")
    ax_s.plot(xs, [r["acyc_step"] for r in results], "--s", color="#7C3AED", linewidth=2.0, label="Topology Acyclic %")
    ax_s.set_ylim(85, 101.5)
    ax_s.set_xlabel("Actual Placed Obstacles in 4.0m x 4.0m Arena", fontsize=9.5, fontweight="bold")
    ax_s.set_ylabel("Step-Level Invariant (%)", fontsize=9.5, fontweight="bold")
    ax_s.set_title("Topological & Connectivity Invariants vs Obstacle Area Occupancy", fontsize=10.0, fontweight="bold")
    ax_s.grid(True, linestyle=":", alpha=0.55)

    ax_r = ax_s.twinx()
    ax_r.bar(xs, [r["occ_pct"] for r in results], width=1.6, color="#94A3B8", alpha=0.35, label="Obstacle Area Occupancy (%)")
    ax_r.set_ylabel("Obstacle Area Occupancy (%)", fontsize=9.2, color="#475569")
    ax_r.set_ylim(0, 28)

    h1, l1 = ax_s.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax_s.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.2, framealpha=0.92)

    fig.suptitle("Het-LoS-DGPPO Zero-Shot Obstacle Density Stress Test (No Retraining, Zero Online Safety Filter)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_stress_gif(demos: list[tuple[str, object, dict]], cfg: HetEnvConfig, out_gif: Path, stride: int = 4):
    # Show 3 high-density panels (e.g. 15, 25, 36 pillars)
    sel = [demos[0], demos[2], demos[3]] if len(demos) >= 4 else demos[:3]
    T = sel[0][2]["pos"].shape[0]
    frame_ids = list(range(0, T, stride))
    if frame_ids[-1] != T - 1:
        frame_ids.append(T - 1)

    pil_frames = []
    for k in frame_ids:
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.5), dpi=115)
        for col, (title, st0, tr) in enumerate(sel):
            ax = axes[col]
            draw_obstacles(ax, st0.scene, cfg.area_size)
            pos_k = tr["pos"][k]
            psi_k = tr["psi"][k]
            pi_k = tr["pi_parent"][k]
            dep_k = tr["may_depend"][k]
            goal = st0.goal
            n_placed = int(np.sum(st0.scene.circle_valid))

            ax.add_patch(patches.Circle(goal, cfg.goal_radius, facecolor="#FEF3C7",
                                        edgecolor="#D97706", linestyle="--", linewidth=1.2, zorder=1))
            ax.scatter([goal[0]], [goal[1]], marker="*", s=155, color="#DC2626", zorder=6)

            for i in range(cfg.num_agents):
                ax.plot(tr["pos"][:k + 1, i, 0], tr["pos"][:k + 1, i, 1],
                        color=AGENT_COLORS[i], linewidth=1.4, alpha=0.6, zorder=2)

            for u in range(cfg.num_agents):
                for j in range(1, cfg.num_agents):
                    if u != j and bool(dep_k[u, j]):
                        ax.plot([pos_k[u, 0], pos_k[j, 0]], [pos_k[u, 1], pos_k[j, 1]],
                                color="#F59E0B", linestyle=":", linewidth=1.2, alpha=0.6, zorder=3)
            for i in range(1, cfg.num_agents):
                p_idx = int(pi_k[i])
                ok_edge = bool(tr["e_los"][k, i, p_idx])
                ax.plot([pos_k[i, 0], pos_k[p_idx, 0]], [pos_k[i, 1], pos_k[p_idx, 1]],
                        color="#16A34A" if ok_edge else "#DC2626", linewidth=2.0, alpha=0.9, zorder=4)

            for i in range(cfg.num_agents):
                ax.add_patch(patches.Circle(pos_k[i], cfg.car_radius, facecolor=AGENT_COLORS[i],
                                            edgecolor="#0F172A", linewidth=1.0, zorder=5))
                hx = pos_k[i, 0] + 0.15 * np.cos(psi_k[i])
                hy = pos_k[i, 1] + 0.15 * np.sin(psi_k[i])
                ax.plot([pos_k[i, 0], hx], [pos_k[i, 1], hy], color="#0F172A", linewidth=1.3, zorder=6)

            hop = int(compute_tree_depths(pi_k[None, :])[0])
            ax.set_title(f"{title} (n={n_placed}) | t={k * cfg.dt:4.1f}s | Hop={hop}", fontsize=9.2, fontweight="bold")
            ax.set_xticks([0, 1, 2, 3, 4])
            ax.set_yticks([0, 1, 2, 3, 4])

        fig.suptitle("Het-LoS-DGPPO Zero-Shot Extreme Clutter Stress Test (Green: RWPC Parent Link)",
                     fontsize=10.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        pil_frames.append(Image.fromarray(rgb))
        plt.close(fig)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_gif, save_all=True, append_images=pil_frames[1:], duration=85, loop=0, optimize=False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str,
                        default=str(_HERE / "runs" / "het_los_dgppo_s0" / "checkpoints" / "best" / "checkpoint.pkl"))
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--out-dir", type=str, default=str(_HERE / "stress_outputs"))
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    with ckpt_path.open("rb") as f:
        payload = pickle.load(f)
    env_cfg = HetEnvConfig(**payload.get("env_cfg", {}))
    algo_cfg = HetAlgoConfig(**payload.get("algo_cfg", {}))

    base_env = HetLosEnv(env_cfg)
    algo = HetLosDgppoAlgo(base_env, algo_cfg)
    algo.load(ckpt_path)

    # Progressive obstacle density ladder: (label, target_obs, min_gap, r_min, r_max)
    levels = [
        ("L1: 10 Pillars", 10, 0.52, 0.13, 0.17),
        ("L2: 15 Pillars", 15, 0.46, 0.13, 0.16),
        ("L3: 20 Pillars", 20, 0.42, 0.12, 0.16),
        ("L4: 25 Pillars", 25, 0.38, 0.12, 0.15),
        ("L5: 30 Pillars", 30, 0.34, 0.11, 0.145),
        ("L6: 36 Pillars", 36, 0.31, 0.105, 0.14),
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    demo_indices = {1, 2, 3, 5}  # 15, 20, 25, 36 pillars
    demos = []

    print(f"Running Zero-Shot Obstacle Density Stress Test ({args.episodes} episodes/level)...", flush=True)
    for idx, (label, n_obs, gap, rmin, rmax) in enumerate(levels):
        s_env = StressForestEnv(env_cfg, target_obs=n_obs, min_gap=gap, r_min=rmin, r_max=rmax)
        ekeys = jr.split(jr.PRNGKey(70000 + idx * 1013), args.episodes)

        # Measure actual placed obstacle counts & occupancy
        obs0 = jax.jit(jax.vmap(s_env.reset))(ekeys)
        sc0 = obs0.env_state.scene
        placed = np.asarray(jnp.sum(sc0.circle_valid, axis=-1), dtype=np.float32)
        areas = np.asarray(jnp.sum(jnp.where(sc0.circle_valid, jnp.pi * jnp.square(sc0.circle_radii), 0.0), axis=-1))
        occ_pct = float(np.mean(areas / (env_cfg.area_size ** 2)) * 100.0)

        collector = algo.build_rollout_collector(s_env, deterministic=True, record_obs=False)
        eb = collector(algo.actor_state.params, ekeys)
        st = summarize_batch(eb)
        st["label"] = label
        st["target_obs"] = n_obs
        st["min_gap"] = gap
        st["mean_obs"] = float(np.mean(placed))
        st["min_obs"] = int(np.min(placed))
        st["occ_pct"] = round(occ_pct, 2)
        results.append(st)

        print(
            f"[{label:14s}] placed={st['mean_obs']:4.1f} (occ={occ_pct:4.1f}%, gap>={gap:.2f}m) "
            f"| Joint={st['joint_success']:5.1f}% | Reach={st['reach']:5.1f}% "
            f"| Safe={st['safe_ep']:5.1f}% | RootLoS(ep/step)={st['los_ep']:5.1f}%/{st['los_step']:5.1f}% "
            f"| Acyc={st['acyc_step']:6.2f}%",
            flush=True,
        )

        if idx in demo_indices:
            # Pick a representative seed showing real obstacle weaving
            st0, tr = rollout_detailed(s_env, algo, algo.actor_state.params, 8100 + idx * 17)
            demos.append((label, st0, tr))

    with (out_dir / "density_stress_summary.json").open("w") as f:
        json.dump(results, f, indent=2)

    png_path = out_dir / "het_density_stress.png"
    gif_path = out_dir / "het_density_stress_demo.gif"
    render_stress_figure(results, demos, env_cfg, png_path)
    render_stress_gif(demos, env_cfg, gif_path)
    print(f"Saved stress test outputs -> {png_path} and {gif_path}", flush=True)


if __name__ == "__main__":
    main()
