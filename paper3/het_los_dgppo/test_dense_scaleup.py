"""Zero-Shot Multi-Robot (N=4, 6, 8) x Increasing Dense Scattered Obstacles Stress Test.

Evaluates N=4 trained checkpoints (LGG-Minimalist & Boolean-RWPC) without retraining
across:
  - Team sizes: N = 4 (1+3), N = 6 (1+5), N = 8 (1+7)
  - Obstacle densities in 4.0m x 4.0m:
      D1 (14 target pillars, gap >= 0.46 m)
      D2 (20 target pillars, gap >= 0.40 m)
      D3 (26 target pillars, gap >= 0.36 m)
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
from het_env import HetEnvConfig, HetLosEnv, HetObsGraph, MAX_RECTS  # noqa: E402
from lgg_minimal_env import LggMinimalEnv  # noqa: E402
from eval_render_het import draw_obstacles  # noqa: E402
from eval_lgg_minimal import rollout_lgg_detailed  # noqa: E402
from test_scaleup import SCALE_COLORS  # noqa: E402
from train_het import summarize_batch  # noqa: E402

STRESS_MAX_CIRCLES = 48


def _make_dense_multi_mixin():
    class DenseMultiMixin:
        def __init__(self, cfg: HetEnvConfig, target_obs: int, min_gap: float,
                     r_min: float, r_max: float):
            super().__init__(cfg)
            self.target_obs = int(target_obs)
            self.min_gap = float(min_gap)
            self.r_min = float(r_min)
            self.r_max = float(r_max)

        def _gen_dense_multi(self, key: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, ObstacleScene]:
            cfg = self.cfg
            L = cfg.area_size
            k1, k2, k2b, k3, k4 = jr.split(key, 5)
            ang = jr.uniform(k1, (), minval=0.0, maxval=2.0 * jnp.pi)
            dir_u = jnp.array([jnp.cos(ang), jnp.sin(ang)])
            perp_u = jnp.array([-dir_u[1], dir_u[0]])

            c_mid = jnp.array([0.5 * L, 0.5 * L])
            c_start = jnp.clip(c_mid - 0.30 * L * dir_u, 0.78, L - 0.78)
            goal = jnp.clip(c_mid + 0.34 * L * dir_u + jr.uniform(k2, (2,), minval=-0.26, maxval=0.26), 0.45, L - 0.45)

            template = jnp.array([
                [0.24, 0.00],
                [-0.12, -0.30],
                [-0.12, 0.30],
                [-0.16, 0.00],
                [-0.44, -0.42],
                [-0.44, 0.42],
                [-0.48, -0.15],
                [-0.48, 0.15],
            ], dtype=jnp.float32)[:self.num_agents]
            pos = c_start[None, :] + template[:, 0:1] * dir_u[None, :] + template[:, 1:2] * perp_u[None, :]
            pos = jnp.clip(pos + jr.uniform(k2b, (self.num_agents, 2), minval=-0.015, maxval=0.015), 0.28, L - 0.28)

            pool_c = jr.uniform(k3, (400, 2), minval=0.28, maxval=L - 0.28)
            pool_r = jr.uniform(k4, (400,), minval=self.r_min, maxval=self.r_max)
            p_m0 = 0.50 * (c_start + goal)
            p_m1 = 0.66 * c_start + 0.34 * goal + 0.22 * perp_u
            p_m2 = 0.34 * c_start + 0.66 * goal - 0.22 * perp_u
            pool_c = pool_c.at[:3].set(jnp.stack([p_m0, p_m1, p_m2], axis=0))

            target_n = self.target_obs
            min_gap = self.min_gap

            def acc_fn(carry, inp):
                ac, ar, av, cnt = carry
                ci, ri = inp
                ok_s = jnp.all(safe_norm(pos - ci[None, :], axis=-1) > (ri + 0.36)) & (safe_norm(c_start - ci) > (ri + 0.72))
                ok_g = safe_norm(goal - ci) > (ri + 0.42)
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
            pos, goal, scene = self._gen_dense_multi(k_sc)
            return self._init_state_from_geom(k_st, pos, goal, scene)

    return DenseMultiMixin


DenseMixin = _make_dense_multi_mixin()


class DenseMultiLggEnv(DenseMixin, LggMinimalEnv):
    pass


class DenseMultiRwpcEnv(DenseMixin, HetLosEnv):
    pass


DENSITY_LEVELS = [
    ("D1: 14 Pillars", 14, 0.46, 0.13, 0.16),
    ("D2: 20 Pillars", 20, 0.40, 0.12, 0.155),
    ("D3: 26 Pillars", 26, 0.36, 0.115, 0.145),
]


def eval_grid(name: str, ckpt_path: Path, env_cls, team_sizes: list[int], episodes: int):
    with ckpt_path.open("rb") as f:
        payload = pickle.load(f)
    base_cfg = HetEnvConfig(**payload.get("env_cfg", {}))
    algo_cfg = HetAlgoConfig(**payload.get("algo_cfg", {}))

    algo = HetLosDgppoAlgo(LggMinimalEnv(base_cfg) if env_cls is DenseMultiLggEnv else HetLosEnv(base_cfg), algo_cfg)
    algo.load(ckpt_path)
    actor_params = algo.actor_state.params

    res = {}
    for n in team_sizes:
        max_steps = 320 if n <= 4 else 380
        gather_rad = 1.15 if n <= 4 else 1.40
        res[n] = {}
        for d_idx, (d_label, n_obs, gap, rmin, rmax) in enumerate(DENSITY_LEVELS):
            sc_cfg = base_cfg._replace(
                scenario="DenseForest", num_agents=n, max_steps=max_steps, team_gather_rad=gather_rad
            )
            env = env_cls(sc_cfg, target_obs=n_obs, min_gap=gap, r_min=rmin, r_max=rmax)
            ekeys = jr.split(jr.PRNGKey(82000 + n * 173 + d_idx * 1009), episodes)
            obs0 = jax.jit(jax.vmap(env.reset))(ekeys)
            placed = float(jnp.mean(jnp.sum(obs0.env_state.scene.circle_valid, axis=-1)))

            collector = algo.build_rollout_collector(env, deterministic=True, record_obs=False)
            eb = collector(actor_params, ekeys)
            st = summarize_batch(eb)
            st["mean_obs"] = placed
            st["min_gap"] = gap
            res[n][d_label] = st
            print(
                f"[{name:14s} N={n} {d_label:14s} placed={placed:4.1f}] "
                f"Joint={st['joint_success']:5.1f}% | Reach={st['reach']:5.1f}% "
                f"| Safe={st['safe_ep']:5.1f}% | RootLoS(ep/step)={st['los_ep']:5.1f}%/{st['los_step']:5.1f}%",
                flush=True,
            )
    return res, base_cfg, algo_cfg


def render_dense_scaleup_visuals(ckpt_lgg: Path, lgg_res: dict, rwpc_res: dict, out_dir: Path):
    with ckpt_lgg.open("rb") as f:
        p_lgg = pickle.load(f)
    base_cfg = HetEnvConfig(**p_lgg.get("env_cfg", {}))
    algo_lgg = HetLosDgppoAlgo(LggMinimalEnv(base_cfg), HetAlgoConfig(**p_lgg.get("algo_cfg", {})))
    algo_lgg.load(ckpt_lgg)

    # Render N=8 across D1, D2, D3
    demos = []
    for d_idx, (d_label, n_obs, gap, rmin, rmax) in enumerate(DENSITY_LEVELS):
        sc_cfg = base_cfg._replace(scenario="DenseForest", num_agents=8, max_steps=380, team_gather_rad=1.40)
        env8 = DenseMultiLggEnv(sc_cfg, target_obs=n_obs, min_gap=gap, r_min=rmin, r_max=rmax)
        chosen = None
        for s in range(410 + d_idx * 30, 425 + d_idx * 30):
            st0, tr = rollout_lgg_detailed(env8, algo_lgg, algo_lgg.actor_state.params, s)
            ok = bool(tr["ever_goal"][-1]) and (not bool(np.any(tr["any_col"]))) and bool(np.all(tr["los_ok"]))
            if ok:
                chosen = (d_label, st0, tr)
                break
            if chosen is None and bool(tr["ever_goal"][-1]):
                chosen = (d_label, st0, tr)
        if chosen is None:
            st0, tr = rollout_lgg_detailed(env8, algo_lgg, algo_lgg.actor_state.params, 410 + d_idx * 30)
            chosen = (d_label, st0, tr)
        demos.append(chosen)

    # Figure: Top row = N=8 trajectories across D1/D2/D3; Bottom row = Joint & Safe/LoS heatmaps/bars
    fig = plt.figure(figsize=(15.8, 9.2), dpi=180)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0], hspace=0.30, wspace=0.24)

    for col, (d_label, st0, tr) in enumerate(demos):
        ax = fig.add_subplot(gs[0, col])
        draw_obstacles(ax, st0.scene, base_cfg.area_size)
        pos_seq = tr["pos"]
        w_seq = tr["w_lgg"]
        T = pos_seq.shape[0]
        goal = st0.goal
        n_placed = int(np.sum(st0.scene.circle_valid))
        goal_frames = np.where(tr["at_goal"])[0]
        t_end = int(min(T - 1, goal_frames[0] + 10)) if len(goal_frames) > 0 else T - 1

        ax.add_patch(patches.Circle(goal, base_cfg.goal_radius, facecolor="#FEF3C7",
                                    edgecolor="#D97706", linestyle="--", linewidth=1.3, alpha=0.85, zorder=1))
        ax.scatter([goal[0]], [goal[1]], marker="*", s=170, color="#DC2626", zorder=6)

        p_end = pos_seq[t_end]
        w_end = 0.5 * (w_seq[t_end] + w_seq[t_end].T)
        for i in range(8):
            lbl = "L0" if i == 0 else f"F{i}"
            ax.plot(pos_seq[:t_end + 1, i, 0], pos_seq[:t_end + 1, i, 1],
                    color=SCALE_COLORS[i], linewidth=2.0 if i == 0 else 1.35,
                    alpha=0.88, zorder=3, label=lbl if col == 0 else None)
            ax.scatter([pos_seq[0, i, 0]], [pos_seq[0, i, 1]], marker="s", s=24,
                       color=SCALE_COLORS[i], edgecolor="#0F172A", linewidth=0.6, zorder=5)
            ax.add_patch(patches.Circle(p_end[i], base_cfg.car_radius, facecolor=SCALE_COLORS[i],
                                        edgecolor="#0F172A", linewidth=0.9, alpha=0.92, zorder=6))
        for u in range(8):
            for v in range(u + 1, 8):
                if w_end[u, v] > 0.12:
                    ax.plot([p_end[u, 0], p_end[v, 0]], [p_end[u, 1], p_end[v, 1]],
                            color="#16A34A", linewidth=1.3, alpha=0.85, zorder=5)

        safe_ok = not bool(np.any(tr["any_col"]))
        los_ok = bool(np.all(tr["los_ok"]))
        reach_ok = bool(tr["ever_goal"][-1])
        ax.set_title(
            f"N=8 @ {d_label} (n={n_placed})\nReach={'YES' if reach_ok else 'NO'} | Safe={'100%' if safe_ok else 'COL'} | LoS={'100%' if los_ok else 'DROP'}",
            fontsize=9.6, fontweight="bold", pad=6,
        )
        ax.set_xlabel("x (m)", fontsize=8.8)
        if col == 0:
            ax.set_ylabel("y (m)", fontsize=8.8)
            ax.legend(loc="upper left", ncol=2, fontsize=7.0, framealpha=0.9)

    # Bottom row: 3 bar-line panels (one per team size N=4, N=6, N=8) comparing LGG vs RWPC
    d_labels = [d[0] for d in DENSITY_LEVELS]
    x = np.arange(len(d_labels))
    w_bar = 0.34
    for col, n in enumerate([4, 6, 8]):
        ax = fig.add_subplot(gs[1, col])
        lgg_j = [lgg_res[n][dl]["joint_success"] for dl in d_labels]
        rwpc_j = [rwpc_res[n][dl]["joint_success"] for dl in d_labels]
        lgg_r = [lgg_res[n][dl]["reach"] for dl in d_labels]
        rwpc_r = [rwpc_res[n][dl]["reach"] for dl in d_labels]

        b1 = ax.bar(x - w_bar / 2, lgg_j, width=w_bar, color="#2563EB", alpha=0.9, label="LGG Joint %" if col == 0 else None)
        b2 = ax.bar(x + w_bar / 2, rwpc_j, width=w_bar, color="#64748B", alpha=0.85, label="RWPC Joint %" if col == 0 else None)
        ax.plot(x - w_bar / 2, lgg_r, "o--", color="#D97706", linewidth=1.6, label="LGG Reach %" if col == 0 else None)
        ax.plot(x + w_bar / 2, rwpc_r, "s:", color="#0F172A", linewidth=1.4, label="RWPC Reach %" if col == 0 else None)

        for rect in b1:
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8, f"{rect.get_height():.0f}%",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1D4ED8")
        for rect in b2:
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.8, f"{rect.get_height():.0f}%",
                    ha="center", va="bottom", fontsize=7.6, color="#334155")

        ax.set_xticks(x)
        ax.set_xticklabels(["14 Pillars\n(0.46m)", "20 Pillars\n(0.40m)", "26 Pillars\n(0.36m)"], fontsize=8.4)
        ax.set_ylim(0, 114)
        ax.grid(True, axis="y", linestyle=":", alpha=0.55)
        ax.set_title(f"Team Size N = {n} (1 Leader + {n - 1} Blind Followers)", fontsize=9.8, fontweight="bold")
        if col == 0:
            ax.set_ylabel("Episode Rate (%)", fontsize=9.0)
            ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    fig.suptitle("Multi-Robot (N=4, 6, 8) Zero-Shot Generalization in Denser Scattered Obstacle Fields",
                 fontsize=12.0, fontweight="bold", y=0.98)
    png_path = out_dir / "dense_scaleup_3x3.png"
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    # Animated GIF of N=8 across D1, D2, D3
    T = demos[0][2]["pos"].shape[0]
    frame_ids = list(range(0, T, 5))
    if frame_ids[-1] != T - 1:
        frame_ids.append(T - 1)
    pil_frames = []
    for k in frame_ids:
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.5), dpi=115)
        for col, (d_label, st0, tr) in enumerate(demos):
            ax = axes[col]
            draw_obstacles(ax, st0.scene, base_cfg.area_size)
            pos_k = tr["pos"][k]
            psi_k = tr["psi"][k]
            w_k = 0.5 * (tr["w_lgg"][k] + tr["w_lgg"][k].T)
            goal = st0.goal
            n_placed = int(np.sum(st0.scene.circle_valid))
            ax.add_patch(patches.Circle(goal, base_cfg.goal_radius, facecolor="#FEF3C7",
                                        edgecolor="#D97706", linestyle="--", linewidth=1.2, zorder=1))
            ax.scatter([goal[0]], [goal[1]], marker="*", s=155, color="#DC2626", zorder=6)
            for i in range(8):
                ax.plot(tr["pos"][:k + 1, i, 0], tr["pos"][:k + 1, i, 1],
                        color=SCALE_COLORS[i], linewidth=1.2, alpha=0.55, zorder=2)
            for u in range(8):
                for v in range(u + 1, 8):
                    w_uv = float(w_k[u, v])
                    if w_uv > 0.08:
                        ok_e = bool(tr["e_los"][k, u, v])
                        ax.plot([pos_k[u, 0], pos_k[v, 0]], [pos_k[u, 1], pos_k[v, 1]],
                                color="#16A34A" if ok_e else "#DC2626",
                                linewidth=0.7 + 1.8 * w_uv,
                                alpha=float(np.clip(0.2 + 0.75 * w_uv, 0.2, 0.95)), zorder=4)
            for i in range(8):
                ax.add_patch(patches.Circle(pos_k[i], base_cfg.car_radius, facecolor=SCALE_COLORS[i],
                                            edgecolor="#0F172A", linewidth=0.9, zorder=5))
                hx = pos_k[i, 0] + 0.14 * np.cos(psi_k[i])
                hy = pos_k[i, 1] + 0.14 * np.sin(psi_k[i])
                ax.plot([pos_k[i, 0], hx], [pos_k[i, 1], hy], color="#0F172A", linewidth=1.1, zorder=6)
            ax.set_title(f"N=8 @ {d_label} (n={n_placed}) | t={k * base_cfg.dt:4.1f}s", fontsize=9.1, fontweight="bold")
            ax.set_xticks([0, 1, 2, 3, 4])
            ax.set_yticks([0, 1, 2, 3, 4])
        fig.suptitle("N=8 (1 Leader + 7 Blind Followers) Navigating Increasingly Dense Scattered Pillars",
                     fontsize=10.3, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        pil_frames.append(Image.fromarray(rgb))
        plt.close(fig)

    gif_path = out_dir / "dense_scaleup_n8_demo.gif"
    pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:], duration=85, loop=0, optimize=False)
    print(f"Saved dense scale-up visuals -> {png_path} and {gif_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--out-dir", type=str, default=str(_HERE / "dense_scaleup_outputs"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_lgg = _HERE / "runs" / "lgg_minimal_s0" / "checkpoints" / "best" / "checkpoint.pkl"
    ckpt_rwpc = _HERE / "runs" / "het_los_dgppo_s0" / "checkpoints" / "best" / "checkpoint.pkl"

    team_sizes = [4, 6, 8]
    lgg_res, _, _ = eval_grid("LGG-Minimalist", ckpt_lgg, DenseMultiLggEnv, team_sizes, args.episodes)
    rwpc_res, _, _ = eval_grid("Boolean-RWPC", ckpt_rwpc, DenseMultiRwpcEnv, team_sizes, args.episodes)

    with (out_dir / "dense_scaleup_summary.json").open("w") as f:
        json.dump({"LGG-Minimalist": lgg_res, "Boolean-RWPC": rwpc_res}, f, indent=2)

    render_dense_scaleup_visuals(ckpt_lgg, lgg_res, rwpc_res, out_dir)


if __name__ == "__main__":
    main()
