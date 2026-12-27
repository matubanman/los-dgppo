"""Zero-Shot Multi-Robot Scale-Up Test (N = 4 -> 6 -> 8) for LGG-Het-DGPPO & Het-LoS-DGPPO.

Tests the exact N=4 trained checkpoints (no retraining!) on larger teams (N=6 and N=8,
i.e., 1 Leader + 5 or 7 anonymous blind followers) across DenseForest, DoubleBend, and CulDeSacT.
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
from het_env import HetEnvConfig, HetLosEnv, MAX_CIRCLES, MAX_RECTS  # noqa: E402
from lgg_minimal_env import LggMinimalEnv  # noqa: E402
from eval_render_het import draw_obstacles, rollout_single_detailed  # noqa: E402
from eval_lgg_minimal import rollout_lgg_detailed  # noqa: E402
from train_het import summarize_batch  # noqa: E402


SCALE_COLORS = [
    "#D97706", "#2563EB", "#059669", "#7C3AED",
    "#DB2777", "#0891B2", "#65A30D", "#EA580C",
]


def _make_multi_start_mixin():
    """Shared multi-agent (up to N=8) start-formation generators."""

    class MultiStartMixin:
        def _gen_dense_forest(self, key: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, ObstacleScene]:
            cfg = self.cfg
            L = cfg.area_size
            k1, k2, k2b, k3, k4 = jr.split(key, 5)
            ang = jr.uniform(k1, (), minval=0.0, maxval=2.0 * jnp.pi)
            dir_u = jnp.array([jnp.cos(ang), jnp.sin(ang)])
            perp_u = jnp.array([-dir_u[1], dir_u[0]])

            c_mid = jnp.array([0.5 * L, 0.5 * L])
            c_start = jnp.clip(c_mid - 0.30 * L * dir_u, 0.78, L - 0.78)
            goal = jnp.clip(c_mid + 0.34 * L * dir_u + jr.uniform(k2, (2,), minval=-0.28, maxval=0.28), 0.45, L - 0.45)

            # Up to 8 robots in compact 2-row staggered formation behind Leader 0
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

            pool_c = jr.uniform(k3, (80, 2), minval=0.35, maxval=L - 0.35)
            pool_r = jr.uniform(k4, (80,), minval=0.13, maxval=0.18)
            p_m0 = 0.50 * (c_start + goal)
            p_m1 = 0.66 * c_start + 0.34 * goal + 0.22 * perp_u
            p_m2 = 0.34 * c_start + 0.66 * goal - 0.22 * perp_u
            pool_c = pool_c.at[:3].set(jnp.stack([p_m0, p_m1, p_m2], axis=0))

            def acc_fn(carry, inp):
                ac, ar, av, cnt = carry
                ci, ri = inp
                ok_s = jnp.all(safe_norm(pos - ci[None, :], axis=-1) > (ri + 0.36)) & (safe_norm(c_start - ci) > (ri + 0.72))
                ok_g = safe_norm(goal - ci) > (ri + 0.45)
                ds = safe_norm(ac - ci[None, :], axis=-1)
                ok_sep = jnp.all(jnp.where(av, ds > (ar + ri + 0.52), True))
                take = ok_s & ok_g & ok_sep & (cnt < 12)
                sl = jnp.minimum(cnt, MAX_CIRCLES - 1)
                return (
                    jnp.where(take, ac.at[sl].set(ci), ac),
                    jnp.where(take, ar.at[sl].set(ri), ar),
                    jnp.where(take, av.at[sl].set(True), av),
                    cnt + take.astype(jnp.int32),
                ), None

            init_c = (
                jnp.full((MAX_CIRCLES, 2), -100.0, dtype=jnp.float32),
                jnp.zeros((MAX_CIRCLES,), dtype=jnp.float32),
                jnp.zeros((MAX_CIRCLES,), dtype=bool),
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

        def _gen_double_bend(self, key: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, ObstacleScene]:
            cfg = self.cfg
            L = cfg.area_size
            k1, k2, k3, k4 = jr.split(key, 4)
            flip_x = jr.bernoulli(k1, 0.5)
            flip_y = jr.bernoulli(k2, 0.5)

            b1_c = jnp.array([1.35, 1.42])
            b1_wh = jnp.array([2.70, 0.24])
            b2_c = jnp.array([2.65, 2.58])
            b2_wh = jnp.array([2.70, 0.24])

            base_pos = jnp.array([
                [1.82, 0.72],
                [1.46, 0.46],
                [1.44, 0.94],
                [1.12, 0.68],
                [0.82, 0.42],
                [0.80, 0.96],
                [0.48, 0.52],
                [0.46, 0.88],
            ], dtype=jnp.float32)[:self.num_agents]
            base_goal = jnp.array([0.85, 3.38], dtype=jnp.float32) + jr.uniform(k3, (2,), minval=-0.16, maxval=0.16)

            def mir(p):
                px = jnp.where(flip_x, L - p[..., 0], p[..., 0])
                py = jnp.where(flip_y, L - p[..., 1], p[..., 1])
                return jnp.stack([px, py], axis=-1)

            pos = mir(base_pos) + jr.uniform(k4, (self.num_agents, 2), minval=-0.015, maxval=0.015)
            goal = mir(base_goal)
            rc = jnp.full((MAX_RECTS, 2), -100.0, dtype=jnp.float32).at[0].set(mir(b1_c)).at[1].set(mir(b2_c))
            rw = jnp.zeros((MAX_RECTS, 2), dtype=jnp.float32).at[0].set(b1_wh).at[1].set(b2_wh)
            rv = jnp.zeros((MAX_RECTS,), dtype=bool).at[0].set(True).at[1].set(True)
            t1 = mir(jnp.array([2.70, 1.42]))
            t2 = mir(jnp.array([1.30, 2.58]))
            cc = jnp.full((MAX_CIRCLES, 2), -100.0, dtype=jnp.float32).at[0].set(t1).at[1].set(t2)
            cr = jnp.zeros((MAX_CIRCLES,), dtype=jnp.float32).at[0].set(0.125).at[1].set(0.125)
            cv = jnp.zeros((MAX_CIRCLES,), dtype=bool).at[0].set(True).at[1].set(True)

            scene = ObstacleScene(
                circle_centers=cc, circle_radii=cr, circle_valid=cv,
                rect_centers=rc, rect_wh=rw, rect_theta=jnp.zeros((MAX_RECTS,), dtype=jnp.float32),
                rect_valid=rv, area_size=jnp.asarray(L, dtype=jnp.float32), include_boundary_walls=True,
            )
            return pos, goal, scene

        def _gen_culdesac_t(self, key: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, ObstacleScene]:
            cfg = self.cfg
            L = cfg.area_size
            k1, k2, k3 = jr.split(key, 3)
            go_left = jr.bernoulli(k1, 0.5)

            rc = jnp.full((MAX_RECTS, 2), -100.0, dtype=jnp.float32)
            rw = jnp.zeros((MAX_RECTS, 2), dtype=jnp.float32)
            rc = rc.at[0].set(jnp.array([0.72, 1.55])).at[1].set(jnp.array([3.28, 1.55])).at[2].set(jnp.array([2.00, 2.78]))
            rw = rw.at[0].set(jnp.array([1.44, 0.24])).at[1].set(jnp.array([1.44, 0.24])).at[2].set(jnp.array([1.84, 0.24]))
            rv = jnp.array([True, True, True, False])

            cc = jnp.full((MAX_CIRCLES, 2), -100.0, dtype=jnp.float32)
            cr = jnp.zeros((MAX_CIRCLES,), dtype=jnp.float32)
            cc = cc.at[0].set(jnp.array([1.08, 2.78])).at[1].set(jnp.array([2.92, 2.78]))
            cc = cc.at[2].set(jnp.array([1.44, 1.55])).at[3].set(jnp.array([2.56, 1.55]))
            cr = cr.at[:4].set(0.125)
            cv = jnp.zeros((MAX_CIRCLES,), dtype=bool).at[:4].set(True)

            pos = jnp.array([
                [2.00, 1.08],
                [1.66, 0.84],
                [2.34, 0.84],
                [2.00, 0.72],
                [1.36, 0.54],
                [2.64, 0.54],
                [1.76, 0.42],
                [2.24, 0.42],
            ], dtype=jnp.float32)[:self.num_agents] + jr.uniform(k2, (self.num_agents, 2), minval=-0.015, maxval=0.015)
            gx = jnp.where(go_left, 1.45, 2.55)
            goal = jnp.array([gx, 3.48], dtype=jnp.float32) + jr.uniform(k3, (2,), minval=-0.12, maxval=0.12)

            scene = ObstacleScene(
                circle_centers=cc, circle_radii=cr, circle_valid=cv,
                rect_centers=rc, rect_wh=rw, rect_theta=jnp.zeros((MAX_RECTS,), dtype=jnp.float32),
                rect_valid=rv, area_size=jnp.asarray(L, dtype=jnp.float32), include_boundary_walls=True,
            )
            return pos, goal, scene

    return MultiStartMixin


Mixin = _make_multi_start_mixin()


class ScaleUpLggEnv(Mixin, LggMinimalEnv):
    pass


class ScaleUpRwpcEnv(Mixin, HetLosEnv):
    pass


def eval_model_scaleup(name: str, ckpt_path: Path, env_cls, team_sizes: list[int], episodes: int):
    with ckpt_path.open("rb") as f:
        payload = pickle.load(f)
    base_env_cfg = HetEnvConfig(**payload.get("env_cfg", {}))
    algo_cfg = HetAlgoConfig(**payload.get("algo_cfg", {}))

    # Load N=4 trained params once (parameter-shared anonymous follower policy works for any N!)
    init_env = env_cls(base_env_cfg)
    algo = HetLosDgppoAlgo(init_env, algo_cfg)
    algo.load(ckpt_path)
    actor_params = algo.actor_state.params

    scenarios = ["DenseForest", "DoubleBend", "CulDeSacT"]
    out = {}
    for n in team_sizes:
        max_steps = 320 if n <= 4 else 380
        gather_rad = 1.15 if n <= 4 else 1.38
        out[n] = {}
        for idx, sc in enumerate(scenarios):
            sc_cfg = base_env_cfg._replace(
                scenario=sc, num_agents=n, max_steps=max_steps, team_gather_rad=gather_rad
            )
            sc_env = env_cls(sc_cfg)
            collector = algo.build_rollout_collector(sc_env, deterministic=True, record_obs=False)
            ekeys = jr.split(jr.PRNGKey(90000 + n * 131 + idx * 997), episodes)
            eb = collector(actor_params, ekeys)
            st = summarize_batch(eb)
            out[n][sc] = st
            print(
                f"[{name:14s} N={n} {sc:12s}] Joint={st['joint_success']:5.1f}% | Reach={st['reach']:5.1f}% "
                f"| Safe={st['safe_ep']:5.1f}% | RootLoS(ep/step)={st['los_ep']:5.1f}%/{st['los_step']:5.1f}% "
                f"| Inv={st['acyc_step']:6.2f}%",
                flush=True,
            )
        out[n]["Mean"] = {
            k: float(np.mean([out[n][s][k] for s in scenarios]))
            for k in out[n]["DenseForest"].keys()
        }
        print(
            f"--> [{name:14s} N={n} MEAN] Joint={out[n]['Mean']['joint_success']:5.1f}% "
            f"(Reach={out[n]['Mean']['reach']:5.1f}% Safe={out[n]['Mean']['safe_ep']:5.1f}% "
            f"RootLoS={out[n]['Mean']['los_ep']:5.1f}%/{out[n]['Mean']['los_step']:5.1f}%)",
            flush=True,
        )
    return out, base_env_cfg, algo_cfg


def render_n8_figure_and_gif(ckpt_lgg: Path, ckpt_rwpc: Path, out_dir: Path):
    with ckpt_lgg.open("rb") as f:
        p_lgg = pickle.load(f)
    cfg_lgg = HetEnvConfig(**p_lgg.get("env_cfg", {}))._replace(num_agents=8, max_steps=380, team_gather_rad=1.38)
    algo_lgg = HetLosDgppoAlgo(ScaleUpLggEnv(cfg_lgg._replace(num_agents=4)), HetAlgoConfig(**p_lgg.get("algo_cfg", {})))
    algo_lgg.load(ckpt_lgg)

    scenarios = [
        ("DenseForest", "1. Dense Forest (N=8)"),
        ("DoubleBend", "2. Double-90° S-Corridor (N=8)"),
        ("CulDeSacT", "3. Blind T-Junction (N=8)"),
    ]
    demos = []
    for idx, (sc_key, sc_label) in enumerate(scenarios):
        sc_env = ScaleUpLggEnv(cfg_lgg._replace(scenario=sc_key))
        chosen = None
        for s in range(300 + idx * 20, 316 + idx * 20):
            st0, tr = rollout_lgg_detailed(sc_env, algo_lgg, algo_lgg.actor_state.params, s)
            ok = bool(tr["ever_goal"][-1]) and (not bool(np.any(tr["any_col"]))) and bool(np.all(tr["los_ok"]))
            if ok:
                chosen = (sc_label, st0, tr)
                break
        if chosen is None:
            st0, tr = rollout_lgg_detailed(sc_env, algo_lgg, algo_lgg.actor_state.params, 300 + idx * 20)
            chosen = (sc_label, st0, tr)
        demos.append(chosen)

    # Static 3-panel N=8 figure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=180)
    for col, (sc_title, st0, tr) in enumerate(demos):
        ax = axes[col]
        draw_obstacles(ax, st0.scene, cfg_lgg.area_size)
        pos_seq = tr["pos"]
        w_seq = tr["w_lgg"]
        T = pos_seq.shape[0]
        goal = st0.goal
        goal_frames = np.where(tr["at_goal"])[0]
        t_end = int(min(T - 1, goal_frames[0] + 10)) if len(goal_frames) > 0 else T - 1
        t_mid = max(1, int(0.45 * t_end))

        ax.add_patch(patches.Circle(goal, cfg_lgg.goal_radius, facecolor="#FEF3C7", edgecolor="#D97706",
                                    linestyle="--", linewidth=1.3, alpha=0.85, zorder=1))
        ax.scatter([goal[0]], [goal[1]], marker="*", s=175, color="#DC2626", zorder=6)

        p_mid = pos_seq[t_mid]
        w_mid = 0.5 * (w_seq[t_mid] + w_seq[t_mid].T)
        for u in range(8):
            for v in range(u + 1, 8):
                if w_mid[u, v] > 0.12:
                    ax.plot([p_mid[u, 0], p_mid[v, 0]], [p_mid[u, 1], p_mid[v, 1]],
                            color="#0EA5E9", linestyle="--", linewidth=1.2, alpha=0.65, zorder=4)

        p_end = pos_seq[t_end]
        w_end = 0.5 * (w_seq[t_end] + w_seq[t_end].T)
        for i in range(8):
            lbl = "L0 (Leader)" if i == 0 else f"F{i}"
            ax.plot(pos_seq[:t_end + 1, i, 0], pos_seq[:t_end + 1, i, 1],
                    color=SCALE_COLORS[i], linewidth=2.0 if i == 0 else 1.35,
                    alpha=0.88, zorder=3, label=lbl if col == 0 else None)
            ax.scatter([pos_seq[0, i, 0]], [pos_seq[0, i, 1]], marker="s", s=24,
                       color=SCALE_COLORS[i], edgecolor="#0F172A", linewidth=0.6, zorder=5)
            ax.add_patch(patches.Circle(p_end[i], cfg_lgg.car_radius, facecolor=SCALE_COLORS[i],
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
            f"{sc_title}\nReach={'YES' if reach_ok else 'NO'} | Safe={'100%' if safe_ok else 'COL'} | RootLoS={'100%' if los_ok else 'DROP'}",
            fontsize=9.8, fontweight="bold", pad=6,
        )
        ax.set_xlabel("x (m)", fontsize=9)
        if col == 0:
            ax.set_ylabel("y (m)", fontsize=9)
            ax.legend(loc="upper left", ncol=2, fontsize=7.0, framealpha=0.9)

    fig.suptitle("Zero-Shot Multi-Robot Scale-Up to N=8 (1 Leader + 7 Blind Followers, Trained Only on N=4)",
                 fontsize=11.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = out_dir / "scaleup_n8_3scenes.png"
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    # Animated GIF
    T = demos[0][2]["pos"].shape[0]
    frame_ids = list(range(0, T, 5))
    if frame_ids[-1] != T - 1:
        frame_ids.append(T - 1)
    pil_frames = []
    for k in frame_ids:
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.5), dpi=115)
        for col, (sc_title, st0, tr) in enumerate(demos):
            ax = axes[col]
            draw_obstacles(ax, st0.scene, cfg_lgg.area_size)
            pos_k = tr["pos"][k]
            psi_k = tr["psi"][k]
            w_k = 0.5 * (tr["w_lgg"][k] + tr["w_lgg"][k].T)
            goal = st0.goal
            ax.add_patch(patches.Circle(goal, cfg_lgg.goal_radius, facecolor="#FEF3C7",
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
                ax.add_patch(patches.Circle(pos_k[i], cfg_lgg.car_radius, facecolor=SCALE_COLORS[i],
                                            edgecolor="#0F172A", linewidth=0.9, zorder=5))
                hx = pos_k[i, 0] + 0.14 * np.cos(psi_k[i])
                hy = pos_k[i, 1] + 0.14 * np.sin(psi_k[i])
                ax.plot([pos_k[i, 0], hx], [pos_k[i, 1], hy], color="#0F172A", linewidth=1.1, zorder=6)
            ax.set_title(f"{sc_title} | t={k * cfg_lgg.dt:4.1f}s", fontsize=9.2, fontweight="bold")
            ax.set_xticks([0, 1, 2, 3, 4])
            ax.set_yticks([0, 1, 2, 3, 4])
        fig.suptitle("Zero-Shot Scale-Up N=8 (LGG-Het-DGPPO, Zero Comm, Zero Online Filter)",
                     fontsize=10.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        pil_frames.append(Image.fromarray(rgb))
        plt.close(fig)

    gif_path = out_dir / "scaleup_n8_demo.gif"
    pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:], duration=85, loop=0, optimize=False)
    print(f"Saved N=8 visuals -> {png_path} and {gif_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--out-dir", type=str, default=str(_HERE / "scaleup_outputs"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_lgg = _HERE / "runs" / "lgg_minimal_s0" / "checkpoints" / "best" / "checkpoint.pkl"
    ckpt_rwpc = _HERE / "runs" / "het_los_dgppo_s0" / "checkpoints" / "best" / "checkpoint.pkl"

    team_sizes = [4, 6, 8]
    lgg_res, _, _ = eval_model_scaleup("LGG-Minimalist", ckpt_lgg, ScaleUpLggEnv, team_sizes, args.episodes)
    rwpc_res, _, _ = eval_model_scaleup("Boolean-RWPC", ckpt_rwpc, ScaleUpRwpcEnv, team_sizes, args.episodes)

    with (out_dir / "scaleup_summary.json").open("w") as f:
        json.dump({"LGG-Minimalist": lgg_res, "Boolean-RWPC": rwpc_res}, f, indent=2)

    render_n8_figure_and_gif(ckpt_lgg, ckpt_rwpc, out_dir)


if __name__ == "__main__":
    main()
