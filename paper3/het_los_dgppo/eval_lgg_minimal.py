"""Closed-Loop Evaluation & Visualization for Theoretical Minimalist LGG-Het-DGPPO."""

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

from eval_render_het import AGENT_COLORS, AGENT_LABELS, draw_obstacles  # noqa: E402
from het_algo import HetAlgoConfig, HetLosDgppoAlgo  # noqa: E402
from het_env import HetEnvConfig, extract_dual_waypoints_world  # noqa: E402
from lgg_minimal_env import LggMinimalEnv  # noqa: E402
from train_het import summarize_batch  # noqa: E402


def rollout_lgg_detailed(env: LggMinimalEnv, algo: HetLosDgppoAlgo, actor_params, seed: int):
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
            pos=st.pos, psi=st.psi, w_lgg=st.w_lgg, e_los=st.e_los,
            heads=heads, wp1=wp1, wp2=wp2,
            any_col=info["any_collision"], los_ok=info["los_connected"],
            equiv_ok=info["cycle_free"], at_goal=info["all_at_goal"],
            ever_goal=info["all_ever_reached"],
        )
        return ng, rec

    _, traj = jax.lax.scan(step_fn, graph, step_keys)
    return jax.device_get(graph.env_state), jax.device_get(traj)


def render_lgg_3scenes(demos: list[tuple[str, object, dict]], cfg: HetEnvConfig, out_png: Path):
    fig = plt.figure(figsize=(15.8, 9.4), dpi=180)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.42, 1.0], hspace=0.29, wspace=0.24)
    dt = cfg.dt

    for col, (sc_title, st0, tr) in enumerate(demos):
        ax = fig.add_subplot(gs[0, col])
        draw_obstacles(ax, st0.scene, cfg.area_size)
        pos_seq = tr["pos"]
        w_seq = tr["w_lgg"]
        T = pos_seq.shape[0]
        goal = st0.goal

        goal_frames = np.where(tr["at_goal"])[0]
        t_end = int(min(T - 1, goal_frames[0] + 12)) if len(goal_frames) > 0 else T - 1
        t_mid = max(1, int(0.45 * t_end))

        ax.add_patch(patches.Circle(goal, cfg.goal_radius, facecolor="#FEF3C7", edgecolor="#D97706",
                                    linestyle="--", linewidth=1.4, alpha=0.85, zorder=1))
        ax.scatter([goal[0]], [goal[1]], marker="*", s=185, color="#DC2626", zorder=6, label="Goal (L0 only)")

        # Mid-episode active Smooth Gabriel subgraph snapshot
        p_mid = pos_seq[t_mid]
        w_mid = 0.5 * (w_seq[t_mid] + w_seq[t_mid].T)
        for u in range(cfg.num_agents):
            for v in range(u + 1, cfg.num_agents):
                if w_mid[u, v] > 0.12:
                    ax.plot([p_mid[u, 0], p_mid[v, 0]], [p_mid[u, 1], p_mid[v, 1]],
                            color="#0EA5E9", linestyle="--", linewidth=1.0 + 1.6 * float(w_mid[u, v]),
                            alpha=float(np.clip(w_mid[u, v], 0.25, 0.85)), zorder=4)
            ax.scatter([p_mid[u, 0]], [p_mid[u, 1]], s=44 if u == 0 else 32,
                       marker="D" if u == 0 else "o", color=AGENT_COLORS[u],
                       edgecolor="white", linewidth=0.7, alpha=0.85, zorder=5)

        # Full trajectories + terminal Smooth Gabriel links
        p_end = pos_seq[t_end]
        w_end = 0.5 * (w_seq[t_end] + w_seq[t_end].T)
        for i in range(cfg.num_agents):
            ax.plot(pos_seq[:t_end + 1, i, 0], pos_seq[:t_end + 1, i, 1],
                    color=AGENT_COLORS[i], linewidth=2.2 if i == 0 else 1.7,
                    alpha=0.92, zorder=3, label=AGENT_LABELS[i] if col == 0 else None)
            ax.scatter([pos_seq[0, i, 0]], [pos_seq[0, i, 1]], marker="s", s=35,
                       color=AGENT_COLORS[i], edgecolor="#0F172A", linewidth=0.8, zorder=5)
            ax.add_patch(patches.Circle(p_end[i], cfg.car_radius, facecolor=AGENT_COLORS[i],
                                        edgecolor="#0F172A", linewidth=1.1, alpha=0.92, zorder=6))
        for u in range(cfg.num_agents):
            for v in range(u + 1, cfg.num_agents):
                if w_end[u, v] > 0.12:
                    ax.plot([p_end[u, 0], p_end[v, 0]], [p_end[u, 1], p_end[v, 1]],
                            color="#16A34A", linewidth=1.0 + 1.5 * float(w_end[u, v]),
                            alpha=float(np.clip(w_end[u, v], 0.3, 0.92)), zorder=5)

        safe_ok = not bool(np.any(tr["any_col"]))
        los_ok = bool(np.all(tr["los_ok"]))
        reach_ok = bool(tr["ever_goal"][-1])
        ax.set_title(
            f"{sc_title}\nReach={'YES' if reach_ok else 'NO'} | Safe={'100%' if safe_ok else 'COL'} | RootLoS={'100%' if los_ok else 'DROP'}",
            fontsize=10.0, fontweight="bold", pad=7,
        )
        ax.set_xlabel("x (m)", fontsize=9)
        ax.set_ylabel("y (m)", fontsize=9)
        if col == 0:
            ax.legend(loc="upper left", fontsize=7.6, framealpha=0.9)

        # Bottom panel: Smooth Gabriel weights w_{0,j}^{LGG}(t) in [0, 1] + Root-Bottleneck h5(t)
        ax_b = fig.add_subplot(gs[1, col])
        t_axis = np.arange(T) * dt
        for j in range(1, cfg.num_agents):
            w_0j = 0.5 * (w_seq[:, 0, j] + w_seq[:, j, 0])
            ax_b.plot(t_axis, w_0j, color=AGENT_COLORS[j], linewidth=1.7,
                      label=f"w_LGG(L0, F{j})" if col == 0 else None)
        ax_b.plot(t_axis, np.max(tr["heads"][:, :, -1], axis=1), color="#0F172A", linestyle="--",
                  linewidth=1.5, label="max_i h_root (<=0 => LoS)" if col == 0 else None)
        ax_b.axhline(0.0, color="#DC2626", linestyle=":", linewidth=1.0)
        ax_b.set_ylim(-1.05, 1.12)
        ax_b.set_xlim(0.0, T * dt)
        ax_b.grid(True, linestyle=":", alpha=0.5)
        ax_b.set_xlabel("Time (s)", fontsize=9)
        ax_b.set_ylabel("Smooth Gabriel Weight w_LGG / h_root", fontsize=8.8)
        if col == 0:
            ax_b.legend(loc="lower left", fontsize=7.4, framealpha=0.92)

    fig.suptitle(
        "Theoretical Minimalist LGG-Het-DGPPO (15-Line Stateless Smooth LoS-Gabriel Formula, Zero Boolean RWPC Rules, Zero flow_trace)",
        fontsize=11.6, fontweight="bold", y=0.98,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_lgg_gif(demos: list[tuple[str, object, dict]], cfg: HetEnvConfig, out_gif: Path, stride: int = 4):
    T = demos[0][2]["pos"].shape[0]
    frame_ids = list(range(0, T, stride))
    if frame_ids[-1] != T - 1:
        frame_ids.append(T - 1)

    pil_frames = []
    for k in frame_ids:
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.5), dpi=115)
        for col, (sc_title, st0, tr) in enumerate(demos):
            ax = axes[col]
            draw_obstacles(ax, st0.scene, cfg.area_size)
            pos_k = tr["pos"][k]
            psi_k = tr["psi"][k]
            w_k = 0.5 * (tr["w_lgg"][k] + tr["w_lgg"][k].T)
            goal = st0.goal

            ax.add_patch(patches.Circle(goal, cfg.goal_radius, facecolor="#FEF3C7",
                                        edgecolor="#D97706", linestyle="--", linewidth=1.3, zorder=1))
            ax.scatter([goal[0]], [goal[1]], marker="*", s=160, color="#DC2626", zorder=6)

            for i in range(cfg.num_agents):
                ax.plot(tr["pos"][:k + 1, i, 0], tr["pos"][:k + 1, i, 1],
                        color=AGENT_COLORS[i], linewidth=1.5, alpha=0.6, zorder=2)

            # Draw Smooth LoS-Gabriel links with continuous thickness & opacity proportional to w_{uv}^{LGG}
            for u in range(cfg.num_agents):
                for v in range(u + 1, cfg.num_agents):
                    w_uv = float(w_k[u, v])
                    if w_uv > 0.08:
                        ok_e = bool(tr["e_los"][k, u, v])
                        ax.plot([pos_k[u, 0], pos_k[v, 0]], [pos_k[u, 1], pos_k[v, 1]],
                                color="#16A34A" if ok_e else "#DC2626",
                                linewidth=0.7 + 2.0 * w_uv,
                                alpha=float(np.clip(0.2 + 0.75 * w_uv, 0.2, 0.95)), zorder=4)

            for i in range(cfg.num_agents):
                ax.add_patch(patches.Circle(pos_k[i], cfg.car_radius, facecolor=AGENT_COLORS[i],
                                            edgecolor="#0F172A", linewidth=1.1, zorder=5))
                hx = pos_k[i, 0] + 0.16 * np.cos(psi_k[i])
                hy = pos_k[i, 1] + 0.16 * np.sin(psi_k[i])
                ax.plot([pos_k[i, 0], hx], [pos_k[i, 1], hy], color="#0F172A", linewidth=1.4, zorder=6)
                lbl = "L0" if i == 0 else f"F{i}"
                ax.text(pos_k[i, 0], pos_k[i, 1] + 0.13, lbl, fontsize=7.5, fontweight="bold",
                        ha="center", color="#0F172A", zorder=7)

            n_eff = float(0.5 * np.sum(w_k))
            ax.set_title(f"{sc_title} | t={k * cfg.dt:4.1f}s | LGG-Edges={n_eff:.1f}", fontsize=9.3, fontweight="bold")
            ax.set_xticks([0, 1, 2, 3, 4])
            ax.set_yticks([0, 1, 2, 3, 4])

        fig.suptitle("Theoretical Minimalist LGG-Het-DGPPO (Green Line Thickness = Smooth Gabriel Weight w_LGG in [0,1])",
                     fontsize=10.2, fontweight="bold", y=0.99)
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
                        default=str(_HERE / "runs" / "lgg_minimal_s0" / "checkpoints" / "best" / "checkpoint.pkl"))
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=str(_HERE / "lgg_eval_outputs"))
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if ckpt_path.is_dir():
        ckpt_path = ckpt_path / "checkpoint.pkl"
    with ckpt_path.open("rb") as f:
        payload = pickle.load(f)

    env_cfg = HetEnvConfig(**payload.get("env_cfg", {}))
    algo_cfg = HetAlgoConfig(**payload.get("algo_cfg", {}))

    base_env = LggMinimalEnv(env_cfg)
    algo = HetLosDgppoAlgo(base_env, algo_cfg)
    algo.load(ckpt_path)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        ("DenseForest", "1. Dense 13-Pillar Forest"),
        ("DoubleBend", "2. Double-90° S-Corridor"),
        ("CulDeSacT", "3. Blind T-Junction Cul-de-Sac"),
    ]

    summary = {}
    demos = []
    for idx, (sc_key, sc_label) in enumerate(scenarios):
        sc_env = LggMinimalEnv(env_cfg._replace(scenario=sc_key))
        collector = algo.build_rollout_collector(sc_env, deterministic=True, record_obs=False)
        ekeys = jr.split(jr.PRNGKey(50000 + idx * 1009), args.eval_episodes)
        eb = collector(algo.actor_state.params, ekeys)
        stats = summarize_batch(eb)
        summary[sc_key] = stats
        print(
            f"[{sc_key:12s}] Joint={stats['joint_success']:5.1f}% | Reach={stats['reach']:5.1f}% "
            f"| Hold={stats['hold']:5.1f}% | Safe={stats['safe_ep']:5.1f}% "
            f"| RootLoS(ep/step)={stats['los_ep']:5.1f}%/{stats['los_step']:5.1f}% "
            f"| LGG-Equiv={stats['acyc_step']:6.2f}%",
            flush=True,
        )

        chosen = None
        for cand_s in range(200 + idx * 30, 220 + idx * 30):
            st0, tr = rollout_lgg_detailed(sc_env, algo, algo.actor_state.params, cand_s)
            ok = bool(tr["ever_goal"][-1]) and (not bool(np.any(tr["any_col"]))) and bool(np.all(tr["los_ok"]))
            # Prefer seed where direct L0 link smoothly relaxed < 0.2 during multi-hop relay
            min_w0 = float(np.min(0.5 * (tr["w_lgg"][:, 0, 1:] + tr["w_lgg"][:, 1:, 0])))
            if ok and min_w0 < 0.25:
                chosen = (sc_label, st0, tr)
                break
            if chosen is None and ok:
                chosen = (sc_label, st0, tr)
        if chosen is None:
            st0, tr = rollout_lgg_detailed(sc_env, algo, algo.actor_state.params, 200 + idx * 30)
            chosen = (sc_label, st0, tr)
        demos.append(chosen)

    summary["Mean"] = {
        k: float(np.mean([summary[s[0]][k] for s in scenarios]))
        for k in summary["DenseForest"].keys()
    }
    with (out_dir / "lgg_eval_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    png_path = out_dir / "lgg_minimal_3scenes.png"
    gif_path = out_dir / "lgg_minimal_3scenes_demo.gif"
    render_lgg_3scenes(demos, env_cfg, png_path)
    render_lgg_gif(demos, env_cfg, gif_path)
    print(f"Saved LGG minimalist plots -> {png_path} and {gif_path}", flush=True)


if __name__ == "__main__":
    main()
