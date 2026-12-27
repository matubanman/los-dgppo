"""Closed-Loop Evaluation & Visualization for Trained Het-LoS-DGPPO (Zero Safety Filter)."""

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

from het_algo import HetAlgoConfig, HetLosDgppoAlgo  # noqa: E402
from het_env import HetEnvConfig, HetLosEnv, extract_dual_waypoints_world  # noqa: E402
from train_het import summarize_batch  # noqa: E402


AGENT_COLORS = ["#D97706", "#2563EB", "#059669", "#7C3AED"]
AGENT_LABELS = ["L0 (Leader)", "F1 (Follower)", "F2 (Follower)", "F3 (Follower)"]


def rollout_single_detailed(env: HetLosEnv, algo: HetLosDgppoAlgo, actor_params, seed: int):
    """Run one deterministic closed-loop episode and record full state trajectory for plotting."""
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
            pos=st.pos,
            vel=st.vel,
            psi=st.psi,
            pi_parent=st.pi_parent,
            may_depend=st.may_depend,
            e_los=st.e_los,
            heads=heads,
            wp1=wp1,
            wp2=wp2,
            any_col=info["any_collision"],
            los_ok=info["los_connected"],
            cyc_ok=info["cycle_free"],
            at_goal=info["all_at_goal"],
            ever_goal=info["all_ever_reached"],
        )
        return ng, rec

    final_g, traj = jax.lax.scan(step_fn, graph, step_keys)
    traj_np = jax.device_get(traj)
    st0 = jax.device_get(graph.env_state)
    return st0, traj_np


def compute_tree_depths(pi_seq: np.ndarray) -> np.ndarray:
    """Compute max directed tree hop depth from follower pointers pi_seq (T, N)."""
    T, N = pi_seq.shape
    max_d = np.zeros(T, dtype=np.int32)
    for t in range(T):
        pi = pi_seq[t]
        d_max = 0
        for i in range(1, N):
            cur = i
            hops = 0
            while cur != 0 and hops <= N:
                cur = int(pi[cur])
                hops += 1
            d_max = max(d_max, min(hops, N))
        max_d[t] = d_max
    return max_d


def draw_obstacles(ax, scene, L: float):
    ax.set_xlim(0.0, L)
    ax.set_ylim(0.0, L)
    ax.set_aspect("equal")
    ax.set_facecolor("#F8FAFC")
    # Boundary frame
    ax.add_patch(patches.Rectangle((0, 0), L, L, fill=False, edgecolor="#334155", linewidth=1.8))

    for idx in range(len(scene.rect_valid)):
        if bool(scene.rect_valid[idx]):
            cx, cy = scene.rect_centers[idx]
            w, h = scene.rect_wh[idx]
            th = float(scene.rect_theta[idx]) * 180.0 / np.pi
            rect = patches.Rectangle(
                (cx - 0.5 * w, cy - 0.5 * h), w, h,
                angle=th, rotation_point="center",
                facecolor="#475569", edgecolor="#1E293B", linewidth=1.0, zorder=2,
            )
            ax.add_patch(rect)

    for idx in range(len(scene.circle_valid)):
        if bool(scene.circle_valid[idx]):
            cx, cy = scene.circle_centers[idx]
            r = float(scene.circle_radii[idx])
            circ = patches.Circle(
                (cx, cy), r,
                facecolor="#64748B", edgecolor="#1E293B", linewidth=1.0, zorder=2,
            )
            ax.add_patch(circ)


def render_static_3scenes(demos: list[tuple[str, object, dict]], cfg: HetEnvConfig, out_png: Path):
    fig = plt.figure(figsize=(15.5, 9.2), dpi=180)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.45, 1.0], hspace=0.28, wspace=0.24)
    dt = cfg.dt

    for col, (sc_title, st0, tr) in enumerate(demos):
        ax = fig.add_subplot(gs[0, col])
        draw_obstacles(ax, st0.scene, cfg.area_size)

        pos_seq = tr["pos"]  # (T, N, 2)
        T = pos_seq.shape[0]
        goal = st0.goal

        # Determine effective arrival frame (or end of episode) for crisp snapshot
        goal_frames = np.where(tr["at_goal"])[0]
        t_end = int(min(T - 1, goal_frames[0] + 12)) if len(goal_frames) > 0 else T - 1
        t_mid = max(1, int(0.48 * t_end))

        # Goal zone
        ax.add_patch(patches.Circle(goal, cfg.goal_radius, facecolor="#FEF3C7", edgecolor="#D97706",
                                    linestyle="--", linewidth=1.4, alpha=0.85, zorder=1))
        ax.scatter([goal[0]], [goal[1]], marker="*", s=190, color="#DC2626", zorder=6, label="Goal (L0 only)")

        # Mid-episode active relay tree snapshot
        pi_mid = tr["pi_parent"][t_mid]
        p_mid = pos_seq[t_mid]
        for i in range(1, cfg.num_agents):
            p_idx = int(pi_mid[i])
            ax.plot([p_mid[i, 0], p_mid[p_idx, 0]], [p_mid[i, 1], p_mid[p_idx, 1]],
                    color="#0EA5E9", linestyle="--", linewidth=1.7, alpha=0.75, zorder=4)
            ax.scatter([p_mid[i, 0]], [p_mid[i, 1]], s=34, color=AGENT_COLORS[i], edgecolor="white",
                       linewidth=0.7, alpha=0.8, zorder=5)
        ax.scatter([p_mid[0, 0]], [p_mid[0, 1]], s=48, marker="D", color=AGENT_COLORS[0],
                   edgecolor="white", linewidth=0.8, alpha=0.85, zorder=5)

        # Full trajectories + terminal active tree
        pi_end = tr["pi_parent"][t_end]
        p_end = pos_seq[t_end]
        for i in range(cfg.num_agents):
            ax.plot(pos_seq[:t_end + 1, i, 0], pos_seq[:t_end + 1, i, 1],
                    color=AGENT_COLORS[i], linewidth=2.2 if i == 0 else 1.7,
                    alpha=0.92, zorder=3, label=AGENT_LABELS[i] if col == 0 else None)
            ax.scatter([pos_seq[0, i, 0]], [pos_seq[0, i, 1]], marker="s", s=36,
                       color=AGENT_COLORS[i], edgecolor="#0F172A", linewidth=0.8, zorder=5)
            circ = patches.Circle(p_end[i], cfg.car_radius, facecolor=AGENT_COLORS[i],
                                  edgecolor="#0F172A", linewidth=1.1, alpha=0.92, zorder=6)
            ax.add_patch(circ)
            if i > 0:
                p_idx = int(pi_end[i])
                ax.plot([p_end[i, 0], p_end[p_idx, 0]], [p_end[i, 1], p_end[p_idx, 1]],
                        color="#16A34A", linewidth=2.0, alpha=0.9, zorder=5)

        depths = compute_tree_depths(tr["pi_parent"][:t_end + 1])
        safe_ok = not bool(np.any(tr["any_col"]))
        los_ok = bool(np.all(tr["los_ok"]))
        reach_ok = bool(tr["ever_goal"][-1])
        status = f"Reach={'YES' if reach_ok else 'NO'} | Safe={'100%' if safe_ok else 'COL'} | RootLoS={'100%' if los_ok else 'DROP'} | MaxHop={int(np.max(depths))}"
        ax.set_title(f"{sc_title}\n{status}", fontsize=10.0, fontweight="bold", pad=7)
        ax.set_xlabel("x (m)", fontsize=9)
        ax.set_ylabel("y (m)", fontsize=9)
        if col == 0:
            ax.legend(loc="upper left", fontsize=7.6, framealpha=0.9)

        # Bottom panel: 5-head DGCBF max values & dynamic tree hop depth
        ax_b = fig.add_subplot(gs[1, col])
        t_axis = np.arange(T) * dt
        heads = tr["heads"]  # (T, N, M_c)
        h_names = ["h1 (Obs)", "h2 (Col)", "h3 (Rng)", "h4 (Occ)", "h5 (Root)"]
        h_cols = ["#EF4444", "#F59E0B", "#3B82F6", "#8B5CF6", "#10B981"]
        for m in range(heads.shape[-1]):
            ax_b.plot(t_axis, np.max(heads[:, :, m], axis=1), color=h_cols[m],
                      linewidth=1.4, label=h_names[m] if col == 0 else None)
        ax_b.axhline(0.0, color="#0F172A", linestyle="--", linewidth=1.1, label="DGCBF Boundary 0" if col == 0 else None)
        ax_b.set_ylim(-1.15, 0.35)
        ax_b.set_xlim(0.0, T * dt)
        ax_b.grid(True, linestyle=":", alpha=0.5)
        ax_b.set_xlabel("Time (s)", fontsize=9)
        ax_b.set_ylabel("max_i h_i^(m)", fontsize=9)

        ax_r = ax_b.twinx()
        full_depths = compute_tree_depths(tr["pi_parent"])
        ax_r.step(t_axis, full_depths, where="post", color="#334155", alpha=0.45, linewidth=1.2)
        ax_r.set_ylim(0, cfg.num_agents)
        ax_r.set_yticks(range(1, cfg.num_agents))
        if col == 2:
            ax_r.set_ylabel("Relay Tree Depth (hops)", fontsize=8.5, color="#334155")
        if col == 0:
            ax_b.legend(loc="lower left", ncol=2, fontsize=7.2, framealpha=0.9)

    fig.suptitle(
        "Het-LoS-DGPPO (Pure Heterogeneous RL + 5-Head Root-Bottleneck DGCBF, Zero Wireless Comm, Zero Online Safety Filter)",
        fontsize=12.0, fontweight="bold", y=0.98,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_gif_3scenes(demos: list[tuple[str, object, dict]], cfg: HetEnvConfig, out_gif: Path, stride: int = 4):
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
            pi_k = tr["pi_parent"][k]
            dep_k = tr["may_depend"][k]
            goal = st0.goal

            ax.add_patch(patches.Circle(goal, cfg.goal_radius, facecolor="#FEF3C7",
                                        edgecolor="#D97706", linestyle="--", linewidth=1.3, zorder=1))
            ax.scatter([goal[0]], [goal[1]], marker="*", s=160, color="#DC2626", zorder=6)

            # Leader dual lookahead waypoints (visible ONLY to Leader 0!)
            wp1_k, wp2_k = tr["wp1"][k], tr["wp2"][k]
            ax.scatter([wp1_k[0], wp2_k[0]], [wp1_k[1], wp2_k[1]], marker="x", s=35,
                       color="#D97706", alpha=0.65, zorder=4)

            # Past trails
            for i in range(cfg.num_agents):
                ax.plot(tr["pos"][:k + 1, i, 0], tr["pos"][:k + 1, i, 1],
                        color=AGENT_COLORS[i], linewidth=1.5, alpha=0.6, zorder=2)

            # Escort latches (orange dotted) & active RWPC parent links (green solid)
            for u in range(cfg.num_agents):
                for j in range(1, cfg.num_agents):
                    if u != j and bool(dep_k[u, j]):
                        ax.plot([pos_k[u, 0], pos_k[j, 0]], [pos_k[u, 1], pos_k[j, 1]],
                                color="#F59E0B", linestyle=":", linewidth=1.3, alpha=0.65, zorder=3)
            for i in range(1, cfg.num_agents):
                p_idx = int(pi_k[i])
                ok_edge = bool(tr["e_los"][k, i, p_idx])
                ax.plot([pos_k[i, 0], pos_k[p_idx, 0]], [pos_k[i, 1], pos_k[p_idx, 1]],
                        color="#16A34A" if ok_edge else "#DC2626", linewidth=2.1, alpha=0.9, zorder=4)

            # Robot bodies + instantaneous body-frame heading vectors psi_{i,k}
            for i in range(cfg.num_agents):
                c = patches.Circle(pos_k[i], cfg.car_radius, facecolor=AGENT_COLORS[i],
                                   edgecolor="#0F172A", linewidth=1.1, zorder=5)
                ax.add_patch(c)
                hx = pos_k[i, 0] + 0.16 * np.cos(psi_k[i])
                hy = pos_k[i, 1] + 0.16 * np.sin(psi_k[i])
                ax.plot([pos_k[i, 0], hx], [pos_k[i, 1], hy], color="#0F172A", linewidth=1.4, zorder=6)
                lbl = "L0" if i == 0 else f"F{i}"
                ax.text(pos_k[i, 0], pos_k[i, 1] + 0.13, lbl, fontsize=7.5, fontweight="bold",
                        ha="center", color="#0F172A", zorder=7)

            hop = int(compute_tree_depths(pi_k[None, :])[0])
            ax.set_title(f"{sc_title} | t={k * cfg.dt:4.1f}s | Hops={hop}", fontsize=9.5, fontweight="bold")
            ax.set_xticks([0, 1, 2, 3, 4])
            ax.set_yticks([0, 1, 2, 3, 4])

        fig.suptitle("Het-LoS-DGPPO Closed-Loop Execution (Green: RWPC Parent Link, Dotted: Hysteretic Escort)",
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
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--eval-episodes", type=int, default=64)
    parser.add_argument("--out-dir", type=str, default=str(_HERE / "eval_outputs"))
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if ckpt_path.is_dir():
        ckpt_path = ckpt_path / "checkpoint.pkl"
    with ckpt_path.open("rb") as f:
        payload = pickle.load(f)

    env_cfg = HetEnvConfig(**payload.get("env_cfg", {}))
    algo_cfg = HetAlgoConfig(**payload.get("algo_cfg", {}))

    dummy_env = HetLosEnv(env_cfg)
    algo = HetLosDgppoAlgo(dummy_env, algo_cfg)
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
        sc_env = HetLosEnv(env_cfg._replace(scenario=sc_key))
        collector = algo.build_rollout_collector(sc_env, deterministic=True, record_obs=False)
        ekeys = jr.split(jr.PRNGKey(50000 + idx * 1009), args.eval_episodes)
        eb = collector(algo.actor_state.params, ekeys)
        stats = summarize_batch(eb)
        summary[sc_key] = stats
        print(
            f"[{sc_key:12s}] Joint={stats['joint_success']:5.1f}% | Reach={stats['reach']:5.1f}% "
            f"| Hold={stats['hold']:5.1f}% | Safe={stats['safe_ep']:5.1f}% "
            f"| RootLoS(ep/step)={stats['los_ep']:5.1f}%/{stats['los_step']:5.1f}% "
            f"| Acyclic={stats['acyc_step']:6.2f}%",
            flush=True,
        )

        # Pick a representative seed that exhibits multi-hop relay peeling if available
        chosen = None
        for cand_s in range(200 + idx * 30, 224 + idx * 30):
            st0, tr = rollout_single_detailed(sc_env, algo, algo.actor_state.params, cand_s)
            ok = bool(tr["ever_goal"][-1]) and (not bool(np.any(tr["any_col"]))) and bool(np.all(tr["los_ok"]))
            max_hop = int(np.max(compute_tree_depths(tr["pi_parent"])))
            if ok and max_hop >= 2:
                chosen = (sc_label, st0, tr)
                break
            if chosen is None and ok:
                chosen = (sc_label, st0, tr)
        if chosen is None:
            st0, tr = rollout_single_detailed(sc_env, algo, algo.actor_state.params, 200 + idx * 30)
            chosen = (sc_label, st0, tr)
        demos.append(chosen)

    summary["Mean"] = {
        k: float(np.mean([summary[s[0]][k] for s in scenarios]))
        for k in summary["DenseForest"].keys()
    }
    with (out_dir / "eval_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    png_path = out_dir / "het_rl_3scenes.png"
    gif_path = out_dir / "het_rl_3scenes_demo.gif"
    render_static_3scenes(demos, env_cfg, png_path)
    render_gif_3scenes(demos, env_cfg, gif_path)
    print(f"Saved plots -> {png_path} and {gif_path}", flush=True)


if __name__ == "__main__":
    main()
