#!/usr/bin/env python3
"""CPU-only JAX inference worker for zero-shot LOS-DGPPO deployment in ROS/Gazebo.

Communicates over stdin/stdout JSON-lines so a Python 3.8 ROS Noetic node can query
a Python 3.10+ JAX/Flax policy checkpoint in <0.5 ms per step with zero GPU usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Strictly force CPU execution before importing JAX so concurrent GPU training is untouched
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from los_dgppo.algo.los_dgppo import AlgoConfig, LosDgppoAlgo
from los_dgppo.env.geometry import (
    bounded_degree_euclidean_mst,
    empty_scene,
    point_to_segment_projection,
)
from los_dgppo.env.los_lidar_env import EnvConfig, EnvState, LosLidarEnv


def build_real_lidar_sensor_fn(env: LosLidarEnv):
    """Build JIT-compiled sensor + graph + deterministic actor inference using external Gazebo LiDAR."""
    cfg = env.cfg
    n = env.num_agents
    dummy_scene = empty_scene(1, 1, cfg.area_size, include_boundary_walls=False)

    def sensor_from_real_lidar(
        pos: jnp.ndarray,
        vel: jnp.ndarray,
        tree: jnp.ndarray,
        rel_hits: jnp.ndarray,
        ranges: jnp.ndarray,
        hit_mask: jnp.ndarray,
    ) -> dict:
        ep = pos[None, :, :] - pos[:, None, :]
        ev = vel[None, :, :] - vel[:, None, :]
        eye = jnp.eye(n, dtype=bool)
        dist_ij = jnp.linalg.norm(ep + eye[:, :, None] * 1e-6, axis=-1)
        dist_ij = jnp.where(eye, 1e6, dist_ij)
        in_obs = (~eye) & (dist_ij < cfg.r_sense)

        def per_robot_occlusion(y_i, valid_y, ep_i, obs_i, tree_i):
            has_any_hit = jnp.any(valid_y)

            def per_nbr(e_vec, is_obs_j, is_tree_j):
                lam_all, dseg_all = point_to_segment_projection(y_i, e_vec)
                dseg_masked = jnp.where(valid_y, dseg_all, 1e6)
                b_star = jnp.argmin(dseg_masked)
                min_d = dseg_masked[b_star]
                c_obs = jnp.where(has_any_hit, min_d, cfg.r_lidar)
                c_tilde = jnp.where(is_obs_j, c_obs, jnp.where(is_tree_j, 0.0, cfg.r_lidar))
                lam_star = jnp.where(is_obs_j & has_any_hit, lam_all[b_star], 0.0)
                y_star = y_i[b_star]
                n_occ = jnp.where(
                    (is_obs_j & has_any_hit)[None],
                    y_star - lam_star * e_vec,
                    jnp.zeros((2,), dtype=jnp.float32),
                )
                return c_tilde, lam_star, n_occ, dseg_masked

            return jax.vmap(per_nbr)(ep_i, obs_i, tree_i)

        c_tilde, lam_star, n_occ, dseg_all = jax.vmap(per_robot_occlusion)(
            rel_hits, hit_mask, ep, in_obs, tree
        )

        d_obs = jnp.min(jnp.where(hit_mask, ranges, cfg.r_lidar), axis=-1)
        r_obs_thr = cfg.car_radius + cfg.delta_obs
        h1 = (r_obs_thr - d_obs) / r_obs_thr

        d_col = jnp.min(jnp.where(in_obs, dist_ij, cfg.r_sense), axis=-1)
        r_col_thr = 2.0 * cfg.car_radius + cfg.delta_col
        h2 = (r_col_thr - d_col) / r_col_thr

        d_trunc = jnp.where(in_obs, dist_ij, cfg.r_sense)
        has_tree = jnp.any(tree, axis=-1)
        h3_raw = jnp.max(jnp.where(tree, (d_trunc - cfg.r_los_max) / cfg.r_los_max, -1.0), axis=-1)
        h3 = jnp.where(has_tree, h3_raw, -1.0)

        h4_raw = jnp.max(jnp.where(tree, (cfg.r_los_thr - c_tilde) / cfg.r_los_thr, -1.0), axis=-1)
        h4 = jnp.where(has_tree, h4_raw, -1.0)

        heads_4 = jnp.clip(jnp.stack([h1, h2, h3, h4], axis=-1), -1.5, 1.5)
        return dict(
            rel_hits=rel_hits,
            ranges=ranges,
            hit_mask=hit_mask,
            ep=ep,
            ev=ev,
            dist_ij=dist_ij,
            in_obs=in_obs,
            c_tilde=c_tilde,
            lam_star=lam_star,
            n_occ=n_occ,
            dseg_all=dseg_all,
            heads_4=heads_4,
        )

    def init_tree_from_lidar(
        pos: jnp.ndarray,
        rel_hits: jnp.ndarray,
        ranges: jnp.ndarray,
        hit_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        zero_vel = jnp.zeros_like(pos)
        full_tree = ~jnp.eye(n, dtype=bool)
        sq = sensor_from_real_lidar(pos, zero_vel, full_tree, rel_hits, ranges, hit_mask)
        c_sym = jnp.minimum(sq["c_tilde"], sq["c_tilde"].T)
        valid_los = (~jnp.eye(n, dtype=bool)) & (sq["dist_ij"] <= cfg.r_los_max) & (c_sym >= cfg.r_los_0)
        return bounded_degree_euclidean_mst(pos, valid_los, max_degree=cfg.max_tree_degree)

    def make_graph(pos, vel, goal, tree, rel_hits, ranges, hit_mask):
        sq = sensor_from_real_lidar(pos, vel, tree, rel_hits, ranges, hit_mask)
        st = EnvState(
            pos=pos,
            vel=vel,
            goal=goal,
            tree=tree,
            scene=dummy_scene,
            step_count=jnp.asarray(0, dtype=jnp.int32),
            ever_reached=jnp.zeros((n,), dtype=bool),
        )
        obs_graph = env.build_obs_graph(st, sq)
        return obs_graph, sq["heads_4"]

    return init_tree_from_lidar, make_graph


def main():
    default_ckpt_dir = REPO_ROOT / "pretrained" / "los_dgppo_n4_s0"
    if not default_ckpt_dir.is_dir():
        default_ckpt_dir = REPO_ROOT / "runs" / "RandomClutter" / "los_dgppo_n4_s0"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=str,
        default=str(default_ckpt_dir),
    )
    parser.add_argument("--ckpt", type=str, default="best")
    parser.add_argument("--num-agents", type=int, default=4)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cfg_data = yaml.safe_load((run_dir / "config.yaml").read_text())
    env_kw = dict(cfg_data["env_cfg"])
    for k in ("scenario", "num_agents", "area_size", "max_steps", "n_obs"):
        env_kw.pop(k, None)

    env_cfg = EnvConfig(
        scenario="RandomClutter",
        num_agents=args.num_agents,
        n_obs=8,
        area_size=2.0,
        max_steps=999999,
        **env_kw,
    )
    env = LosLidarEnv(env_cfg)
    algo_cfg = AlgoConfig(**cfg_data["algo_cfg"])
    algo = LosDgppoAlgo(env, algo_cfg)
    algo.load(run_dir / "checkpoints" / args.ckpt)
    actor_params = algo.actor_state.params

    init_tree_fn, make_graph_fn = build_real_lidar_sensor_fn(env)

    @jax.jit
    def jit_init_tree(pos, rel_hits, ranges, hit_mask):
        return init_tree_fn(pos, rel_hits, ranges, hit_mask)

    @jax.jit
    def jit_act(pos, vel, goal, tree, rel_hits, ranges, hit_mask):
        g, heads = make_graph_fn(pos, vel, goal, tree, rel_hits, ranges, hit_mask)
        act = algo.act_deterministic(actor_params, g)
        return jnp.clip(act, -1.0, 1.0), heads

    # Warmup JIT compilation before signaling READY
    n = args.num_agents
    n_rays = env_cfg.n_rays
    z_pos = jnp.zeros((n, 2), dtype=jnp.float32)
    z_rel = jnp.zeros((n, n_rays, 2), dtype=jnp.float32)
    z_rng = jnp.full((n, n_rays), env_cfg.r_lidar, dtype=jnp.float32)
    z_hit = jnp.zeros((n, n_rays), dtype=bool)
    tr0 = jit_init_tree(z_pos, z_rel, z_rng, z_hit)
    a0, _ = jit_act(z_pos, z_pos, z_pos, tr0, z_rel, z_rng, z_hit)
    jax.block_until_ready(a0)

    meta = dict(
        status="READY",
        n_rays=int(env_cfg.n_rays),
        r_lidar=float(env_cfg.r_lidar),
        r_sense=float(env_cfg.r_sense),
        r_los_max=float(env_cfg.r_los_max),
        r_des=float(env_cfg.r_des),
        v_max=float(env_cfg.v_max),
        a_max=float(env_cfg.a_max),
        dt=float(env_cfg.dt),
        goal_radius=float(env_cfg.goal_radius),
    )
    sys.stdout.write(json.dumps(meta) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        pos = jnp.asarray(req["pos"], dtype=jnp.float32)
        rel_hits = jnp.asarray(req["rel_hits"], dtype=jnp.float32)
        ranges = jnp.asarray(req["ranges"], dtype=jnp.float32)
        hit_mask = jnp.asarray(req["hit_mask"], dtype=bool)
        if cmd == "init_tree":
            tree = np.asarray(jit_init_tree(pos, rel_hits, ranges, hit_mask), dtype=bool)
            sys.stdout.write(json.dumps({"tree": tree.tolist()}) + "\n")
            sys.stdout.flush()
        elif cmd == "act":
            vel = jnp.asarray(req["vel"], dtype=jnp.float32)
            goal = jnp.asarray(req["goal"], dtype=jnp.float32)
            tree = jnp.asarray(req["tree"], dtype=bool)
            act, heads = jit_act(pos, vel, goal, tree, rel_hits, ranges, hit_mask)
            sys.stdout.write(
                json.dumps(
                    {
                        "action": np.asarray(act, dtype=np.float32).tolist(),
                        "heads_4": np.asarray(heads, dtype=np.float32).tolist(),
                    }
                )
                + "\n"
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
