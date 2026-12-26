#!/usr/bin/env python3
"""Reproduce IEEE TII Table III & Fig. 7 (Zero-Shot Scaling to Dense Square Formations
N = 16, 25, 36, 49 across 3 seeds) directly from the bundled `pretrained/` checkpoints.

Usage:
  # Full 32-episode 3-seed reproduction matching TII Table III + trajectory export for Fig. 7:
  python -m tii_reproduction.reproduce_table3_scaleup

  # Quick verification on N=16 (8 episodes):
  python -m tii_reproduction.reproduce_table3_scaleup --sizes 16 --episodes 8
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from los_dgppo.env.geometry import ObstacleScene
from los_dgppo.env.los_lidar_env import EnvConfig, LosLidarEnv
from tii_reproduction import scenario_generators as gp
from tii_reproduction.reproduce_table2_four_robot import SEED_CKPTS, eval_seed_ckpt, strict_counts

DEFAULT_SPECS = {
    16: (32, 360, 16),
    25: (32, 440, 16),
    36: (32, 520, 16),
    49: (32, 600, 8),
}


def point_disk_clr_np(pts, dc, dr):
    if len(dr) == 0:
        return np.full(pts.shape[:-1], 10.0, dtype=np.float64)
    return (np.linalg.norm(pts[..., None, :] - dc, axis=-1) - dr).min(axis=-1)


def has_route_np(pos0, goal, dc, dr, L, req_hw, max_dev, max_slope=0.45):
    cs = pos0.mean(0)
    cg = goal.mean(0)
    u = cg - cs
    seg_len = float(np.linalg.norm(u))
    u = u / seg_len
    perp = np.array([-u[1], u[0]])
    n_s, n_l = 48, 37
    ss = np.linspace(0.0, seg_len, n_s)
    ls = np.linspace(-max_dev, max_dev, n_l)
    ds, dl = ss[1] - ss[0], ls[1] - ls[0]
    pts = cs[None, None, :] + ss[:, None, None] * u[None, None, :] + ls[None, :, None] * perp[None, None, :]
    in_box = (
        (pts[..., 0] >= 0.8 * req_hw) & (pts[..., 0] <= L - 0.8 * req_hw)
        & (pts[..., 1] >= 0.8 * req_hw) & (pts[..., 1] <= L - 0.8 * req_hw)
    )
    clr = point_disk_clr_np(pts, dc, dr)
    mid_j = n_l // 2
    max_dj = max(1, int(np.floor(max_slope * ds / max(dl, 1e-6) + 1e-6)))
    reach = np.zeros((n_s, n_l), dtype=bool)
    reach[0, mid_j] = True
    for i in range(n_s - 1):
        cur = np.where(reach[i])[0]
        if len(cur) == 0:
            return False
        thr = 0.88 * req_hw if (i + 1 <= 3 or i + 1 >= n_s - 4) else req_hw
        for j in cur:
            lo, hi = max(0, j - max_dj), min(n_l, j + max_dj + 1)
            reach[i + 1, lo:hi] |= (in_box[i + 1, lo:hi] & (clr[i + 1, lo:hi] >= thr))
    return bool(np.any(reach[-1, max(0, mid_j - 2) : min(n_l, mid_j + 3)]))


def gen_pure_random_square_scaleup(seed, n_eps, num_agents):
    side_n = int(round(np.sqrt(num_agents)))
    assert side_n * side_n == num_agents
    L = float(np.round(2.10 * np.sqrt(num_agents / 4.0), 2))
    n_obs = int(round(1.20 * num_agents))
    base_spacing = 0.240
    lat_half = 0.5 * (side_n - 1) * base_spacing
    req_hw = 0.82 * lat_half + 0.08
    max_dev = req_hw + 0.22
    cfg = EnvConfig(scenario="ScaleUp", num_agents=num_agents, area_size=L, n_obs=n_obs)
    env = LosLidarEnv(cfg)

    def sample_batch(b_keys):
        def one(key):
            k_ang, k_s, k_g, k_obs = jr.split(key, 4)
            ang = jr.uniform(k_ang, (), minval=0.0, maxval=2.0 * jnp.pi)
            dir_u = jnp.array([jnp.cos(ang), jnp.sin(ang)])
            center_mid = jnp.array([0.5 * L, 0.5 * L]) + jr.uniform(jr.fold_in(k_ang, 1), (2,), minval=-0.03 * L, maxval=0.03 * L)
            gx, gy = jnp.meshgrid(jnp.arange(side_n) - 0.5 * (side_n - 1), jnp.arange(side_n) - 0.5 * (side_n - 1))
            base = jnp.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1) * base_spacing
            d_ang = ang + jr.uniform(k_s, (), minval=-0.22, maxval=0.22)
            ca, sa = jnp.cos(d_ang), jnp.sin(d_ang)
            start_off = base @ jnp.array([[ca, -sa], [sa, ca]]).T + jr.uniform(jr.fold_in(k_s, 2), (num_agents, 2), minval=-0.010, maxval=0.010)
            start_off = start_off - jnp.mean(start_off, axis=0, keepdims=True)
            t_sc = jr.uniform(k_g, (1, 2), minval=1.02, maxval=1.08)
            goal_off = start_off * t_sc + jr.uniform(jr.fold_in(k_g, 2), (num_agents, 2), minval=-0.008, maxval=0.008)
            goal_off = goal_off - jnp.mean(goal_off, axis=0, keepdims=True)

            ext = jnp.maximum(jnp.max(jnp.abs(start_off), axis=0), jnp.max(jnp.abs(goal_off), axis=0))
            avail = jnp.minimum(center_mid - 0.18 - ext, (L - 0.18 - ext) - center_mid)
            th_x = jnp.where(jnp.abs(dir_u[0]) > 1e-4, avail[0] / jnp.abs(dir_u[0]), 10.0)
            th_y = jnp.where(jnp.abs(dir_u[1]) > 1e-4, avail[1] / jnp.abs(dir_u[1]), 10.0)
            travel_half = jnp.clip(jnp.minimum(th_x, th_y), 0.24 * L, 0.36 * L)
            c_start = center_mid - travel_half * dir_u
            c_goal = center_mid + travel_half * dir_u
            pos = jnp.clip(c_start[None, :] + start_off, 0.16, L - 0.16)
            goal = jnp.clip(c_goal[None, :] + goal_off, 0.16, L - 0.16)

            team_rad_s = jnp.max(jnp.linalg.norm(pos - c_start[None, :], axis=-1)) + 0.13
            team_rad_g = jnp.max(jnp.linalg.norm(goal - c_goal[None, :], axis=-1)) + 0.13
            n_pool = max(14 * n_obs, 180)
            k_c, k_r = jr.split(k_obs)
            pool_centers = jr.uniform(k_c, (n_pool, 2), minval=0.16, maxval=L - 0.16)
            pool_radii = jr.uniform(k_r, (n_pool,), minval=0.075, maxval=0.112)

            def accept_step(carry, inp):
                acc_c, acc_r, acc_v, cnt = carry
                c_i, r_i = inp
                ok_sg = (
                    (jnp.linalg.norm(c_i - c_start) > (team_rad_s + r_i))
                    & (jnp.linalg.norm(c_i - c_goal) > (team_rad_g + r_i))
                )
                ok_sep = jnp.all(jnp.where(acc_v, jnp.linalg.norm(acc_c - c_i[None, :], axis=-1) > (acc_r + r_i + 0.20), True))
                take = ok_sg & ok_sep & (cnt < n_obs)
                slot = jnp.minimum(cnt, n_obs - 1)
                return (
                    jnp.where(take, acc_c.at[slot].set(c_i), acc_c),
                    jnp.where(take, acc_r.at[slot].set(r_i), acc_r),
                    jnp.where(take, acc_v.at[slot].set(True), acc_v),
                    cnt + take.astype(jnp.int32),
                ), None

            (centers, final_radii, valid_c, _), _ = jax.lax.scan(
                accept_step,
                (jnp.full((n_obs, 2), -100.0), jnp.zeros((n_obs,)), jnp.zeros((n_obs,), bool), jnp.int32(0)),
                (pool_centers, pool_radii),
            )
            scene = ObstacleScene(
                circle_centers=centers, circle_radii=final_radii, circle_valid=valid_c,
                rect_centers=jnp.full((1, 2), -100.0), rect_wh=jnp.zeros((1, 2)),
                rect_theta=jnp.zeros((1,)), rect_valid=jnp.zeros((1,), bool),
                area_size=jnp.asarray(L, jnp.float32), include_boundary_walls=True,
            )
            return env._finalize_initial_state(pos, goal, scene)

        return jax.vmap(one)(b_keys)

    keep_st = []
    round_id, rej = 0, 0
    jit_fn = jax.jit(sample_batch)
    while sum(len(x.pos) for x in keep_st) < n_eps:
        cand_st = jax.device_get(jit_fn(jr.split(jr.PRNGKey(seed + num_agents * 911 + round_id * 1061), 1024)))
        round_id += 1
        loc_idx = []
        for i in range(1024):
            dv = cand_st.scene.circle_valid[i]
            if has_route_np(
                cand_st.pos[i], cand_st.goal[i],
                cand_st.scene.circle_centers[i][dv], cand_st.scene.circle_radii[i][dv],
                L, req_hw=req_hw, max_dev=max_dev,
            ):
                loc_idx.append(i)
                if sum(len(x.pos) for x in keep_st) + len(loc_idx) == n_eps:
                    break
            else:
                rej += 1
        if loc_idx:
            keep_st.append(jax.tree_util.tree_map(lambda a: a[np.array(loc_idx)], cand_st))
        if round_id > 120:
            raise RuntimeError(f"Could not find {n_eps} maps at N={num_agents}")

    st_np = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs, axis=0)[:n_eps], *keep_st)
    placed_c = st_np.scene.circle_valid.sum(1).mean()
    print(f"  [PureRandom Square N={num_agents:2d} ({side_n}x{side_n})] L={L:.2f}m, placed={placed_c:.1f}/{n_obs}C", flush=True)
    return jax.tree_util.tree_map(jnp.asarray, st_np)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[16, 25, 36, 49], choices=[16, 25, 36, 49])
    p.add_argument("--episodes", type=int, default=None, help="override episode count (default: 32)")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "tii_reproduction" / "scaleup")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_scale = []
    for n_ag in args.sizes:
        def_eps, steps, bsz = DEFAULT_SPECS[n_ag]
        n_eps = args.episodes or def_eps
        bsz = min(bsz, n_eps)
        st_su = gen_pure_random_square_scaleup(gp.SEED_SCALE, n_eps, n_ag)
        for s, tag in SEED_CKPTS:
            save_p = (s == 0)
            d = eval_seed_ckpt(st_su, s, tag, steps, batch=bsz, solid=True, save_pos=save_p)
            c = strict_counts(d)
            (args.out_dir / f"ScaleUp__los_dgppo__n{n_ag}__s{s}.json").write_text(
                json.dumps(dict(num_agents=n_ag, episodes=n_eps, seed=s, counts=c), indent=2) + "\n"
            )
            if save_p:
                np.savez_compressed(args.out_dir / f"ScaleUp__los_dgppo__n{n_ag}__s0_trajs.npz", **d)
            rows_scale.append(dict(N=n_ag, method="los_dgppo", seed=s, **c))
            print(f"  N={n_ag:2d} | los_dgppo (seed {s}) | Safe={c['Safe']:5.1f}% | Link={c['Tree']:5.1f}% | Joint={c['TreeJoint']:5.1f}%", flush=True)
        sub = [r for r in rows_scale if r["N"] == n_ag]
        sf = [100.0 * r["safe_cnt"] / r["n"] for r in sub]
        tr = [100.0 * r["tree_cf_cnt"] / r["n"] for r in sub]
        tj = [100.0 * r["tree_joint_cnt"] / r["n"] for r in sub]
        print(f"  -> N={n_ag:2d} 3-seed Mean+-SD | Safe={np.mean(sf):5.1f}+-{np.std(sf,ddof=1):4.1f}% | Link={np.mean(tr):5.1f}+-{np.std(tr,ddof=1):4.1f}% | Joint={np.mean(tj):5.1f}+-{np.std(tj,ddof=1):4.1f}%", flush=True)
        jax.clear_caches()

    with (args.out_dir / "table3_dense_square_scaleup_3seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_scale[0].keys()))
        w.writeheader()
        w.writerows(rows_scale)
    print(f"\nSaved Table III scale-up CSV & trajectories to {args.out_dir}")


if __name__ == "__main__":
    main()
