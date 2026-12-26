#!/usr/bin/env python3
"""Reproduce IEEE TII Table II (Four-Robot Benchmarks & Ablations Under Strict
Designated-Link Preservation) directly from the bundled `pretrained/` checkpoints.

Usage:
  # Full 256-episode paired reproduction matching TII Table II:
  python -m tii_reproduction.reproduce_table2_four_robot

  # Quick 16-episode verification on any CPU/GPU machine:
  python -m tii_reproduction.reproduce_table2_four_robot --episodes 16
"""
from __future__ import annotations

import argparse
import csv
import heapq
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from los_dgppo.env.geometry import ObstacleScene
from los_dgppo.env.los_lidar_env import EnvConfig, LosLidarEnv
from scenario_study.maps import check_all, init
from tii_reproduction import scenario_generators as gp

SEED_CKPTS = [(0, "best"), (1, "3000"), (2, "3000")]
BASELINE_AND_ABLATION_METHODS = [
    "vanilla_dgppo",
    "dec_cbf_qp",
    "gnn_ppo_penalty",
    "w_o_los_dgcbf",
    "w_o_role_cutoff",
    "w_o_occlusion_head",
    "w_o_los_cost",
]


def point_obs_clr_np(pts, dc, dr, rc, rh, size=None, include_walls=False):
    if include_walls and size is not None:
        d_min = np.minimum(
            np.minimum(pts[..., 0], size - pts[..., 0]),
            np.minimum(pts[..., 1], size - pts[..., 1]),
        ).astype(np.float64)
    else:
        d_min = np.full(pts.shape[:-1], 10.0, dtype=np.float64)
    if len(dr) > 0:
        dd = np.linalg.norm(pts[..., None, :] - dc, axis=-1) - dr
        d_min = np.minimum(d_min, dd.min(axis=-1))
    if len(rh) > 0:
        diff = np.abs(pts[..., None, :] - rc)
        dr_box = np.linalg.norm(np.maximum(diff - rh, 0.0), axis=-1)
        inside = np.all(diff < rh, axis=-1)
        dr_box = np.where(inside, -0.1, dr_box)
        d_min = np.minimum(d_min, dr_box.min(axis=-1))
    return d_min


def seg_obs_clr_np(p1, p2, dc, dr, rc, rh, n_sub=11):
    lam = np.linspace(0.0, 1.0, n_sub)[None, :, None]
    pts = p1[:, None, :] * (1.0 - lam) + p2[:, None, :] * lam
    return point_obs_clr_np(pts, dc, dr, rc, rh).min(axis=1)


def config_valid_phys(q, eu, ev, dc, dr, rc, rh, size):
    if np.any(q < 0.052) or np.any(q > size - 0.052):
        return False
    if point_obs_clr_np(q, dc, dr, rc, rh).min() < 0.052:
        return False
    n = len(q)
    iu, ju = np.triu_indices(n, k=1)
    if np.linalg.norm(q[iu] - q[ju], axis=-1).min() < 0.102:
        return False
    if np.linalg.norm(q[eu] - q[ev], axis=-1).max() > 0.438:
        return False
    if seg_obs_clr_np(q[eu], q[ev], dc, dr, rc, rh).min() < 0.008:
        return False
    return True


def has_fixed_tree_snake_route(start, goal, tree_mat, dc, dr, rc, rh, size):
    eu, ev = np.where(np.triu(tree_mat, k=1))
    if not config_valid_phys(start, eu, ev, dc, dr, rc, rh, size):
        return False
    if not config_valid_phys(goal, eu, ev, dc, dr, rc, rh, size):
        return False
    G = 84
    xs = np.linspace(0.055, size - 0.055, G)
    step_g = xs[1] - xs[0]
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    clr = point_obs_clr_np(np.stack([gx, gy], -1), dc, dr, rc, rh)
    cs, cg = start.mean(0), goal.mean(0)
    si = (int(np.argmin(np.abs(xs - cs[0]))), int(np.argmin(np.abs(xs - cs[1]))))
    gi = (int(np.argmin(np.abs(xs - cg[0]))), int(np.argmin(np.abs(xs - cg[1]))))
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    pq = [(0.0, 0.0, si)]
    dist_m = {si: 0.0}
    par = {}
    while pq:
        _, cu, u = heapq.heappop(pq)
        if u == gi:
            break
        if cu > dist_m.get(u, 1e9) + 1e-12:
            continue
        for dx, dy in nbrs:
            v = (u[0] + dx, u[1] + dy)
            if 0 <= v[0] < G and 0 <= v[1] < G and clr[v] >= 0.068:
                pen = 0.35 / max(clr[v] - 0.05, 0.01)
                nc = cu + np.hypot(dx, dy) * step_g * (1.0 + pen)
                if nc < dist_m.get(v, 1e9):
                    dist_m[v] = nc
                    par[v] = u
                    heapq.heappush(pq, (nc + np.hypot(v[0] - gi[0], v[1] - gi[1]) * step_g, nc, v))
    if gi not in dist_m:
        return False
    cells = [gi]
    cur = gi
    while cur in par:
        cur = par[cur]
        cells.append(cur)
    cells.reverse()
    sm = np.array([[xs[i], xs[j]] for i, j in cells])
    for _ in range(6):
        cand = sm.copy()
        cand[1:-1] = 0.25 * sm[:-2] + 0.50 * sm[1:-1] + 0.25 * sm[2:]
        ok_c = point_obs_clr_np(cand, dc, dr, rc, rh) >= 0.062
        sm = np.where(ok_c[:, None], cand, sm)
    t0 = sm[min(4, len(sm) - 1)] - sm[0]
    t0 = t0 / (np.linalg.norm(t0) + 1e-8)
    t1 = sm[-1] - sm[max(0, len(sm) - 5)]
    t1 = t1 / (np.linalg.norm(t1) + 1e-8)
    full_c = np.vstack([cs - 0.16 * t0, cs - 0.055 * t0, sm, cg + 0.055 * t1, cg + 0.16 * t1])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(full_c, axis=0), axis=-1))])
    s_grid = np.arange(0.0, arc[-1] + 1e-6, 0.025)
    curve = np.stack([np.interp(s_grid, arc, full_c[:, 0]), np.interp(s_grid, arc, full_c[:, 1])], axis=-1)
    M = len(curve)
    gap_idx = 5
    if M <= 3 * gap_idx + 2:
        return True
    order_s = np.argsort((start - cs) @ t0)
    for k in range(0, M - 3 * gap_idx):
        q = np.zeros((4, 2))
        for rank, r_id in enumerate(order_s):
            q[r_id] = curve[k + rank * gap_idx]
        if not config_valid_phys(q, eu, ev, dc, dr, rc, rh, size):
            return False
    return True


def gen_pure_random_dense4(seed, n, m_c=14, min_gap=0.17, lat_range=(1.35, 1.55)):
    env = LosLidarEnv(EnvConfig(n_obs=m_c, max_steps=240))
    cfg = env.cfg
    L = 2.0

    def one(key):
        k_ang, k_s, k_g, k_obs = jr.split(key, 4)
        ang = jr.uniform(k_ang, (), minval=0.0, maxval=2.0 * jnp.pi)
        dir_u = jnp.array([jnp.cos(ang), jnp.sin(ang)])
        perp_u = jnp.array([-dir_u[1], dir_u[0]])
        c_mid = jnp.array([0.5 * L, 0.5 * L]) + jr.uniform(jr.fold_in(k_ang, 1), (2,), minval=-0.04 * L, maxval=0.04 * L)
        c_start = jnp.clip(c_mid - 0.32 * L * dir_u, 0.22 * L, 0.78 * L)
        c_goal = jnp.clip(c_mid + 0.32 * L * dir_u, 0.22 * L, 0.78 * L)
        start_off = env._formation_offsets(k_s, spacing=0.185)
        k_gs, k_gj = jr.split(k_g)
        lon = jnp.sum(start_off * dir_u[None, :], axis=-1, keepdims=True)
        lat = jnp.sum(start_off * perp_u[None, :], axis=-1, keepdims=True)
        lat_scale = jr.uniform(k_gs, (), minval=lat_range[0], maxval=lat_range[1])
        goal_off = lon * 1.12 * dir_u[None, :] + (lat * lat_scale) * perp_u[None, :]
        goal_off = goal_off + jr.uniform(k_gj, (4, 2), minval=-0.010, maxval=0.010)
        goal_off = goal_off - jnp.mean(goal_off, axis=0, keepdims=True)
        pos = jnp.clip(c_start[None, :] + start_off, 0.16, L - 0.16)
        goal = jnp.clip(c_goal[None, :] + goal_off, 0.16, L - 0.16)

        team_rad_s = jnp.max(jnp.linalg.norm(pos - c_start[None, :], axis=-1)) + cfg.car_radius + cfg.delta_obs + 0.045
        team_rad_g = jnp.max(jnp.linalg.norm(goal - c_goal[None, :], axis=-1)) + cfg.car_radius + cfg.delta_obs + 0.045

        k_c, k_r = jr.split(k_obs)
        pool_radii = jr.uniform(k_r, (96,), minval=0.072, maxval=0.105)
        pool_centers = jr.uniform(k_c, (96, 2), minval=0.25, maxval=L - 0.25)

        def accept_step(carry, inp):
            acc_c, acc_r, acc_v, cnt = carry
            c_i, r_i = inp
            ok_sg = (
                (jnp.linalg.norm(c_i - c_start) > (team_rad_s + r_i + 0.01))
                & (jnp.linalg.norm(c_i - c_goal) > (team_rad_g + r_i + 0.01))
            )
            dists = jnp.linalg.norm(acc_c - c_i[None, :], axis=-1)
            ok_sep = jnp.all(jnp.where(acc_v, dists > (acc_r + r_i + min_gap), True))
            take = ok_sg & ok_sep & (cnt < m_c)
            slot = jnp.minimum(cnt, m_c - 1)
            return (
                jnp.where(take, acc_c.at[slot].set(c_i), acc_c),
                jnp.where(take, acc_r.at[slot].set(r_i), acc_r),
                jnp.where(take, acc_v.at[slot].set(True), acc_v),
                cnt + take.astype(jnp.int32),
            ), None

        init_carry = (
            jnp.full((m_c, 2), -100.0, dtype=jnp.float32),
            jnp.zeros((m_c,), dtype=jnp.float32),
            jnp.zeros((m_c,), dtype=bool),
            jnp.asarray(0, dtype=jnp.int32),
        )
        (centers, final_radii, valid_c, _), _ = jax.lax.scan(accept_step, init_carry, (pool_centers, pool_radii))
        scene = ObstacleScene(
            circle_centers=centers, circle_radii=final_radii, circle_valid=valid_c,
            rect_centers=jnp.full((1, 2), -100.0, dtype=jnp.float32),
            rect_wh=jnp.zeros((1, 2), dtype=jnp.float32),
            rect_theta=jnp.zeros((1,), dtype=jnp.float32),
            rect_valid=jnp.zeros((1,), dtype=bool),
            area_size=jnp.asarray(L, dtype=jnp.float32),
            include_boundary_walls=True,
        )
        return env._finalize_initial_state(pos, goal, scene)

    return jax.jit(jax.vmap(one))(jr.split(jr.PRNGKey(seed), n)), np.zeros(n, dtype=np.float32)


def gen_pure_random_mixed4(seed, n, size=2.3, min_gap=0.165, goal_spread=0.115, wall_gap=0.15):
    rng = np.random.default_rng(seed)
    accepted = []
    while len(accepted) < n:
        ang = rng.uniform(0.0, 2.0 * np.pi)
        dir_u = np.array([np.cos(ang), np.sin(ang)])
        c_mid = np.array([0.5 * size, 0.5 * size]) + rng.uniform(-0.05 * size, 0.05 * size, 2)
        c_start = np.clip(c_mid - 0.33 * size * dir_u, 0.20 * size, 0.80 * size)
        c_goal = np.clip(c_mid + 0.33 * size * dir_u, 0.20 * size, 0.80 * size)

        rot_a = rng.uniform(0.0, 2.0 * np.pi)
        ca, sa = np.cos(rot_a), np.sin(rot_a)
        R = np.array([[ca, -sa], [sa, ca]])
        corners = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]], dtype=np.float64) @ R.T
        start = np.clip(c_start + 0.095 * corners + rng.uniform(-0.012, 0.012, (4, 2)), 0.16, size - 0.16)
        goal = np.clip(c_goal + goal_spread * corners + rng.uniform(-0.012, 0.012, (4, 2)), 0.16, size - 0.16)

        rect, disks = [], []
        ok_place = True
        for j in range(18):
            if j < 8:
                half = rng.uniform([0.095, 0.048], [0.155, 0.082])
                if rng.random() < 0.5:
                    half = half[::-1]
                rad = 0.0
            else:
                half = np.zeros(2)
                rad = rng.uniform(0.065, 0.098)
            low = half + rad + wall_gap
            samples = rng.uniform(low, size - low, (512, 2))
            usable = np.ones(len(samples), bool)
            pockets = [(c_start, 0.0, 0.21), (c_goal, 0.0, goal_spread * 1.45 + 0.075)]
            for a, h, r in pockets + [(a, h, 0.0) for a, h in rect] + [(a, 0.0, r) for a, r in disks]:
                gap = np.linalg.norm(np.maximum(np.abs(samples - a) - half - h, 0.0), axis=1) - rad - r
                usable &= gap >= min_gap
            if not usable.any():
                ok_place = False
                break
            c = samples[usable][0]
            if rad > 0:
                disks.append((c, rad))
            else:
                rect.append((c, half))
        if not ok_place:
            continue

        dc_arr = np.array([np.r_[c, r] for c, r in disks], dtype=np.float32)
        rc_arr = np.array([np.r_[c, 2 * h] for c, h in rect], dtype=np.float32)
        sc_1 = ObstacleScene(
            dc_arr[None, :, :2], dc_arr[None, :, 2], dc_arr[None, :, 2] > 0,
            rc_arr[None, :, :2], rc_arr[None, :, 2:], np.zeros((1, 8), np.float32), rc_arr[None, :, 2] > 0,
            np.array([size], np.float32), np.ones(1, bool),
        )
        st_1 = jax.device_get(init(start[None].astype(np.float32), goal[None].astype(np.float32), sc_1))
        chk = np.asarray(check_all(st_1))
        if not (chk[:, :, 0].min() >= 0.072 and chk[:, :, 1].min() >= 0.122 and chk[:, :, 2].max() <= 0.44 and chk[:, :, 3].min() >= 0.05):
            continue

        dc = dc_arr[:, :2].astype(np.float64)
        dr = dc_arr[:, 2].astype(np.float64)
        rc = rc_arr[:, :2].astype(np.float64)
        rh = 0.5 * rc_arr[:, 2:].astype(np.float64)
        if has_fixed_tree_snake_route(start, goal, st_1.tree[0], dc, dr, rc, rh, size):
            accepted.append((start.astype(np.float32), goal.astype(np.float32), dc_arr, rc_arr))

    s_all, g_all, c_all, b_all = (np.asarray(v, np.float32) for v in zip(*accepted))
    sc = ObstacleScene(
        c_all[:, :, :2], c_all[:, :, 2], c_all[:, :, 2] > 0,
        b_all[:, :, :2], b_all[:, :, 2:], np.zeros(b_all.shape[:2], np.float32), b_all[:, :, 2] > 0,
        np.full(n, size, np.float32), np.ones(n, bool),
    )
    return init(s_all, g_all, sc), np.zeros(n, dtype=np.float32)


def eval_method_ckpt(states, method: str, steps: int, batch: int = 64, solid: bool = False, save_pos: bool = False):
    if method != "vanilla_dgppo":
        return gp.run_eval(states, method, steps, batch=batch, solid=solid, save_pos=save_pos)
    n_eps, n_ag = int(states.pos.shape[0]), int(states.pos.shape[1])
    L_val = float(jax.device_get(states.scene.area_size[0]))
    n_obs = int(states.scene.circle_centers.shape[1])
    folder = gp.resolve_ckpt_folder("vanilla_dgppo_n4_s0")
    config = yaml.safe_load((folder / "config.yaml").read_text())
    env_kw = dict(config["env_cfg"])
    env_kw.update(
        num_agents=n_ag, area_size=L_val, n_obs=n_obs, max_steps=steps,
        use_los_cost=False, use_los_dgcbf=True, use_occlusion_head=True,
    )
    cfg = EnvConfig(**env_kw)
    net_cfg = config["algo_cfg"]
    net_args = (net_cfg["embed_dim"], net_cfg["n_heads"], net_cfg["actor_gnn_layers"])
    ckpt_path = folder / "checkpoints/2800/checkpoint.pkl"
    if not ckpt_path.is_file():
        ckpt_path = folder / "checkpoints/best/checkpoint.pkl"
    params = pickle.loads(ckpt_path.read_bytes())["actor"]
    fn = gp._compiled_rollout(cfg, net_args, False, steps, solid, save_pos)
    blocks = [
        jax.device_get(fn(params, jax.tree_util.tree_map(lambda a: a[i : i + batch], states)))
        for i in range(0, n_eps, batch)
    ]
    data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    return data, dict(checkpoint=str(ckpt_path), step=2800)


def eval_seed_ckpt(states, seed: int, tag: str, steps: int, batch: int = 64, solid: bool = False, save_pos: bool = False):
    n_eps, n_ag = int(states.pos.shape[0]), int(states.pos.shape[1])
    L_val = float(jax.device_get(states.scene.area_size[0]))
    n_obs = int(states.scene.circle_centers.shape[1])
    folder = gp.resolve_ckpt_folder(f"los_dgppo_n4_s{seed}")
    config = yaml.safe_load((folder / "config.yaml").read_text())
    env_kw = dict(config["env_cfg"])
    env_kw.update(
        num_agents=n_ag, area_size=L_val, n_obs=n_obs, max_steps=steps,
        use_los_cost=False, use_los_dgcbf=True, use_occlusion_head=True,
    )
    cfg = EnvConfig(**env_kw)
    net_cfg = config["algo_cfg"]
    net_args = (net_cfg["embed_dim"], net_cfg["n_heads"], net_cfg["actor_gnn_layers"])
    ckpt_path = folder / "checkpoints" / tag / "checkpoint.pkl"
    if not ckpt_path.is_file():
        ckpt_path = folder / "checkpoints/best/checkpoint.pkl"
    params = pickle.loads(ckpt_path.read_bytes())["actor"]
    fn = gp._compiled_rollout(cfg, net_args, False, steps, solid, save_pos)
    blocks = [
        jax.device_get(fn(params, jax.tree_util.tree_map(lambda a: a[i : i + batch], states)))
        for i in range(0, n_eps, batch)
    ]
    data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if save_pos:
        st_np = jax.device_get(states)
        sc = st_np.scene
        data.update(
            goal=st_np.goal, tree=st_np.tree, size=sc.area_size[0],
            centers=sc.circle_centers, radii=sc.circle_radii, valid=sc.circle_valid,
            rect=sc.rect_centers, wh=sc.rect_wh, rect_valid=sc.rect_valid,
        )
    return data


def strict_counts(d: dict) -> dict:
    n = int(d["safe"].shape[0])
    safe = d["safe"].all(axis=1)
    tree_raw = d["tree_ok"].all(axis=1)
    arr_raw = d["reach"][:, -1]
    tree_cf = safe & tree_raw
    arr_cf = safe & arr_raw
    joint = safe & tree_raw & arr_raw
    return dict(
        n=n,
        safe_cnt=int(safe.sum()), Safe=round(100.0 * float(safe.mean()), 1),
        tree_cf_cnt=int(tree_cf.sum()), Tree=round(100.0 * float(tree_cf.mean()), 1),
        arr_cf_cnt=int(arr_cf.sum()), Arrival=round(100.0 * float(arr_cf.mean()), 1),
        tree_joint_cnt=int(joint.sum()), TreeJoint=round(100.0 * float(joint.mean()), 1),
        StepTree=round(100.0 * float(d["tree_ok"].mean()), 1),
        IndivArrival=round(100.0 * float(d["at_goal"][:, -1].mean()), 1),
        fail_col=int((~safe).sum()),
        fail_link=int((safe & (~tree_raw)).sum()),
        fail_timeout=int((safe & tree_raw & (~arr_raw)).sum()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=256, help="paired episodes per scenario (256 in TII Table II)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--cases", nargs="+", default=["DenseClutter", "MixedClutter", "Switchback"],
                   choices=["DenseClutter", "MixedClutter", "Switchback"])
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "tii_reproduction" / "table2")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gens = {
        "DenseClutter": (240, lambda: gen_pure_random_dense4(gp.SEED_4, args.episodes)),
        "MixedClutter": (260, lambda: gen_pure_random_mixed4(gp.SEED_4, args.episodes)),
        "Switchback":   (740, lambda: gp.gen_six_turn_aisle(gp.SEED_4, args.episodes, sealed=True)),
    }

    rows_base = []
    rows_seeds = []
    for case in args.cases:
        steps_c, gen_fn = gens[case]
        print(f"\n=== Evaluating 4-Robot {case} ({args.episodes} paired episodes) ===", flush=True)
        st, _ = gen_fn()
        bsz = min(args.batch_size, args.episodes)
        for m in BASELINE_AND_ABLATION_METHODS:
            d, _ = eval_method_ckpt(st, m, steps_c, batch=bsz, solid=False, save_pos=False)
            c = strict_counts(d)
            rows_base.append(dict(case=case, method=m, **c))
            print(f"  {m:19s} | Safe={c['Safe']:5.1f}% | Link={c['Tree']:5.1f}% | Joint={c['TreeJoint']:5.1f}%", flush=True)
        for s, tag in SEED_CKPTS:
            d = eval_seed_ckpt(st, s, tag, steps_c, batch=bsz, solid=False, save_pos=False)
            c = strict_counts(d)
            rows_seeds.append(dict(case=case, seed=s, ckpt=tag, **c))
            print(f"  los_dgppo (seed {s})  | Safe={c['Safe']:5.1f}% | Link={c['Tree']:5.1f}% | Joint={c['TreeJoint']:5.1f}%", flush=True)

        sub = [r for r in rows_seeds if r["case"] == case]
        for lbl, col in [("Safe", "safe_cnt"), ("Link", "tree_cf_cnt"), ("Joint", "tree_joint_cnt")]:
            vals = [100.0 * r[col] / r["n"] for r in sub]
            print(f"  -> LoS-DGPPO 3-seed {lbl:5s}: {np.mean(vals):5.1f}% +- {np.std(vals, ddof=1):4.1f}%", flush=True)

    with (args.out_dir / "table2_four_robot_baselines_and_ablations.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_base[0].keys()))
        w.writeheader()
        w.writerows(rows_base)
    with (args.out_dir / "table2_four_robot_los_dgppo_3seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_seeds[0].keys()))
        w.writeheader()
        w.writerows(rows_seeds)
    print(f"\nSaved Table II reproduction CSVs to {args.out_dir}")


if __name__ == "__main__":
    main()
