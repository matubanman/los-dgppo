"""Generate full verified trajectory archives (.npz) and diagnostic stats for the aligned TII manuscript.

Saves full four-robot and scale-up evaluation archives in `results/theory_aligned_study/paper_run/`
using the frozen seed-0 checkpoints without modifying any algorithm or training code.
"""

import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import yaml

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from los_dgppo.algo.dec_cbf_qp import DEFAULT_DEC_CBF_ALPHA, dec_cbf_qp_action
from los_dgppo.env.geometry import ObstacleScene, pairwise_segment_clearance, point_to_obstacles_dist
from los_dgppo.env.los_lidar_env import EnvConfig, LosLidarEnv
from los_dgppo.nn import ActorNet
from scenario_study.maps import check_all, init, obstacle_gap
from scenario_study.tree_metrics import tree_intact

ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = ROOT / "results/tii_reproduction/paper_run"

def resolve_ckpt_folder(model_name: str) -> Path:
    pre = ROOT / "pretrained" / model_name
    if pre.is_dir():
        return pre
    return ROOT / "runs/RandomClutter" / model_name
SEED_4 = 20261213
N_4 = 256
SEED_SCALE = 2026

FOUR_METHODS = [
    "vanilla_dgppo",
    "dec_cbf_qp",
    "gnn_ppo_penalty",
    "w_o_los_dgcbf",
    "w_o_occlusion_head",
    "w_o_role_cutoff",
    "w_o_los_cost",
    "los_dgppo",
]
SCALE_METHODS = ["los_dgppo", "w_o_los_cost", "gnn_ppo_penalty"]


def project_solid(pos, raw_pos, vel, scene, car_radius):
    obs_d = jax.vmap(lambda p: point_to_obstacles_dist(p, scene, include_boundary=False))(raw_pos)
    hit_obs = obs_d < car_radius
    n_ag = raw_pos.shape[0]
    eye = jnp.eye(n_ag, dtype=bool)
    diff = raw_pos[:, None, :] - raw_pos[None, :, :]
    dist_mat = jnp.linalg.norm(diff + eye[:, :, None], axis=-1)
    dist_mat = jnp.where(eye, 1e6, dist_mat)
    hit_robot = jnp.any(dist_mat < 2.0 * car_radius, axis=-1)

    cand_x = jnp.stack([raw_pos[:, 0], pos[:, 1]], axis=-1)
    cand_y = jnp.stack([pos[:, 0], raw_pos[:, 1]], axis=-1)
    d_x = jax.vmap(lambda p: point_to_obstacles_dist(p, scene, include_boundary=False))(cand_x)
    d_y = jax.vmap(lambda p: point_to_obstacles_dist(p, scene, include_boundary=False))(cand_y)

    slid_pos = jnp.where(
        (d_x >= car_radius)[:, None],
        cand_x,
        jnp.where((d_y >= car_radius)[:, None], cand_y, pos),
    )
    slid_vel = jnp.where(
        (d_x >= car_radius)[:, None],
        jnp.stack([vel[:, 0], jnp.zeros_like(vel[:, 1])], axis=-1),
        jnp.where(
            (d_y >= car_radius)[:, None],
            jnp.stack([jnp.zeros_like(vel[:, 0]), vel[:, 1]], axis=-1),
            jnp.zeros_like(vel),
        ),
    )
    new_pos = jnp.where(hit_obs[:, None], slid_pos, raw_pos)
    new_pos = jnp.where(hit_robot[:, None], pos, new_pos)
    new_vel = jnp.where(hit_obs[:, None], slid_vel, vel)
    new_vel = jnp.where(hit_robot[:, None], jnp.zeros_like(vel), new_vel)
    return new_pos, new_vel, (hit_obs | hit_robot)


@lru_cache(None)
def _compiled_rollout(cfg, net_args, hc, steps, solid, save_pos):
    env = LosLidarEnv(cfg)
    n_ag = cfg.num_agents
    if not hc:
        net = ActorNet(action_dim=2, embed_dim=net_args[0], n_heads=net_args[1], gnn_layers=net_args[2])

    def episode(p, st):
        def step(graph, _):
            if hc:
                action, _ = dec_cbf_qp_action(env, graph.strip_env_state(), p)
            else:
                mean, _ = net.apply(p, graph.strip_env_state())
                action = jnp.tanh(mean)
            cur = graph.env_state
            phys = env.physical_metrics(cur)
            nxt, _, _, _, info = env.step(graph, action)
            any_col = phys["any_collision"]
            if solid:
                nxt_st = nxt.env_state
                s_pos, s_vel, blocked = project_solid(cur.pos, nxt_st.pos, nxt_st.vel, cur.scene, cfg.car_radius)
                nxt = env.build_obs_graph(nxt_st._replace(pos=s_pos, vel=s_vel))
                any_col = any_col | jnp.any(blocked)
            out = dict(
                safe=~any_col,
                connected=phys["los_connected"],
                tree_ok=phys["tree_preserved"],
                reach=phys["all_at_goal"],
                at_goal=phys["at_goal"],
                cost=info["task_cost"],
            )
            if save_pos:
                clr = pairwise_segment_clearance(cur.pos, cur.scene)
                d = jnp.linalg.norm(cur.pos[:, None] - cur.pos[None, :], axis=-1)
                adj = (clr >= cfg.r_los_0) & (d <= cfg.r_los_max) & ~jnp.eye(n_ag, dtype=bool)
                range_adj = (d <= cfg.r_los_max) & ~jnp.eye(n_ag, dtype=bool)
                out.update(pos=cur.pos, adj=adj, range_adj=range_adj)
            return nxt, out

        return jax.lax.scan(step, env.build_obs_graph(st), None, length=steps)[1]

    return jax.jit(jax.vmap(episode, in_axes=(None, 0)))


def run_eval(states, method, steps, batch=64, solid=False, save_pos=False):
    n_eps, n_ag = states.pos.shape[:2]
    area_size = float(jax.device_get(states.scene.area_size[0]))
    n_obs = int(states.scene.circle_centers.shape[1])
    if method == "dec_cbf_qp":
        cfg = EnvConfig(num_agents=n_ag, area_size=area_size, n_obs=n_obs, max_steps=steps)
        net_args, params, hc = (), jnp.float32(DEFAULT_DEC_CBF_ALPHA), True
        meta = dict(controller="DecCBF-QP+LoS", alpha=float(DEFAULT_DEC_CBF_ALPHA))
    else:
        folder = resolve_ckpt_folder(f"{method}_n4_s0")
        config = yaml.safe_load((folder / "config.yaml").read_text())
        env_kw = dict(config["env_cfg"])
        env_kw.update(
            num_agents=n_ag, area_size=area_size, n_obs=n_obs, max_steps=steps,
            use_los_cost=False, use_los_dgcbf=True, use_occlusion_head=True,
        )
        cfg = EnvConfig(**env_kw)
        net_cfg = config["algo_cfg"]
        net_args = (net_cfg["embed_dim"], net_cfg["n_heads"], net_cfg["actor_gnn_layers"])
        ckpt_path = folder / "checkpoints/best/checkpoint.pkl"
        raw_bytes = ckpt_path.read_bytes()
        ckpt = pickle.loads(raw_bytes)
        params, hc = ckpt["actor"], False
        meta = dict(checkpoint=str(ckpt_path.relative_to(ROOT)),
                    step=ckpt.get("step"), sha256=hashlib.sha256(raw_bytes).hexdigest())

    fn = _compiled_rollout(cfg, net_args, hc, steps, solid, save_pos)
    blocks = []
    for i in range(0, n_eps, batch):
        chunk = jax.tree_util.tree_map(lambda a: a[i : i + batch], states)
        blocks.append(jax.device_get(fn(params, chunk)))
    data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if save_pos:
        st_np = jax.device_get(states)
        sc = st_np.scene
        data.update(
            goal=st_np.goal, tree=st_np.tree, size=sc.area_size[0],
            centers=sc.circle_centers, radii=sc.circle_radii, valid=sc.circle_valid,
            rect=sc.rect_centers, wh=sc.rect_wh, rect_valid=sc.rect_valid,
        )
    return data, meta


# ------------------------------------------------------------------------------
# Aligned Scenario Generators
# ------------------------------------------------------------------------------
def gen_dense_clutter(seed, n):
    env = LosLidarEnv(EnvConfig(n_obs=14, max_steps=240))
    cfg = env.cfg
    L, m_c = 2.0, 14

    def one(key):
        k_ang, k_s, k_g, k_obs, k_perm = jr.split(key, 5)
        ang = jr.uniform(k_ang, (), minval=0.0, maxval=2.0 * jnp.pi)
        dir_u = jnp.array([jnp.cos(ang), jnp.sin(ang)])
        perp_u = jnp.array([-dir_u[1], dir_u[0]])
        c_mid_d = jnp.array([0.5 * L, 0.5 * L]) + jr.uniform(k_ang, (2,), minval=-0.04 * L, maxval=0.04 * L)
        c_start = jnp.clip(c_mid_d - 0.32 * L * dir_u, 0.22 * L, 0.78 * L)
        c_goal = jnp.clip(c_mid_d + 0.32 * L * dir_u, 0.22 * L, 0.78 * L)
        start_off = env._formation_offsets(k_s, spacing=0.185)
        k_gs, k_gj = jr.split(k_g)
        lon = jnp.sum(start_off * dir_u[None, :], axis=-1, keepdims=True)
        lat = jnp.sum(start_off * perp_u[None, :], axis=-1, keepdims=True)
        lat_scale = jr.uniform(k_gs, (), minval=1.82, maxval=2.02)
        goal_off = lon * 1.15 * dir_u[None, :] + (lat * lat_scale) * perp_u[None, :]
        goal_off = goal_off + jr.uniform(k_gj, (4, 2), minval=-0.010, maxval=0.010)
        goal_off = goal_off - jnp.mean(goal_off, axis=0, keepdims=True)
        pos = jnp.clip(c_start[None, :] + start_off, 0.16, L - 0.16)
        goal = jnp.clip(c_goal[None, :] + goal_off, 0.16, L - 0.16)

        team_rad_s = jnp.max(jnp.linalg.norm(pos - c_start[None, :], axis=-1)) + cfg.car_radius + cfg.delta_obs + 0.045
        team_rad_g = jnp.max(jnp.linalg.norm(goal - c_goal[None, :], axis=-1)) + cfg.car_radius + cfg.delta_obs + 0.045
        k_c, k_r, k_ch1, k_ch2 = jr.split(k_obs, 4)
        pool_centers = jr.uniform(k_c, (64, 2), minval=0.16, maxval=L - 0.16)
        pool_radii = jr.uniform(k_r, (64,), minval=0.072, maxval=0.105)

        lat_j = jr.uniform(k_ch1, (4,), minval=-0.03, maxval=0.03)
        p0 = 0.50 * (c_start + c_goal) + perp_u * (0.11 + lat_j[0])
        p1 = 0.64 * c_start + 0.36 * c_goal + perp_u * (-0.10 + lat_j[1])
        p2 = 0.36 * c_start + 0.64 * c_goal + perp_u * (0.10 + lat_j[2])
        p3 = 0.50 * (c_start + c_goal) + perp_u * jnp.where(jr.bernoulli(k_perm, 0.5), 0.28, -0.28)
        chicane_pts = jnp.clip(jnp.stack([p0, p1, p2, p3], axis=0), 0.18, L - 0.18)
        chicane_rad = jr.uniform(k_ch2, (4,), minval=0.088, maxval=0.110)
        pool_centers = pool_centers.at[:4].set(chicane_pts)
        pool_radii = pool_radii.at[:4].set(chicane_rad)

        min_gap = 0.170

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


def gen_mixed_obstacles(seed, n, size=2.3, min_gap=0.165, goal_spread=0.155):
    rng = np.random.default_rng(seed)

    def one(index):
        corners = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]])
        s_pt, g_pt = 0.31, size - 0.31
        start = s_pt + 0.095 * corners + rng.uniform(-0.012, 0.012, (4, 2))
        goal = g_pt + goal_spread * corners + rng.uniform(-0.012, 0.012, (4, 2))
        rect, disks = [], []
        for j in range(18):
            if j < 8:
                half = rng.uniform([0.095, 0.048], [0.155, 0.082])
                if rng.random() < 0.5:
                    half = half[::-1]
                rad = 0.0
            else:
                half = np.zeros(2)
                rad = rng.uniform(0.065, 0.098)
            low = half + rad + 0.03
            samples = rng.uniform(low, size - low, (512, 2))
            usable = np.ones(len(samples), bool)
            pockets = [(np.array([s_pt, s_pt]), 0.0, 0.20), (np.array([g_pt, g_pt]), 0.0, goal_spread * 1.45 + 0.07)]
            for a, h, r in pockets + [(a, h, 0.0) for a, h in rect] + [(a, 0.0, r) for a, r in disks]:
                gap = np.linalg.norm(np.maximum(abs(samples - a) - half - h, 0), axis=1) - rad - r
                usable &= gap >= min_gap
            if not usable.any():
                return one(index)
            c = samples[usable][0]
            if rad:
                disks.append((c, rad))
            else:
                rect.append((c, half))
        signs = np.array([1 if index % 2 == 0 else -1, 1 if index % 4 < 2 else -1])
        reflect = lambda p: size / 2 + (p - size / 2) * signs
        return (
            reflect(start), reflect(goal),
            [np.r_[reflect(c), r] for c, r in disks],
            [np.r_[reflect(c), 2 * h] for c, h in rect],
        )

    start, goal, c, b = (np.asarray(v, np.float32) for v in zip(*(one(i) for i in range(n))))
    sc = ObstacleScene(
        c[:, :, :2], c[:, :, 2], c[:, :, 2] > 0,
        b[:, :, :2], b[:, :, 2:], np.zeros(b.shape[:2], np.float32), b[:, :, 2] > 0,
        np.full(n, size, np.float32), np.ones(n, bool),
    )
    return init(start, goal, sc), np.zeros(n, dtype=np.float32)


def gen_six_turn_aisle(seed, n, widths=(0.40, 0.42, 0.44, 0.46), bollard_r=0.068, sealed=True):
    """Sealed continuous equipment banks (gap=0.0) so Fig. 4(c) and Table II use the exact same geometry."""
    size = 4.4
    gap = 0.0 if sealed else 0.04
    records = []
    for i in range(n):
        level = i % len(widths)
        ep_rng = np.random.default_rng(seed + 10007 * (i // len(widths)))
        w_nom = widths[level]
        width = w_nom + ep_rng.uniform(-0.005, 0.005)
        half = width / 2.0
        protrude = 0.195 + 0.25 * (w_nom - 0.40)
        offset = protrude - bollard_r
        x = np.linspace(half, size - half, 4)
        x[1:3] += ep_rng.uniform(-0.075, 0.075, 2)
        y = np.array([1.1, 2.2, 3.3]) + ep_rng.uniform(-0.07, 0.07, 3)
        walls = []
        for j in range(3):
            left = x[j] + half
            right = x[j + 1] + half - (gap if j < 2 else 0.0)
            bottom = y[j] - half
            walls.append([(left + right) / 2, bottom / 2, right - left, bottom])
            left = x[j] - half + (gap if j else 0.0)
            right = x[j + 1] - half
            top = y[j] + half
            walls.append([(left + right) / 2, (size + top) / 2, right - left, size - top])
        cols = ep_rng.uniform(-0.073, 0.073, 4)
        start = np.stack([x[0] + cols, 0.14 + ep_rng.uniform(0.15, 0.245) * np.arange(4)], axis=1)
        spacing = ep_rng.uniform(0.32, 0.405)
        goal = np.stack(
            [x[-1] + np.array([-spacing, 0.0, 0.04, -0.04]),
             y[-1] + np.array([0.0, 0.0, spacing, 2 * spacing])],
            axis=1,
        )
        start += ep_rng.uniform(-0.009, 0.009, (4, 2))
        goal += ep_rng.uniform(-0.009, 0.009, (4, 2))
        circles = [
            [(x[0] + x[1]) / 2, y[0] + half - offset, bollard_r],
            [(x[1] + x[2]) / 2, y[1] - half + offset, bollard_r],
        ]
        orientation = (i // len(widths)) % 4
        signs = np.array([1 if orientation % 2 == 0 else -1, 1 if orientation < 2 else -1])
        tf = lambda pts: (np.asarray(pts) - size / 2) * signs + size / 2
        c = np.asarray(circles, dtype=np.float32)
        c[:, :2] = tf(c[:, :2])
        r = np.asarray(walls, dtype=np.float32)
        r[:, :2] = tf(r[:, :2])
        # Sort wall rectangles along x when mirrored so polygon outline in Fig. 4 traces left-to-right cleanly
        if signs[0] < 0:
            order = np.argsort(r[:, 0])
            # Keep bottom/top pairing clean by sorting within y-edge groups
            r = r[np.lexsort((r[:, 0], r[:, 1]))]
        records.append((tf(start), tf(goal), c, r, w_nom))
    start, goal, c, r, levels = [np.array(v, np.float32) for v in zip(*records)]
    sc = ObstacleScene(
        c[:, :, :2], c[:, :, 2], c[:, :, 2] > 0,
        r[:, :, :2], r[:, :, 2:], np.zeros(r.shape[:2], np.float32), r[:, :, 2] > 0,
        np.full(n, size, np.float32), np.ones(n, bool),
    )
    return init(start, goal, sc), levels


def gen_inspection(seed, n, spacings=(0.29, 0.33, 0.37, 0.40, 0.43), p_x=(0.82, 1.38)):
    size = 2.2
    records = []
    for i in range(n):
        level = i % len(spacings)
        space = spacings[level]
        ep_rng = np.random.default_rng(seed + 10007 * (i // len(spacings)))
        start = np.stack([1.1 + 0.175 * (np.arange(4) - 1.5), [0.22, 0.32, 0.22, 0.32]], axis=1)
        max_jx = min(0.045, 0.5 * (0.438 - space) - 0.001) if space > 0.35 else 0.045
        max_jx = max(max_jx, 0.003)
        goal = np.stack(
            [1.1 + np.array([-0.24 - space / 2, -space / 2, space / 2, 0.24 + space / 2]),
             [1.79, 1.935, 1.935, 1.79]],
            axis=1,
        )
        start += ep_rng.uniform(-0.012, 0.012, (4, 2))
        goal += ep_rng.uniform([-max_jx, -0.025], [max_jx, 0.025], (4, 2))
        x, y = ep_rng.uniform(-0.035, 0.035, 2)
        circles = [[p_x[0] + x, 0.86 + y, 0.088], [p_x[1] - x, 1.28 - y, 0.088]]
        walls = [[0.24, 1.0, 0.48, 0.8], [1.96, 1.0, 0.48, 0.8]]
        orientation = (i // len(spacings)) % 4
        signs = np.array([1 if orientation % 2 == 0 else -1, 1 if orientation < 2 else -1])
        tf = lambda pts: (np.asarray(pts) - size / 2) * signs + size / 2
        c = np.asarray(circles, dtype=np.float32)
        c[:, :2] = tf(c[:, :2])
        r = np.asarray(walls, dtype=np.float32)
        r[:, :2] = tf(r[:, :2])
        records.append((tf(start), tf(goal), c, r, space))
    start, goal, c, r, levels = [np.array(v, np.float32) for v in zip(*records)]
    sc = ObstacleScene(
        c[:, :, :2], c[:, :, 2], c[:, :, 2] > 0,
        r[:, :, :2], r[:, :, 2:], np.zeros(r.shape[:2], np.float32), r[:, :, 2] > 0,
        np.full(n, size, np.float32), np.ones(n, bool),
    )
    return init(start, goal, sc), levels


def gen_scaleup(seed, n_eps, num_agents, base_spacing=0.235, obs_factor=0.90, min_gap=0.21):
    L = float(np.round(2.0 * np.sqrt(num_agents / 4.0), 2))
    n_obs = int(round(obs_factor * num_agents))
    cfg = EnvConfig(scenario="ScaleUp", num_agents=num_agents, area_size=L, n_obs=n_obs)
    env = LosLidarEnv(cfg)

    def one(key):
        k_ang, k_s, k_g, k_obs = jr.split(key, 4)
        ang = jr.uniform(k_ang, (), minval=0.0, maxval=2.0 * jnp.pi)
        dir_u = jnp.array([jnp.cos(ang), jnp.sin(ang)])
        center_mid = jnp.array([0.5 * L, 0.5 * L]) + jr.uniform(k_ang, (2,), minval=-0.05 * L, maxval=0.05 * L)
        travel_half = 0.25 * L
        c_start = jnp.clip(center_mid - travel_half * dir_u, 0.25 * L, 0.75 * L)
        c_goal = jnp.clip(center_mid + travel_half * dir_u, 0.25 * L, 0.75 * L)

        start_off = env._formation_offsets(k_s, spacing=base_spacing)
        k_gs, k_gj = jr.split(k_g)
        team_scale = jr.uniform(k_gs, (1, 2), minval=1.02, maxval=1.08)
        goal_jitter = jr.uniform(k_gj, (num_agents, 2), minval=-0.012, maxval=0.012)
        goal_off = start_off * team_scale + goal_jitter
        goal_off = goal_off - jnp.mean(goal_off, axis=0, keepdims=True)
        pos = jnp.clip(c_start[None, :] + start_off, 0.18, L - 0.18)
        goal = jnp.clip(c_goal[None, :] + goal_off, 0.18, L - 0.18)

        team_rad_s = jnp.max(jnp.linalg.norm(pos - c_start[None, :], axis=-1)) + cfg.car_radius + cfg.delta_obs + 0.08
        team_rad_g = jnp.max(jnp.linalg.norm(goal - c_goal[None, :], axis=-1)) + cfg.car_radius + cfg.delta_obs + 0.08

        n_pool = max(5 * n_obs, 64)
        k_c, k_r = jr.split(k_obs)
        pool_centers = jr.uniform(k_c, (n_pool, 2), minval=0.20, maxval=L - 0.20)
        pool_radii = jr.uniform(k_r, (n_pool,), minval=0.065, maxval=0.092)

        def accept_step(carry, inp):
            acc_c, acc_r, acc_v, cnt = carry
            c_i, r_i = inp
            ok_sg = (
                (jnp.linalg.norm(c_i - c_start) > (team_rad_s + r_i))
                & (jnp.linalg.norm(c_i - c_goal) > (team_rad_g + r_i))
            )
            dists = jnp.linalg.norm(acc_c - c_i[None, :], axis=-1)
            ok_sep = jnp.all(jnp.where(acc_v, dists > (acc_r + r_i + min_gap), True))
            take = ok_sg & ok_sep & (cnt < n_obs)
            slot = jnp.minimum(cnt, n_obs - 1)
            return (
                jnp.where(take, acc_c.at[slot].set(c_i), acc_c),
                jnp.where(take, acc_r.at[slot].set(r_i), acc_r),
                jnp.where(take, acc_v.at[slot].set(True), acc_v),
                cnt + take.astype(jnp.int32),
            ), None

        init_carry = (
            jnp.full((n_obs, 2), -100.0, dtype=jnp.float32),
            jnp.zeros((n_obs,), dtype=jnp.float32),
            jnp.zeros((n_obs,), dtype=bool),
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

    return jax.jit(jax.vmap(one))(jr.split(jr.PRNGKey(seed), n_eps))


def ep_counts(data):
    n = len(data["safe"])
    safe = data["safe"].all(1)
    los_raw = data["connected"].all(1)
    tree_raw = data["tree_ok"].all(1)
    arr_raw = data["reach"][:, -1]

    los_cf = safe & los_raw
    tree_cf = safe & tree_raw
    arr_cf = safe & arr_raw
    joint = safe & los_raw & arr_raw
    tree_joint = safe & tree_raw & arr_raw

    pct = lambda x: round(100.0 * float(x.sum()) / n, 1)
    return dict(
        n=n,
        safe_cnt=int(safe.sum()), Safe=pct(safe),
        los_cf_cnt=int(los_cf.sum()), LoS=pct(los_cf),
        los_raw_cnt=int(los_raw.sum()), LoS_raw=pct(los_raw),
        tree_cf_cnt=int(tree_cf.sum()), Tree=pct(tree_cf),
        tree_raw_cnt=int(tree_raw.sum()), Tree_raw=pct(tree_raw),
        arr_cf_cnt=int(arr_cf.sum()), Arrival=pct(arr_cf),
        arr_raw_cnt=int(arr_raw.sum()), Arrival_raw=pct(arr_raw),
        joint_cnt=int(joint.sum()), Joint=pct(joint),
        tree_joint_cnt=int(tree_joint.sum()), TreeJoint=pct(tree_joint),
        StepLoS=round(100.0 * float(data["connected"].mean()), 1),
        IndivArrival=round(100.0 * float(data["at_goal"][:, -1].mean()), 1),
        MeanCost=round(float(data["cost"].sum(1).mean()), 2),
        # Mutually exclusive failure breakdown: collision -> descon -> timeout -> joint
        fail_col=int((~safe).sum()),
        fail_discon=int((safe & ~los_raw).sum()),
        fail_timeout=int((safe & los_raw & ~arr_raw).sum()),
    )


def main():
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    four_cases = [
        ("DenseClutter", *gen_dense_clutter(SEED_4, N_4), 240, False),
        ("MixedClutter", *gen_mixed_obstacles(SEED_4, N_4), 260, False),
        ("Switchback", *gen_six_turn_aisle(SEED_4, N_4, sealed=True), 740, True),
        ("Inspection", *gen_inspection(SEED_4, N_4), 300, False),
    ]

    protocol = dict(seed=SEED_4, n=N_4, cases={}, methods={})
    four_summary = []
    diagnostics = {}

    for cname, states, levels, steps, allow_wall_contact in four_cases:
        gap = float(obstacle_gap(states.scene, allow_wall_contact=allow_wall_contact))
        ext = np.asarray(check_all(states))
        assert ext[:, :, 0].min() >= 0.072 and ext[:, :, 1].min() >= 0.122
        assert ext[:, :, 2].max() <= 0.44 and ext[:, :, 3].min() >= 0.05
        protocol["cases"][cname] = dict(
            steps=steps, min_obstacle_gap=round(gap, 4),
            min_obs_clr=round(float(ext[:, :, 0].min()), 4),
            min_robot_sep=round(float(ext[:, :, 1].min()), 4),
            max_tree_len=round(float(ext[:, :, 2].max()), 4),
            min_los_clr=round(float(ext[:, :, 3].min()), 4),
        )
        case_trajs = {}
        for m in FOUR_METHODS:
            data, meta = run_eval(states, m, steps, batch=64, solid=False, save_pos=True)
            data["level"] = levels
            protocol["methods"][m] = meta
            row = dict(case=cname, method=m, **ep_counts(data))
            four_summary.append(row)
            # Save lightweight archive for los_dgppo and gnn_ppo_penalty & vanilla_dgppo
            save_dict = {k: v for k, v in data.items() if k != "range_adj"}
            np.savez_compressed(STUDY_DIR / f"{cname}__{m}.npz", **save_dict)
            if m in ("los_dgppo", "gnn_ppo_penalty", "vanilla_dgppo"):
                case_trajs[m] = data
            print(f"[4-Robot] {cname:13s} | {m:18s} | Safe={row['Safe']:5.1f} LoS={row['LoS']:5.1f} (raw {row['LoS_raw']:5.1f}) "
                  f"Tree={row['Tree']:5.1f} Arr={row['Arrival']:5.1f} Joint={row['Joint']:5.1f} ({row['joint_cnt']}/256)", flush=True)

        # Discordant paired counts: los_dgppo vs gnn_ppo_penalty
        j_ours = case_trajs["los_dgppo"]["safe"].all(1) & case_trajs["los_dgppo"]["connected"].all(1) & case_trajs["los_dgppo"]["reach"][:, -1]
        j_pen = case_trajs["gnn_ppo_penalty"]["safe"].all(1) & case_trajs["gnn_ppo_penalty"]["connected"].all(1) & case_trajs["gnn_ppo_penalty"]["reach"][:, -1]
        diagnostics[f"{cname}_paired_ours_vs_pen"] = dict(
            ours_only=int((j_ours & ~j_pen).sum()),
            pen_only=int((~j_ours & j_pen).sum()),
            both=int((j_ours & j_pen).sum()),
        )

        # Vanilla DGPPO range-connected vs LoS-occluded diagnostic in DenseClutter
        if cname == "DenseClutter":
            vd = case_trajs["vanilla_dgppo"]
            r_conn = np.linalg.matrix_power(vd["range_adj"].astype(int) + np.eye(4, dtype=int), 3).all((-1, -2)).all(1)
            v_safe_reach_rconn = vd["safe"].all(1) & vd["reach"][:, -1] & r_conn
            v_occluded = v_safe_reach_rconn & (~vd["connected"].all(1))
            diagnostics["DenseClutter_vanilla_range_vs_los"] = dict(
                safe_reach_range_connected=int(v_safe_reach_rconn.sum()),
                los_disconnected_by_obstacles=int(v_occluded.sum()),
            )

    with (STUDY_DIR / "four_robot_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(four_summary[0].keys()))
        w.writeheader()
        w.writerows(four_summary)

    # Scale-Up (N = 16, 32, 64, 128) with solid non-overlapping pillars
    scale_summary = []
    for n_ag, n_eps, steps, bsz in [(16, 64, 330, 16), (32, 64, 438, 16), (64, 32, 590, 8), (128, 32, 805, 4)]:
        st_su = gen_scaleup(SEED_SCALE, n_eps, n_ag)
        for m in SCALE_METHODS:
            save_p = (n_ag == 128 and m in ("los_dgppo", "gnn_ppo_penalty"))
            data, _ = run_eval(st_su, m, steps, batch=bsz, solid=True, save_pos=save_p)
            row = dict(N=n_ag, method=m, **ep_counts(data))
            # Also compute mean disconnected steps among episodes with >=1 outage
            discon_steps = (~data["connected"]).sum(1)
            outage_mask = discon_steps > 0
            row["outage_eps"] = int(outage_mask.sum())
            row["mean_outage_steps"] = round(float(discon_steps[outage_mask].mean()), 1) if outage_mask.any() else 0.0
            row["end_connected_among_outage"] = int((outage_mask & data["connected"][:, -1] & data["reach"][:, -1]).sum())
            row["total_indiv_reached"] = int(data["at_goal"][:, -1].sum())
            row["total_indiv_robots"] = int(n_eps * n_ag)
            scale_summary.append(row)
            # Write JSON compatible with plot_experiments.py
            json_rec = dict(
                num_agents=n_ag, episodes=n_eps, variant=m, train_seed=0, eval_seed=SEED_SCALE,
                safety_pct=row["Safe"],
                los_pct=row["LoS"],           # collision-free all-time LoS
                los_raw_pct=row["LoS_raw"],   # unconditioned all-time LoS under solid obstacles
                los_step_pct=row["StepLoS"],  # stepwise LoS under solid obstacles
                arrival_pct=row["Arrival"],
                indiv_arrival_pct=row["IndivArrival"],
                safe_los_reach_pct=row["Joint"],
            )
            (STUDY_DIR / f"ScaleUp__{m}__n{n_ag}__s0.json").write_text(json.dumps(json_rec, indent=2) + "\n")
            print(f"[ScaleUp N={n_ag:3d}] {m:18s} | Safe={row['Safe']:5.1f} LoS_raw={row['LoS_raw']:5.1f} SafeLoS={row['LoS']:5.1f} "
                  f"StepLoS={row['StepLoS']:5.1f} Arr={row['Arrival']:5.1f} Indiv={row['IndivArrival']:5.1f} Joint={row['Joint']:5.1f}", flush=True)

    with (STUDY_DIR / "scaleup_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(scale_summary[0].keys()))
        w.writeheader()
        w.writerows(scale_summary)

    protocol["diagnostics"] = diagnostics
    (STUDY_DIR / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("Diagnostics:", json.dumps(diagnostics, indent=2), flush=True)


if __name__ == "__main__":
    main()
