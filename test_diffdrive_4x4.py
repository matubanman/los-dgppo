#!/usr/bin/env python3
"""Zero-shot evaluation of frozen LoS-DGPPO checkpoint on 4m x 4m differential-drive robots.

Physical arena & robot specifications from user:
  - Arena: 4.0 m x 4.0 m indoor motion-capture workspace
  - Differential-drive kinematics:
        x_dot = v * cos(theta)
        y_dot = v * sin(theta)
        theta_dot = omega
  - Max linear speed:   |v| <= 0.25 m/s  (tested in both Forward-Only [0, 0.25] and Bidirectional [-0.25, 0.25])
  - Max angular speed:  |omega| <= 3.0 rad/s
  - Wheel motor inertia: finite linear accel |v_dot| <= a_v_max (1.25 m/s^2)
                         finite angular accel |omega_dot| <= a_w_max (12.0 rad/s^2)
  - Continuous-time sub-stepped physics at dt_phys = 0.02 s (50 Hz), checking collisions
    and physical LoS connectivity on the TRUE axle center p_c at EVERY physics tick.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from los_dgppo.env.geometry import (
    ObstacleScene,
    _ray_boundary_alpha,
    _ray_circles_alpha,
    _ray_rects_alpha,
    pairwise_segment_clearance,
    point_to_obstacles_dist,
    point_to_segment_projection,
)
from los_dgppo.env.los_lidar_env import EnvConfig, EnvState, LosLidarEnv
from los_dgppo.nn import ActorNet
from scenario_study.maps import layouts as study_layouts

ROOT = Path(__file__).resolve().parent


def wrap_angle(a: jnp.ndarray) -> jnp.ndarray:
    return jnp.arctan2(jnp.sin(a), jnp.cos(a))


def scale_scene(scene: ObstacleScene, s_l: float) -> ObstacleScene:
    return ObstacleScene(
        circle_centers=jnp.where(scene.circle_valid[..., None], scene.circle_centers * s_l, -100.0 * s_l),
        circle_radii=scene.circle_radii * s_l,
        circle_valid=scene.circle_valid,
        rect_centers=jnp.where(scene.rect_valid[..., None], scene.rect_centers * s_l, -100.0 * s_l),
        rect_wh=scene.rect_wh * s_l,
        rect_theta=scene.rect_theta,
        rect_valid=scene.rect_valid,
        area_size=scene.area_size * s_l,
        include_boundary_walls=scene.include_boundary_walls,
    )


def load_frozen_actor(method_name: str = "los_dgppo"):
    folder = ROOT / "pretrained" / f"{method_name}_n4_s0"
    if not folder.is_dir():
        folder = ROOT / "runs" / "RandomClutter" / f"{method_name}_n4_s0"
    config = yaml.safe_load((folder / "config.yaml").read_text())
    cfg = EnvConfig(**config["env_cfg"])
    net_cfg = config["algo_cfg"]
    net = ActorNet(
        action_dim=2,
        embed_dim=net_cfg["embed_dim"],
        n_heads=net_cfg["n_heads"],
        gnn_layers=net_cfg["actor_gnn_layers"],
    )
    ckpt_path = folder / "checkpoints" / "best" / "checkpoint.pkl"
    weights = pickle.loads(ckpt_path.read_bytes())
    return cfg, net, weights["actor"]


def build_diffdrive_rollout(
    sim_cfg: EnvConfig,
    net: ActorNet,
    s_l: float,
    v_max_real: float = 0.25,
    w_max_real: float = 3.0,
    a_v_max: float = 1.25,
    a_w_max: float = 12.0,
    mode: str = "bidirectional",  # "forward_only", "bidirectional", "lookahead"
    lookahead_l: float = 0.06,
    r_body_real: float | None = None,
    dt_phys: float = 0.02,
    substeps_per_policy: int = 6,  # 6 * 0.02 = 0.12 s outer policy period (8.33 Hz)
    outer_steps: int = 260,
    k_omega: float = 6.0,
):
    """Build JIT-compiled, vectorized differential-drive simulator in physical meters/seconds."""
    env_norm = LosLidarEnv(sim_cfg)
    n = sim_cfg.num_agents
    if r_body_real is None:
        r_body_real = sim_cfg.car_radius * s_l  # 0.05 * 2.0 = 0.10 m

    # Physical thresholds scaled by s_l
    r_los_max_real = sim_cfg.r_los_max * s_l      # 0.44 * 2.0 = 0.88 m
    r_los_0_real = sim_cfg.r_los_0 * s_l          # 0.005 * 2.0 = 0.01 m
    goal_tol_real = 0.07 * s_l                    # 0.07 * 2.0 = 0.14 m
    d_col_phys = 2.0 * r_body_real                # true physical body-to-body contact

    # Velocity scale S_V mapping physical m/s <-> normalized policy m/s
    # Max Euclidean speed in sim can reach sqrt(2)*0.5 = 0.707, nominal axis is 0.50.
    # Using s_v = v_max_real / sim_cfg.v_max (= 0.5 for 0.25 / 0.50) preserves exact dimensionless ratio:
    # dt_outer = (s_l / s_v) * dt_sim = (2.0 / 0.5) * 0.03 = 0.12 s!
    dt_outer = dt_phys * substeps_per_policy
    s_v = (s_l * sim_cfg.dt) / dt_outer  # exact kinematic consistency: dx_norm = dx_real / s_l = (v_real / s_v) * dt_sim

    # Base LiDAR ray angles in body frame; rotated by car heading theta_i at each scan,
    # then de-rotated by mocap heading theta_i back to world-aligned local frame
    base_angles = jnp.linspace(0.0, 2.0 * jnp.pi, sim_cfg.n_rays, endpoint=False)

    def single_episode(actor_params, init_state_norm: EnvState, init_theta: jnp.ndarray):
        pos_c0 = init_state_norm.pos * s_l
        goal_real = init_state_norm.goal * s_l
        tree = init_state_norm.tree
        scene_real = scale_scene(init_state_norm.scene, s_l)
        area_real = scene_real.area_size

        v0 = jnp.zeros((n,), dtype=jnp.float32)
        w0 = jnp.zeros((n,), dtype=jnp.float32)

        def check_phys_step(pos_c):
            # True physical collision check at axle center p_c with physical car radius r_body_real
            d_obs = jax.vmap(lambda p: point_to_obstacles_dist(p, scene_real, include_boundary=False))(pos_c)
            obs_coll = jnp.any(d_obs < r_body_real)

            diff = pos_c[:, None, :] - pos_c[None, :, :]
            eye = jnp.eye(n, dtype=bool)
            d_pair = jnp.linalg.norm(diff + eye[:, :, None] * 1e-6, axis=-1)
            d_pair = jnp.where(eye, 1e6, d_pair)
            ag_coll = jnp.any(d_pair < d_col_phys)
            min_ag_dist = jnp.min(d_pair)
            min_obs_clr = jnp.min(d_obs - r_body_real)

            # True physical LoS graph G(x) connectivity check
            seg_clr = pairwise_segment_clearance(pos_c, scene_real)
            adj = (~eye) & (d_pair <= r_los_max_real) & (seg_clr >= r_los_0_real)
            reach_mat = jnp.eye(n, dtype=jnp.float32) + adj.astype(jnp.float32)
            # N=4 -> 3 hops suffices
            conn_mat = jnp.linalg.matrix_power(reach_mat, n - 1) > 0.5
            los_conn = jnp.all(conn_mat)
            min_tree_los_clr = jnp.min(jnp.where(tree, seg_clr, 1e6))
            max_tree_len = jnp.max(jnp.where(tree, d_pair, 0.0))
            return obs_coll | ag_coll, los_conn, min_ag_dist, min_obs_clr, min_tree_los_clr, max_tree_len

        def outer_tick(carry, _):
            pos_c, theta, v_lin, w_ang = carry

            # Controlled reference point (p_c for axle-centered modes, p_c + l*[cos, sin] for lookahead)
            heading_vec = jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=-1)
            perp_vec = jnp.stack([-jnp.sin(theta), jnp.cos(theta)], axis=-1)
            if mode == "lookahead":
                pos_ctrl = pos_c + lookahead_l * heading_vec
                vel_ctrl = v_lin[:, None] * heading_vec + (lookahead_l * w_ang)[:, None] * perp_vec
            else:
                pos_ctrl = pos_c
                vel_ctrl = v_lin[:, None] * heading_vec

            # Normalize physical state into frozen policy's unit system
            pos_norm = pos_ctrl / s_l
            vel_norm = jnp.clip(vel_ctrl / s_v, -sim_cfg.v_max, sim_cfg.v_max)
            goal_norm = goal_real / s_l

            # Simulate onboard 2D LiDAR mounted at pos_ctrl with car yaw theta_i,
            # then rotate points back into world-aligned relative frame via mocap yaw theta_i.
            # Note: uniform 32 rays rotated by theta_i sample shifted world angles (theta_i + base_angles)!
            def scan_robot(p_i_real, th_i):
                world_angles = th_i + base_angles
                dirs_world = jnp.stack([jnp.cos(world_angles), jnp.sin(world_angles)], axis=-1)
                max_rng_real = sim_cfg.r_lidar * s_l
                ray_vecs = dirs_world * max_rng_real
                r_max_sq = jnp.asarray(max_rng_real * max_rng_real, dtype=jnp.float32)

                def single_ray(rv):
                    ac = _ray_circles_alpha(
                        p_i_real, rv, r_max_sq,
                        scene_real.circle_centers, scene_real.circle_radii, scene_real.circle_valid,
                    )
                    ar = _ray_rects_alpha(
                        p_i_real, rv,
                        scene_real.rect_centers, scene_real.rect_wh, scene_real.rect_theta, scene_real.rect_valid,
                    )
                    alpha = jnp.minimum(ac, ar)
                    ab = _ray_boundary_alpha(p_i_real, rv, scene_real.area_size)
                    return jnp.where(scene_real.include_boundary_walls, jnp.minimum(alpha, ab), alpha)

                alphas = jax.vmap(single_ray)(ray_vecs)
                hit_mask = alphas <= 1.0
                clamped = jnp.minimum(alphas, 1.0)
                ranges_norm = (clamped * max_rng_real) / s_l
                rel_hits_norm = ranges_norm[:, None] * dirs_world
                return rel_hits_norm, ranges_norm, hit_mask

            rel_hits_n, ranges_n, hit_mask_n = jax.vmap(scan_robot)(pos_ctrl, theta)

            # Build normalized EnvState and query frozen ActorNet
            dummy_st = EnvState(
                pos=pos_norm,
                vel=vel_norm,
                goal=goal_norm,
                tree=tree,
                scene=init_state_norm.scene,
                step_count=jnp.asarray(0, dtype=jnp.int32),
                ever_reached=jnp.zeros((n,), dtype=bool),
            )
            # Inject exact rotated onboard LiDAR hits into sensor quantities
            ep = pos_norm[None, :, :] - pos_norm[:, None, :]
            ev = vel_norm[None, :, :] - vel_norm[:, None, :]
            eye = jnp.eye(n, dtype=bool)
            dist_ij = jnp.linalg.norm(ep + eye[:, :, None] * 1e-6, axis=-1)
            dist_ij = jnp.where(eye, 1e6, dist_ij)
            in_obs = (~eye) & (dist_ij < sim_cfg.r_sense)

            def per_robot_occ(y_i, valid_y, ep_i, obs_i, tree_i):
                has_hit = jnp.any(valid_y)

                def per_nbr(e_vec, is_o, is_t):
                    lam_all, dseg_all = point_to_segment_projection(y_i, e_vec)
                    dseg_m = jnp.where(valid_y, dseg_all, 1e6)
                    b_s = jnp.argmin(dseg_m)
                    c_obs = jnp.where(has_hit, dseg_m[b_s], sim_cfg.r_lidar)
                    c_t = jnp.where(is_o, c_obs, jnp.where(is_t, 0.0, sim_cfg.r_lidar))
                    lam_s = jnp.where(is_o & has_hit, lam_all[b_s], 0.0)
                    n_o = jnp.where((is_o & has_hit)[None], y_i[b_s] - lam_s * e_vec, jnp.zeros((2,)))
                    return c_t, lam_s, n_o, dseg_m

                return jax.vmap(per_nbr)(ep_i, obs_i, tree_i)

            c_tilde, lam_star, n_occ, dseg_all = jax.vmap(per_robot_occ)(
                rel_hits_n, hit_mask_n, ep, in_obs, tree
            )
            sq = dict(
                rel_hits=rel_hits_n,
                ranges=ranges_n,
                hit_mask=hit_mask_n,
                ep=ep,
                ev=ev,
                dist_ij=dist_ij,
                in_obs=in_obs,
                c_tilde=c_tilde,
                lam_star=lam_star,
                n_occ=n_occ,
                dseg_all=dseg_all,
            )
            obs_graph = env_norm.build_obs_graph(dummy_st, sq)
            mean_act, _ = net.apply(actor_params, obs_graph.strip_env_state())
            act_norm = jnp.tanh(mean_act)  # in [-1, 1]^2

            # Desired planar velocity vector in physical m/s at end of outer tick
            v_next_norm = jnp.clip(vel_norm + sim_cfg.dt * sim_cfg.a_max * act_norm, -sim_cfg.v_max, sim_cfg.v_max)
            v_des_2d = v_next_norm * s_v
            # Clamp Euclidean speed strictly to physical v_max_real (0.25 m/s)
            speed_des = jnp.linalg.norm(v_des_2d + 1e-8, axis=-1, keepdims=True)
            scale_sp = jnp.minimum(1.0, v_max_real / jnp.maximum(speed_des, 1e-6))
            v_des_2d = v_des_2d * scale_sp

            # Sub-step continuous-time differential-drive kinematics + actuator rate limits
            def phys_substep(p_carry, _):
                pc, th, vl, wa, any_c, all_l, min_ag, min_ob, min_los, max_len = p_carry
                h_v = jnp.stack([jnp.cos(th), jnp.sin(th)], axis=-1)
                p_v = jnp.stack([-jnp.sin(th), jnp.cos(th)], axis=-1)

                sp = jnp.linalg.norm(v_des_2d + 1e-9, axis=-1)
                th_des = jnp.arctan2(v_des_2d[:, 1], v_des_2d[:, 0])
                e_fwd = wrap_angle(th_des - th)

                if mode == "lookahead":
                    v_cmd = jnp.sum(v_des_2d * h_v, axis=-1)
                    w_cmd = jnp.sum(v_des_2d * p_v, axis=-1) / lookahead_l
                    v_cmd = jnp.clip(v_cmd, -v_max_real, v_max_real)
                    w_cmd = jnp.clip(w_cmd, -w_max_real, w_max_real)
                elif mode == "forward_only":
                    v_cmd = jnp.where(sp > 0.008, sp * jnp.maximum(0.0, jnp.cos(e_fwd)), 0.0)
                    w_cmd = jnp.where(sp > 0.008, k_omega * e_fwd, 0.0)
                    v_cmd = jnp.clip(v_cmd, 0.0, v_max_real)
                    w_cmd = jnp.clip(w_cmd, -w_max_real, w_max_real)
                elif mode == "bidirectional":
                    # Symmetric fore-aft diff-drive tracking: never needs > 90 deg turn
                    use_rev = jnp.abs(e_fwd) > (0.5 * jnp.pi)
                    e_axis = jnp.where(use_rev, wrap_angle(e_fwd + jnp.pi), e_fwd)
                    v_proj = sp * jnp.cos(e_fwd)  # naturally positive when forward, negative when reverse
                    # Attenuate linear speed when misaligned so the car pivots cleanly without wide arcs
                    v_cmd = jnp.where(sp > 0.008, v_proj * jnp.square(jnp.cos(e_axis)), 0.0)
                    w_cmd = jnp.where(sp > 0.008, k_omega * e_axis, 0.0)
                    v_cmd = jnp.clip(v_cmd, -v_max_real, v_max_real)
                    w_cmd = jnp.clip(w_cmd, -w_max_real, w_max_real)
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                # Apply finite motor linear & angular acceleration limits
                dv = jnp.clip(v_cmd - vl, -a_v_max * dt_phys, a_v_max * dt_phys)
                dw = jnp.clip(w_cmd - wa, -a_w_max * dt_phys, a_w_max * dt_phys)
                vl_next = jnp.clip(vl + dv, -v_max_real if mode != "forward_only" else 0.0, v_max_real)
                wa_next = jnp.clip(wa + dw, -w_max_real, w_max_real)

                # Exact unicycle arc / midpoint integration over dt_phys
                th_mid = th + 0.5 * wa_next * dt_phys
                pc_next = pc + (vl_next * dt_phys)[:, None] * jnp.stack([jnp.cos(th_mid), jnp.sin(th_mid)], axis=-1)
                pc_next = jnp.clip(pc_next, r_body_real, area_real - r_body_real)
                th_next = wrap_angle(th + wa_next * dt_phys)

                c_step, l_step, d_ag_s, d_ob_s, d_los_s, len_s = check_phys_step(pc_next)
                return (
                    pc_next,
                    th_next,
                    vl_next,
                    wa_next,
                    any_c | c_step,
                    all_l & l_step,
                    jnp.minimum(min_ag, d_ag_s),
                    jnp.minimum(min_ob, d_ob_s),
                    jnp.minimum(min_los, d_los_s),
                    jnp.maximum(max_len, len_s),
                ), None

            c0, l0, ag0, ob0, los0, len0 = check_phys_step(pos_c)
            init_sub = (pos_c, theta, v_lin, w_ang, c0, l0, ag0, ob0, los0, len0)
            (pos_next, th_next, vl_next, wa_next, step_coll, step_los, min_ag, min_ob, min_los, max_len), _ = (
                jax.lax.scan(phys_substep, init_sub, None, length=substeps_per_policy)
            )

            goal_err = jnp.linalg.norm(pos_next - goal_real, axis=-1)
            all_at_goal = jnp.all(goal_err <= goal_tol_real)

            rec = dict(
                pos=pos_next,
                theta=th_next,
                v_lin=vl_next,
                w_ang=wa_next,
                safe=~step_coll,
                connected=step_los,
                reach=all_at_goal,
                max_goal_err=jnp.max(goal_err),
                min_ag_dist=min_ag,
                min_obs_clr=min_ob,
                min_tree_los_clr=min_los,
                max_tree_len=max_len,
            )
            return (pos_next, th_next, vl_next, wa_next), rec

        _, hist = jax.lax.scan(outer_tick, (pos_c0, init_theta, v0, w0), None, length=outer_steps)
        return hist

    return jax.jit(jax.vmap(single_episode, in_axes=(None, 0, 0)))


def make_states(case_name: str, seed: int, n_eps: int):
    if case_name in ("DenseClutter", "Inspection", "Switchback"):
        states, _ = study_layouts(case_name, seed, n_eps)
        return states
    elif case_name == "LCorridor":
        env_lc = LosLidarEnv(EnvConfig(scenario="LCorridor", num_agents=4, area_size=2.0, max_steps=260))
        keys = jax.random.split(jax.random.PRNGKey(seed), n_eps)
        return jax.jit(jax.vmap(env_lc._reset_l_corridor))(keys)
    elif case_name == "NarrowDoorway":
        env_nd = LosLidarEnv(EnvConfig(scenario="NarrowDoorway", num_agents=4, area_size=2.0, max_steps=260))
        keys = jax.random.split(jax.random.PRNGKey(seed), n_eps)
        return jax.jit(jax.vmap(env_nd._reset_narrow_doorway))(keys)
    else:
        raise ValueError(case_name)


def summarize(hist: dict) -> dict:
    safe_ep = np.all(hist["safe"], axis=1)
    los_ep = np.all(hist["connected"], axis=1)
    reach_ep = hist["reach"][:, -1]
    joint_ep = safe_ep & los_ep & reach_ep
    return dict(
        n=int(len(safe_ep)),
        safe_pct=float(np.mean(safe_ep) * 100.0),
        los_pct=float(np.mean(los_ep) * 100.0),
        arrival_pct=float(np.mean(reach_ep) * 100.0),
        joint_pct=float(np.mean(joint_ep) * 100.0),
        min_ag_dist_m=float(np.min(hist["min_ag_dist"])),
        p5_obs_clr_m=float(np.percentile(np.min(hist["min_obs_clr"], axis=1), 5)),
        p5_los_clr_m=float(np.percentile(np.min(hist["min_tree_los_clr"], axis=1), 5)),
        median_final_err_m=float(np.median(hist["max_goal_err"][:, -1])),
        max_speed_mps=float(np.max(np.abs(hist["v_lin"]))),
        max_omega_rps=float(np.max(np.abs(hist["w_ang"]))),
    )


def main():
    sim_cfg, net, actor_params = load_frozen_actor("los_dgppo")
    out_dir = ROOT / "results" / "diffdrive_4x4_study"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Exact 4.0m x 4.0m arena scaling for each 4-robot task:
    #   DenseClutter (2.0m -> 4.0m, S_L=2.0, r_body=0.10m)
    #   LCorridor    (2.0m -> 4.0m, S_L=2.0, r_body=0.10m)  [Sec. VI-A Hardware Task 1]
    #   NarrowDoorway(2.0m -> 4.0m, S_L=2.0, r_body=0.10m)  [Sec. VI-A Hardware Task 2]
    #   Inspection   (2.2m -> 4.0m, S_L=4.0/2.2=1.818, r_body=0.091m)
    cases = [
        ("DenseClutter", 2.0, 280, 256),
        ("Inspection", 4.0 / 2.2, 320, 256),
        ("LCorridor", 2.0, 300, 128),
        ("NarrowDoorway", 2.0, 300, 128),
        ("Switchback", 2.0, 820, 256),
    ]
    modes = [
        ("bidirectional", 0.0, None),
        ("forward_only", 0.0, None),
        ("lookahead", 0.06, 0.08),  # r_body=0.08m + l=0.06m = 0.14m <= r_obs=0.144m
        ("lookahead", 0.06, None),  # r_body=0.10m + l=0.06m (uncompensated body radius test)
    ]

    all_rows = []
    rng = np.random.default_rng(20261215)

    for case_name, s_l, steps, n_eps in cases:
        states = make_states(case_name, 20261213, n_eps)
        # Random initial headings in [-pi, pi] (cars NOT pre-aligned with paths!)
        init_thetas = jnp.asarray(rng.uniform(-np.pi, np.pi, size=(n_eps, 4)).astype(np.float32))

        for mode, l_off, r_override in modes:
            r_b = r_override if r_override is not None else (sim_cfg.car_radius * s_l)
            tag = f"{mode}(r={r_b:.2f}m" + (f",l={l_off:.2f}m)" if mode == "lookahead" else ")")
            t0 = time.perf_counter()
            fn = build_diffdrive_rollout(
                sim_cfg,
                net,
                s_l=s_l,
                v_max_real=0.25,
                w_max_real=3.0,
                a_v_max=1.25,
                a_w_max=12.0,
                mode=mode,
                lookahead_l=l_off,
                r_body_real=r_b,
                dt_phys=0.02,
                substeps_per_policy=6,
                outer_steps=steps,
            )
            hist = jax.device_get(fn(actor_params, states, init_thetas))
            dt_s = time.perf_counter() - t0
            stats = summarize(hist)
            row = dict(case=case_name, arena_m=round(float(states.scene.area_size[0] * s_l), 2),
                       scale_s_l=round(s_l, 3), controller=tag, **stats)
            all_rows.append(row)
            print(
                f"[{case_name:13s} | {row['arena_m']:.1f}x{row['arena_m']:.1f}m | {tag:28s}] "
                f"Safe={stats['safe_pct']:5.1f}%  LoS={stats['los_pct']:5.1f}%  "
                f"Arr={stats['arrival_pct']:5.1f}%  Joint={stats['joint_pct']:5.1f}%  "
                f"v_max={stats['max_speed_mps']:.3f}  w_max={stats['max_omega_rps']:.2f}  ({dt_s:.1f}s)",
                flush=True,
            )
            if mode == "bidirectional" and r_override is None:
                # Save trajectories of first 8 episodes for visualization
                st_np = jax.device_get(states)
                sc_real = jax.device_get(scale_scene(states.scene, s_l))
                np.savez_compressed(
                    out_dir / f"traj_{case_name}_bidirectional.npz",
                    pos=hist["pos"][:8],
                    theta=hist["theta"][:8],
                    v_lin=hist["v_lin"][:8],
                    w_ang=hist["w_ang"][:8],
                    safe=hist["safe"][:8],
                    connected=hist["connected"][:8],
                    reach=hist["reach"][:8],
                    start=(st_np.pos[:8] * s_l),
                    goal=(st_np.goal[:8] * s_l),
                    tree=st_np.tree[:8],
                    init_theta=np.asarray(init_thetas[:8]),
                    r_body=r_b,
                    r_los_max=sim_cfg.r_los_max * s_l,
                    r_los_0=sim_cfg.r_los_0 * s_l,
                    area_size=sc_real.area_size[:8],
                    circle_centers=sc_real.circle_centers[:8],
                    circle_radii=sc_real.circle_radii[:8],
                    circle_valid=sc_real.circle_valid[:8],
                    rect_centers=sc_real.rect_centers[:8],
                    rect_wh=sc_real.rect_wh[:8],
                    rect_valid=sc_real.rect_valid[:8],
                )

    (out_dir / "summary.json").write_text(json.dumps(all_rows, indent=2))


if __name__ == "__main__":
    main()
