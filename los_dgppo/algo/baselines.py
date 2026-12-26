"""Paper metrics and rollouts for local, untrained controllers."""

from functools import partial
import jax
import jax.numpy as jnp
import jax.tree_util as jtu

from ..env.los_lidar_env import LosLidarEnv
from ..graph import LocalObsGraph
from .los_dgppo import TrajectoryBatch


def summarize_paper_metrics(batch: TrajectoryBatch) -> dict[str, float]:
    """Report global connectivity and, when recorded, fixed-tree preservation separately."""
    ep_safe = ~jnp.any(batch.any_collision, axis=1)        # (B,) zero robot or obstacle collisions
    ep_los = jnp.all(batch.los_connected, axis=1)          # (B,) all-time G_LoS(x_k) connectivity
    ep_reach_final = batch.all_at_goal[:, -1]              # (B,) all robots inside goal_radius at end
    ep_reach_ever = batch.all_ever_goal[:, -1]             # (B,) all robots visited goal_radius
    ep_safe_los_reach = ep_safe & ep_los & ep_reach_final
    ep_safe_los_visit = ep_safe & ep_los & ep_reach_ever
    ep_task_cost = jnp.sum(batch.task_costs, axis=1)       # (B,) sum_k l_task(x_k, u_k)

    out = dict(
        safety_pct=float(jnp.mean(ep_safe.astype(jnp.float32)) * 100.0),
        los_pct=float(jnp.mean(ep_los.astype(jnp.float32)) * 100.0),
        los_step_pct=float(jnp.mean(batch.los_connected.astype(jnp.float32)) * 100.0),
        safe_los_reach_pct=float(jnp.mean(ep_safe_los_reach.astype(jnp.float32)) * 100.0),
        safe_los_visit_pct=float(jnp.mean(ep_safe_los_visit.astype(jnp.float32)) * 100.0),
        reach_pct=float(jnp.mean(ep_reach_final.astype(jnp.float32)) * 100.0),
        task_cost=float(jnp.mean(ep_task_cost)),
        stage_cost=float(jnp.mean(jnp.sum(batch.stage_costs, axis=1))),
    )
    if batch.tree_preserved is not None:
        ep_tree = jnp.all(batch.tree_preserved, axis=1)
        out["tree_pct"] = float(jnp.mean(ep_tree) * 100.0)
        out["tree_step_pct"] = float(jnp.mean(batch.tree_preserved) * 100.0)
        out["safe_tree_reach_pct"] = float(jnp.mean(ep_safe & ep_tree & ep_reach_final) * 100.0)
    if batch.agent_collision is not None:
        ag_safe = ~jnp.any(batch.agent_collision, axis=1)  # (B, N)
        out["agent_safety_pct"] = float(jnp.mean(ag_safe.astype(jnp.float32)) * 100.0)
    if batch.agent_at_goal is not None:
        ag_reach = batch.agent_at_goal[:, -1, :]           # (B, N)
        out["agent_reach_pct"] = float(jnp.mean(ag_reach.astype(jnp.float32)) * 100.0)
    return out


def reactive_los_cbf_qp_action(env: LosLidarEnv, obs: LocalObsGraph,
                               gamma_cbf: float = 0.30, slack_weight: float = 40.0) -> jnp.ndarray:
    """Legacy two-step predictive controller (historical name only; not a QP).

    For each robot i independently using ONLY its local observation o_{i,k}:
      1) Nominal PD goal controller: u_i^nom = clip(k_p * (p_i^goal - p_i) - k_d * v_i, -1, 1)
      2) Evaluates a 2-step local Euler lookahead (since double integrator has relative degree 2,
         position at k+2 depends on u_{i,k}) against observed local LiDAR points, observed
         neighbors (assuming constant velocity), and observed designated tree links.
         Search a grid with squared violation penalties and refine by projected gradient.
    """
    cfg = env.cfg
    dt = cfg.dt

    # Build a 49-point candidate set in [-1, 1]^2
    grid_1d = jnp.linspace(-1.0, 1.0, 7)
    gx, gy = jnp.meshgrid(grid_1d, grid_1d)
    grid_u = jnp.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)  # (49, 2)

    def per_robot(ego_f, node_f, edge_f, gate_f):
        vel = ego_f[:2]
        goal_vec = ego_f[2:4]
        u_nom = jnp.clip(0.35 * goal_vec - 0.45 * vel, -1.0, 1.0)
        candidates = jnp.concatenate([u_nom[None, :], jnp.zeros((1, 2)), grid_u], axis=0)  # (51, 2)

        # Extract local neighbor slots (slots 2 .. 2+12) and LiDAR slots (slots 14 .. 30)
        nbr_edges = edge_f[2:14]
        nbr_valid = gate_f[2:14] > 0.0
        nbr_is_tree = nbr_edges[:, 5] > 0.5
        ep = nbr_edges[:, 0:2]
        ev = nbr_edges[:, 2:4]

        lidar_pts = node_f[14:30, 0:2]
        lidar_valid = node_f[14:30, 7] > 0.5

        def eval_candidate(u):
            # 2-step double-integrator displacement relative to p_{i,k}:
            # p_{k+1} - p_k = dt * v_k; v_{k+1} = clip(v_k + dt * a_max * u)
            # p_{k+2} - p_k = dt * v_k + dt * v_{k+1}
            v1 = jnp.clip(vel + dt * cfg.a_max * u, -cfg.v_max, cfg.v_max)
            dp = dt * vel + dt * v1  # ego displacement at k+2

            # Predicted obstacle distance from local LiDAR point cloud
            d_obs = jnp.min(jnp.where(lidar_valid, jnp.linalg.norm(lidar_pts - dp[None, :], axis=-1), cfg.r_lidar))
            h1 = ((cfg.car_radius + cfg.delta_obs) - d_obs) / (cfg.car_radius + cfg.delta_obs)

            # Predicted neighbor relative vector ep_pred = (p_j + 2*dt*v_j) - (p_i + dp) = ep + 2*dt*(vel + ev) - dp
            ep_pred = ep + 2.0 * dt * (vel[None, :] + ev) - dp[None, :]
            d_nbr = jnp.linalg.norm(ep_pred + 1e-8, axis=-1)
            d_col = jnp.min(jnp.where(nbr_valid, d_nbr, cfg.r_sense))
            h2 = ((2.0 * cfg.car_radius + cfg.delta_col) - d_col) / (2.0 * cfg.car_radius + cfg.delta_col)

            # Predicted tree range
            has_tree = jnp.any(nbr_is_tree & nbr_valid)
            h3 = jnp.where(
                has_tree,
                jnp.max(jnp.where(nbr_is_tree & nbr_valid, (d_nbr - cfg.r_los_max) / cfg.r_los_max, -1.0)),
                -1.0,
            )

            # Predicted LiDAR point-to-segment visibility
            rel_lidar_pred = lidar_pts - dp[None, :]  # (16, 2)

            def link_occ(e_vec, active):
                denom = jnp.sum(e_vec * e_vec) + 1e-8
                lam = jnp.clip(jnp.sum(rel_lidar_pred * e_vec[None, :], axis=-1) / denom, 0.0, 1.0)
                ds = jnp.linalg.norm(rel_lidar_pred - lam[:, None] * e_vec[None, :], axis=-1)
                c_min = jnp.where(jnp.any(lidar_valid), jnp.min(jnp.where(lidar_valid, ds, cfg.r_lidar)), cfg.r_lidar)
                return jnp.where(active, (cfg.r_los_thr - c_min) / cfg.r_los_thr, -1.0)

            h4_all = jax.vmap(link_occ)(ep_pred, nbr_is_tree & nbr_valid)
            h4 = jnp.where(has_tree, jnp.max(h4_all), -1.0)

            viol = (
                jnp.square(jnp.maximum(0.0, h1 + 0.05))
                + jnp.square(jnp.maximum(0.0, h2 + 0.05))
                + jnp.square(jnp.maximum(0.0, h3 + 0.02))
                + jnp.square(jnp.maximum(0.0, h4 + 0.05))
            )
            return jnp.sum(jnp.square(u - u_nom)) + slack_weight * viol

        objs = jax.vmap(eval_candidate)(candidates)
        best_u = candidates[jnp.argmin(objs)]
        # 2 projected-gradient polish steps on the smooth objective
        for _ in range(2):
            g = jax.grad(eval_candidate)(best_u)
            best_u = jnp.clip(best_u - 0.05 * g / (jnp.linalg.norm(g) + 1.0), -1.0, 1.0)
        return best_u

    return jax.vmap(per_robot)(obs.ego_feat, obs.node_feat, obs.edge_feat, obs.attn_gate)


def rollout_reactive_baseline(env: LosLidarEnv, keys: jnp.ndarray,
                              record_obs: bool = False) -> TrajectoryBatch:
    """Preserve the original two-step controller for historical reproductions."""
    return rollout_baseline(env, keys, partial(reactive_los_cbf_qp_action, env), record_obs)


@partial(jax.jit, static_argnames=("env", "act_fn", "record_obs"))
def rollout_baseline(env: LosLidarEnv, keys: jnp.ndarray, act_fn,
                     record_obs: bool = False) -> TrajectoryBatch:
    """Vectorized rollout of a deterministic controller returning actions only."""

    def single_ep(ep_key):
        init_graph = env.reset(ep_key)
        init_stripped = init_graph.strip_env_state() if record_obs else None

        def body(graph, _):
            action = act_fn(graph)
            next_graph, _, active_heads, _, info = env.step(graph, action)
            if record_obs:
                step_out = (
                    next_graph.strip_env_state(),
                    action,
                    jnp.zeros((env.num_agents,), dtype=jnp.float32),
                    info["stage_cost"],
                    info["task_cost"],
                    active_heads,
                    info["any_collision"],
                    info["los_connected"],
                    info["all_at_goal"],
                    info["all_ever_reached"],
                    info["agent_collision"],
                    info["at_goal"],
                )
            else:
                step_out = (
                    info["stage_cost"],
                    info["task_cost"],
                    info["any_collision"],
                    info["los_connected"],
                    info["all_at_goal"],
                    info["all_ever_reached"],
                    info["agent_collision"],
                    info["at_goal"],
                )
            return next_graph, (step_out, info["tree_preserved"])

        _, (outs, tree_preserved) = jax.lax.scan(body, init_graph, None, length=env.max_episode_steps)
        if record_obs:
            (next_stripped_seq, actions, log_pis, stage_costs, task_costs,
             heads, any_col, los_conn, all_goal, all_ever, ag_col, ag_goal) = outs
            obs_seq = jtu.tree_map(
                lambda x0, xs: jnp.concatenate([x0[None], xs], axis=0),
                init_stripped,
                next_stripped_seq,
            )
        else:
            (stage_costs, task_costs, any_col, los_conn,
             all_goal, all_ever, ag_col, ag_goal) = outs
            obs_seq, actions, log_pis, heads = None, None, None, None

        return TrajectoryBatch(
            obs_seq=obs_seq,
            actions=actions,
            log_pis=log_pis,
            stage_costs=stage_costs,
            task_costs=task_costs,
            heads=heads,
            any_collision=any_col,
            los_connected=los_conn,
            all_at_goal=all_goal,
            all_ever_goal=all_ever,
            agent_collision=ag_col,
            agent_at_goal=ag_goal,
            tree_preserved=tree_preserved,
        )

    return jax.vmap(single_ep)(keys)
