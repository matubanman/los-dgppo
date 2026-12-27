"""Heterogeneous Dual-Policy & 5-Head Root-Bottleneck DGCBF Algorithm (Het-LoS-DGPPO).

Implements:
  1. HetActorNet: Strictly decoupled Leader policy pi_{theta_L}(u_0 | o_0) and
     parameter-shared anonymous Follower policy pi_{theta_F}(u_i | o_i) (i = 1..N-1),
     acting directly in instantaneous body frame F_{i,k}^{body} with zero goal leakage
     and ZERO online safety filter.
  2. HetBarrierCriticNet: Heterogeneous 5-head neural DGCBF critic V_psi^{h^(1:5)}(o_{i,k})
     distilling local output-feedback barriers (h^(1)..h^(4)) AND the privileged global
     min-max root connectivity bottleneck h_i^{root}(x_k) (h^(5)).
  3. HetCentralizedCostCriticNet: Translation-invariant CTDE team cost critic V_phi^l(x_k)
     fusing local graph embeddings with pairwise relative positions and goal offsets
     (used strictly during offline CTDE training, discarded at execution).
  4. HetLosDgppoAlgo: Dual-rollout constrained policy optimization on GPU.
"""

import functools as ft
import pickle
import sys
from pathlib import Path
from typing import NamedTuple, Optional

import flax.linen as nn
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
import optax
from flax.training.train_state import TrainState

_LOS_DGPPO_ROOT = str(Path(__file__).resolve().parents[3] / "los_dgppo")
if _LOS_DGPPO_ROOT not in sys.path:
    sys.path.insert(0, _LOS_DGPPO_ROOT)

from los_dgppo.nn.gnn import RoleGatedLocalGNN, SingleRobotLocalGNN  # noqa: E402
from los_dgppo.nn.mlp import MLP, ortho_init  # noqa: E402
from los_dgppo.nn.policy import (  # noqa: E402
    STD_MAX,
    STD_MIN,
    sample_tanh_gaussian,
    tanh_gaussian_log_prob_and_entropy,
)

from het_env import HetLosEnv, HetObsGraph  # noqa: E402


# =============================================================================
# 1. Heterogeneous Neural Networks
# =============================================================================
class _SingleRolePolicyHead(nn.Module):
    action_dim: int = 2
    embed_dim: int = 64
    n_heads: int = 4
    gnn_layers: int = 2

    @nn.compact
    def __call__(self, ego_feat: jnp.ndarray, node_feat: jnp.ndarray,
                 edge_feat: jnp.ndarray, attn_gate: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        feat = SingleRobotLocalGNN(
            embed_dim=self.embed_dim, n_heads=self.n_heads, n_layers=self.gnn_layers
        )(ego_feat, node_feat, edge_feat, attn_gate)
        h = MLP((64, 64), act_final=True)(feat)
        mean = nn.Dense(self.action_dim, kernel_init=ortho_init(0.01))(h)
        raw_std = nn.Dense(
            self.action_dim,
            kernel_init=ortho_init(0.01),
            bias_init=nn.initializers.constant(-0.4),
        )(h)
        std = STD_MIN + (STD_MAX - STD_MIN) * jax.nn.sigmoid(raw_std)
        return mean, std


class HetActorNet(nn.Module):
    """Heterogeneous decentralized policy:
      - Robot 0 (Advanced Leader): dedicated GNN + policy head reading geodesic waypoints + escorts
      - Robots 1..N-1 (Ordinary Followers): shared GNN + policy head reading strictly anonymous
        camera/LiDAR + dynamic RWPC roles (zero goal, zero global frame, zero wireless comm).
    """
    action_dim: int = 2
    embed_dim: int = 64
    n_heads: int = 4
    gnn_layers: int = 2
    heterogeneous: bool = True

    @nn.compact
    def __call__(self, obs: HetObsGraph) -> tuple[jnp.ndarray, jnp.ndarray]:
        if not self.heterogeneous:
            shared = nn.vmap(
                _SingleRolePolicyHead,
                variable_axes={"params": None},
                split_rngs={"params": False},
                in_axes=(0, 0, 0, 0),
            )(
                action_dim=self.action_dim,
                embed_dim=self.embed_dim,
                n_heads=self.n_heads,
                gnn_layers=self.gnn_layers,
                name="shared_policy",
            )
            return shared(obs.ego_feat, obs.node_feat, obs.edge_feat, obs.attn_gate)

        # Leader 0 policy pi_{theta_L}
        mean_0, std_0 = _SingleRolePolicyHead(
            action_dim=self.action_dim,
            embed_dim=self.embed_dim,
            n_heads=self.n_heads,
            gnn_layers=self.gnn_layers,
            name="leader_policy",
        )(obs.ego_feat[0], obs.node_feat[0], obs.edge_feat[0], obs.attn_gate[0])

        # Followers 1..N-1 shared policy pi_{theta_F}
        follower_vmap = nn.vmap(
            _SingleRolePolicyHead,
            variable_axes={"params": None},
            split_rngs={"params": False},
            in_axes=(0, 0, 0, 0),
        )(
            action_dim=self.action_dim,
            embed_dim=self.embed_dim,
            n_heads=self.n_heads,
            gnn_layers=self.gnn_layers,
            name="follower_policy",
        )
        mean_f, std_f = follower_vmap(
            obs.ego_feat[1:], obs.node_feat[1:], obs.edge_feat[1:], obs.attn_gate[1:]
        )

        mean = jnp.concatenate([mean_0[None, :], mean_f], axis=0)
        std = jnp.concatenate([std_0[None, :], std_f], axis=0)
        return mean, std


class _SingleRoleBarrierHead(nn.Module):
    n_cost: int = 5
    embed_dim: int = 64
    n_heads: int = 4
    gnn_layers: int = 2

    @nn.compact
    def __call__(self, ego_feat: jnp.ndarray, node_feat: jnp.ndarray,
                 edge_feat: jnp.ndarray, attn_gate: jnp.ndarray) -> jnp.ndarray:
        feat = SingleRobotLocalGNN(
            embed_dim=self.embed_dim, n_heads=self.n_heads, n_layers=self.gnn_layers
        )(ego_feat, node_feat, edge_feat, attn_gate)
        return MLP((64, 64, self.n_cost), act_final=False, final_scale=0.1)(feat)


class HetBarrierCriticNet(nn.Module):
    """Heterogeneous decentralized M_c-head neural DGCBF critic V_psi^{h^(1:M_c)}(o_{i,k}).

    Strictly local: never accesses obs.agent_pos, obs.goal_pos, or obs.env_state.
    """
    n_cost: int = 5
    embed_dim: int = 64
    n_heads: int = 4
    gnn_layers: int = 2
    heterogeneous: bool = True

    @nn.compact
    def __call__(self, obs: HetObsGraph) -> jnp.ndarray:
        if not self.heterogeneous:
            feat = RoleGatedLocalGNN(
                embed_dim=self.embed_dim, n_heads=self.n_heads, n_layers=self.gnn_layers
            )(obs.ego_feat, obs.node_feat, obs.edge_feat, obs.attn_gate)
            return MLP((64, 64, self.n_cost), act_final=False, final_scale=0.1)(feat)

        vh_0 = _SingleRoleBarrierHead(
            n_cost=self.n_cost, embed_dim=self.embed_dim,
            n_heads=self.n_heads, gnn_layers=self.gnn_layers,
            name="leader_vh",
        )(obs.ego_feat[0], obs.node_feat[0], obs.edge_feat[0], obs.attn_gate[0])

        vh_f = nn.vmap(
            _SingleRoleBarrierHead,
            variable_axes={"params": None},
            split_rngs={"params": False},
            in_axes=(0, 0, 0, 0),
        )(
            n_cost=self.n_cost, embed_dim=self.embed_dim,
            n_heads=self.n_heads, gnn_layers=self.gnn_layers,
            name="follower_vh",
        )(obs.ego_feat[1:], obs.node_feat[1:], obs.edge_feat[1:], obs.attn_gate[1:])

        return jnp.concatenate([vh_0[None, :], vh_f], axis=0)


class HetCentralizedCostCriticNet(nn.Module):
    """CTDE Centralized Team Cost Critic V_phi^l(x_k).

    Translation-invariant: fuses each robot's local graph representation with
    relative offset to operator's goal (p_goal - p_i) and pairwise team offsets (p_j - p_i).
    Used strictly offline for GAE variance reduction; discarded at online execution.
    """
    embed_dim: int = 64
    n_heads: int = 4
    gnn_layers: int = 2

    @nn.compact
    def __call__(self, obs: HetObsGraph) -> jnp.ndarray:
        per_agent = RoleGatedLocalGNN(
            embed_dim=self.embed_dim, n_heads=self.n_heads, n_layers=self.gnn_layers
        )(obs.ego_feat, obs.node_feat, obs.edge_feat, obs.attn_gate)  # (N, 2*D)

        n = per_agent.shape[0]
        rel_goal = (obs.goal_pos[None, :] - obs.agent_pos) / 4.0  # (N, 2)
        d_goal = jnp.linalg.norm(rel_goal + 1e-6, axis=-1, keepdims=True)
        p_geo = obs.priv_geo[:, None]  # (N, 1) normalized map geodesic distance-to-goal
        is_lead_flag = (jnp.arange(n) == 0).astype(jnp.float32)[:, None]
        priv_in = jnp.concatenate([per_agent, rel_goal, d_goal, p_geo, is_lead_flag], axis=-1)
        h = MLP((self.embed_dim, self.embed_dim), act_final=True)(priv_in)  # (N, D)

        rel = obs.agent_pos[None, :, :] - obs.agent_pos[:, None, :]  # (N, N, 2)
        dist = jnp.linalg.norm(rel + jnp.eye(n)[:, :, None] * 1e-6, axis=-1, keepdims=True)
        pair_emb = MLP((self.embed_dim,), act_final=True)(jnp.concatenate([rel, dist], axis=-1))

        q = nn.Dense(self.embed_dim)(h)
        k = nn.Dense(self.embed_dim)(h)[None, :, :] + pair_emb
        v = nn.Dense(self.embed_dim)(h)[None, :, :] + pair_emb
        logits = jnp.sum(q[:, None, :] * k, axis=-1) / jnp.sqrt(float(self.embed_dim))
        attn = nn.softmax(logits, axis=-1)
        coupled = h + jnp.sum(attn[:, :, None] * v, axis=1)

        team_vec = jnp.concatenate([coupled[0], jnp.mean(coupled, axis=0), jnp.max(coupled, axis=0)], axis=-1)
        val = MLP((64, 64, 1), act_final=False, final_scale=1.0)(team_vec)
        return jnp.squeeze(val, axis=-1)


# =============================================================================
# 2. Trajectory Batch & Constrained Bellman / GAE Targets
# =============================================================================
class HetTrajectoryBatch(NamedTuple):
    obs_seq: Optional[HetObsGraph]   # (B, K+1, ...) stripped of env_state
    actions: Optional[jnp.ndarray]   # (B, K, N, 2)
    log_pis: Optional[jnp.ndarray]   # (B, K, N)
    stage_costs: jnp.ndarray         # (B, K)
    task_costs: jnp.ndarray          # (B, K)
    heads: Optional[jnp.ndarray]     # (B, K, N, M_c)
    heads_kp1: Optional[jnp.ndarray] # (B, K+1, N, M_c)
    any_collision: jnp.ndarray       # (B, K) bool
    los_connected: jnp.ndarray       # (B, K) bool
    cycle_free: jnp.ndarray          # (B, K) bool
    all_at_goal: jnp.ndarray         # (B, K) bool
    all_ever_goal: jnp.ndarray       # (B, K) bool
    lead_goal_dist: jnp.ndarray      # (B, K) float32


class HetAlgoConfig(NamedTuple):
    algo: str = "het_los_dgppo"  # het_los_dgppo | gnn_ppo_penalty | mappo_lagrangian
    seed: int = 0
    heterogeneous: bool = True
    embed_dim: int = 64
    n_heads: int = 4
    actor_gnn_layers: int = 2
    vl_gnn_layers: int = 2
    vh_gnn_layers: int = 2
    lr_actor: float = 3e-4
    lr_vl: float = 1e-3
    lr_vh: float = 1e-3
    lr_schedule: str = "cosine"
    lr_end_factor: float = 0.15
    max_grad_norm: float = 1.0
    gamma_d: float = 0.99
    gae_lambda: float = 0.95
    gamma_cbf: float = 0.30
    beta_cbf: float = 0.95
    vh_gae_lambda: float = 0.90
    vh_q_lambda: float = 0.75
    vh_floor: float = -0.22
    cbf_eps: float = 0.005
    nu_0: float = 6.0
    nu_schedule: bool = True
    clip_eps: float = 0.20
    coef_ent: float = 0.008
    ppo_epochs: int = 2
    minibatches: int = 16
    total_updates: int = 800
    penalty_weight: float = 2.0
    lagr_init: float = 0.5
    lr_lagr: float = 5e-3


def compute_cost_gae(stage_costs: jnp.ndarray, values_kp1: jnp.ndarray,
                     gamma_d: float, gae_lambda: float) -> tuple[jnp.ndarray, jnp.ndarray]:
    v_k = values_kp1[:-1]
    v_next = values_kp1[1:]
    deltas = stage_costs + gamma_d * v_next - v_k

    def scan_fn(gae_next, delta):
        gae = delta + gamma_d * gae_lambda * gae_next
        return gae, gae

    _, adv = jax.lax.scan(scan_fn, jnp.asarray(0.0, dtype=stage_costs.dtype), deltas, reverse=True)
    return adv, adv + v_k


def compute_per_head_max_bellman(heads: jnp.ndarray, vh_kp1: jnp.ndarray,
                                 beta_cbf: float, lam: float) -> jnp.ndarray:
    vh_next_all = vh_kp1[1:]

    def scan_fn(g_next, inp):
        h_k, v_next = inp
        boot = (1.0 - lam) * v_next + lam * g_next
        y_k = (1.0 - beta_cbf) * h_k + beta_cbf * jnp.maximum(h_k, boot)
        return y_k, y_k

    _, targets = jax.lax.scan(scan_fn, vh_kp1[-1], (heads, vh_next_all), reverse=True)
    return targets


def dominate_vh(raw_vh: jnp.ndarray, heads: jnp.ndarray, sharpness: float = 20.0) -> jnp.ndarray:
    return heads + jax.nn.softplus(sharpness * (raw_vh - heads)) / sharpness


def clamp_barrier_floor(vh: jnp.ndarray, floor: float = -0.22, sharpness: float = 20.0) -> jnp.ndarray:
    return floor + jax.nn.softplus(sharpness * (vh - floor)) / sharpness


# =============================================================================
# 3. Het-LoS-DGPPO Trainer & Decentralized Executor
# =============================================================================
class HetLosDgppoAlgo:
    def __init__(self, env: HetLosEnv, cfg: HetAlgoConfig):
        self.env = env
        self.cfg = cfg
        self.key = jr.PRNGKey(cfg.seed)

        self.actor_net = HetActorNet(
            action_dim=env.action_dim,
            embed_dim=cfg.embed_dim,
            n_heads=cfg.n_heads,
            gnn_layers=cfg.actor_gnn_layers,
            heterogeneous=cfg.heterogeneous,
        )
        self.vl_net = HetCentralizedCostCriticNet(
            embed_dim=cfg.embed_dim,
            n_heads=cfg.n_heads,
            gnn_layers=cfg.vl_gnn_layers,
        )
        self.use_barrier_critic = cfg.algo == "het_los_dgppo"
        self.vh_net = HetBarrierCriticNet(
            n_cost=env.n_cost,
            embed_dim=cfg.embed_dim,
            n_heads=cfg.n_heads,
            gnn_layers=cfg.vh_gnn_layers,
            heterogeneous=cfg.heterogeneous,
        )

        init_key, k_a, k_vl, k_vh, self.key = jr.split(self.key, 5)
        dummy_obs = env.reset(init_key).strip_env_state()

        total_opt_steps = max(1, int(cfg.total_updates * cfg.ppo_epochs * cfg.minibatches))

        def make_lr(base_lr: float):
            if cfg.lr_schedule == "cosine":
                return optax.cosine_decay_schedule(
                    init_value=base_lr,
                    decay_steps=total_opt_steps,
                    alpha=cfg.lr_end_factor,
                )
            return base_lr

        actor_tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(make_lr(cfg.lr_actor)))
        vl_tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(make_lr(cfg.lr_vl)))
        vh_tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(make_lr(cfg.lr_vh)))

        self.actor_state = TrainState.create(
            apply_fn=self.actor_net.apply,
            params=self.actor_net.init(k_a, dummy_obs),
            tx=actor_tx,
        )
        self.vl_state = TrainState.create(
            apply_fn=self.vl_net.apply,
            params=self.vl_net.init(k_vl, dummy_obs),
            tx=vl_tx,
        )
        self.vh_state = TrainState.create(
            apply_fn=self.vh_net.apply,
            params=self.vh_net.init(k_vh, dummy_obs),
            tx=vh_tx,
        )
        self.lagr_multipliers = jnp.full((env.n_cost,), cfg.lagr_init, dtype=jnp.float32)

        self.collect_stochastic = self.build_rollout_collector(env, deterministic=False)
        self.collect_deterministic = self.build_rollout_collector(env, deterministic=True)

    def act_deterministic(self, actor_params, obs: HetObsGraph) -> jnp.ndarray:
        mean, _ = self.actor_net.apply(actor_params, obs.strip_env_state())
        return jnp.tanh(mean)

    def build_rollout_collector(self, env: HetLosEnv, deterministic: bool = False,
                                record_obs: bool = True):
        def single_episode(actor_params, ep_key):
            k_reset, k_loop = jr.split(ep_key)
            init_graph = env.reset(k_reset)
            init_stripped = init_graph.strip_env_state() if record_obs else None
            step_keys = jr.split(k_loop, env.max_episode_steps)

            def body(graph, sk):
                k_act, k_env = jr.split(sk)
                if deterministic:
                    mean, _ = self.actor_net.apply(actor_params, graph.strip_env_state())
                    action = jnp.tanh(mean)
                    log_pi = jnp.zeros((env.num_agents,), dtype=jnp.float32)
                else:
                    mean, std = self.actor_net.apply(actor_params, graph.strip_env_state())
                    action, log_pi = sample_tanh_gaussian(mean, std, k_act)
                next_graph, _, active_heads, _, info = env.step(graph, action, k_env)
                if record_obs:
                    step_out = (
                        next_graph.strip_env_state(),
                        action,
                        log_pi,
                        info["stage_cost"],
                        info["task_cost"],
                        active_heads,
                        info["next_active_heads"],
                        info["any_collision"],
                        info["los_connected"],
                        info["cycle_free"],
                        info["all_at_goal"],
                        info["all_ever_reached"],
                        info["lead_goal_dist"],
                    )
                else:
                    step_out = (
                        info["stage_cost"],
                        info["task_cost"],
                        info["any_collision"],
                        info["los_connected"],
                        info["cycle_free"],
                        info["all_at_goal"],
                        info["all_ever_reached"],
                        info["lead_goal_dist"],
                    )
                return next_graph, step_out

            _, outs = jax.lax.scan(body, init_graph, step_keys)
            if record_obs:
                (next_stripped_seq, actions, log_pis, stage_costs, task_costs,
                 heads, next_heads, any_col, los_conn, cyc_free, all_goal, all_ever, lead_gd) = outs
                obs_seq = jtu.tree_map(
                    lambda x0, xs: jnp.concatenate([x0[None], xs], axis=0),
                    init_stripped,
                    next_stripped_seq,
                )
                heads_kp1 = jnp.concatenate([heads, next_heads[-1:]], axis=0)
            else:
                (stage_costs, task_costs, any_col, los_conn,
                 cyc_free, all_goal, all_ever, lead_gd) = outs
                obs_seq, actions, log_pis, heads, heads_kp1 = None, None, None, None, None

            return HetTrajectoryBatch(
                obs_seq=obs_seq,
                actions=actions,
                log_pis=log_pis,
                stage_costs=stage_costs,
                task_costs=task_costs,
                heads=heads,
                heads_kp1=heads_kp1,
                any_collision=any_col,
                los_connected=los_conn,
                cycle_free=cyc_free,
                all_at_goal=all_goal,
                all_ever_goal=all_ever,
                lead_goal_dist=lead_gd,
            )

        return jax.jit(jax.vmap(single_episode, in_axes=(None, 0)))

    def barrier_weight(self, update_idx: int) -> float:
        nu = self.cfg.nu_0
        if self.cfg.nu_schedule:
            if update_idx >= int(0.5 * self.cfg.total_updates):
                nu *= 2.0
            if update_idx >= int(0.75 * self.cfg.total_updates):
                nu *= 2.0
        return float(nu)

    def penalty_schedule(self, update_idx: int) -> float:
        w = self.cfg.penalty_weight
        if self.cfg.nu_schedule:
            if update_idx >= int(0.5 * self.cfg.total_updates):
                w *= 2.0
            if update_idx >= int(0.75 * self.cfg.total_updates):
                w *= 2.0
        return float(w)

    @staticmethod
    def _eval_over_bk(fn, obs_seq: HetObsGraph, env_chunk: int = 16):
        b = obs_seq.ego_feat.shape[0]
        if b % env_chunk == 0 and b > env_chunk:
            n_chunks = b // env_chunk
            reshaped = jtu.tree_map(
                lambda x: x.reshape((n_chunks, env_chunk) + x.shape[1:]), obs_seq
            )
            out = jax.lax.map(lambda ch: jax.vmap(jax.vmap(fn))(ch), reshaped)
            return out.reshape((b,) + out.shape[2:])
        return jax.vmap(jax.vmap(fn))(obs_seq)

    @ft.partial(jax.jit, static_argnums=(0,))
    def _update_jit(
        self,
        actor_state: TrainState,
        vl_state: TrainState,
        vh_state: TrainState,
        stoch_batch: HetTrajectoryBatch,
        det_batch: HetTrajectoryBatch,
        mb_indices: jnp.ndarray,
        nu_t: jnp.ndarray,
        pen_w: jnp.ndarray,
        lagr_mult: jnp.ndarray,
        rng_key: jnp.ndarray,
    ):
        cfg = self.cfg

        vl_kp1 = self._eval_over_bk(lambda g: vl_state.apply_fn(vl_state.params, g), stoch_batch.obs_seq)

        pos_viol = jnp.maximum(0.0, stoch_batch.heads)
        if cfg.algo == "gnn_ppo_penalty":
            eff_costs = stoch_batch.stage_costs + pen_w * jnp.mean(jnp.sum(pos_viol, axis=-1), axis=-1)
        elif cfg.algo == "mappo_lagrangian":
            eff_costs = stoch_batch.stage_costs + jnp.mean(jnp.sum(pos_viol * lagr_mult, axis=-1), axis=-1)
        else:
            eff_costs = stoch_batch.stage_costs

        adv_l, target_vl = jax.vmap(
            ft.partial(compute_cost_gae, gamma_d=cfg.gamma_d, gae_lambda=cfg.gae_lambda)
        )(eff_costs, vl_kp1)
        adv_l_bar = (adv_l - jnp.mean(adv_l)) / (jnp.std(adv_l) + 1e-8)

        if self.use_barrier_critic:
            raw_vh_stoch_kp1 = self._eval_over_bk(
                lambda g: vh_state.apply_fn(vh_state.params, g), stoch_batch.obs_seq
            )
            vh_stoch_kp1 = dominate_vh(raw_vh_stoch_kp1, stoch_batch.heads_kp1)

            qh_stoch = jax.vmap(
                ft.partial(compute_per_head_max_bellman, beta_cbf=cfg.beta_cbf, lam=cfg.vh_q_lambda)
            )(stoch_batch.heads, vh_stoch_kp1)

            v_b = clamp_barrier_floor(vh_stoch_kp1[:, :-1], floor=cfg.vh_floor)
            q_b = clamp_barrier_floor(qh_stoch, floor=cfg.vh_floor)

            c_res = q_b - (1.0 - cfg.gamma_cbf) * v_b
            a_safe_m = jnp.where(q_b > -0.10, jnp.maximum(0.0, c_res + cfg.cbf_eps), 0.0)
            a_rescue_m = q_b - v_b
            alpha_rescue = jax.nn.sigmoid(35.0 * (v_b + 0.03))
            a_cbf = jnp.sum((1.0 - alpha_rescue) * a_safe_m + alpha_rescue * a_rescue_m, axis=-1)

            is_boundary_unsafe = jnp.any((q_b > -0.06) & (c_res > 0.0), axis=-1)
            is_safe = ~is_boundary_unsafe
            safe_frac = jnp.mean(is_safe.astype(jnp.float32))
            a_tilde = jnp.where(is_safe, adv_l_bar[:, :, None], 0.0) + nu_t * a_cbf

            raw_vh_det_kp1 = self._eval_over_bk(
                lambda g: vh_state.apply_fn(vh_state.params, g), det_batch.obs_seq
            )
            vh_det_kp1 = dominate_vh(raw_vh_det_kp1, det_batch.heads_kp1)
            target_vh = jax.vmap(
                ft.partial(compute_per_head_max_bellman, beta_cbf=cfg.beta_cbf, lam=cfg.vh_gae_lambda)
            )(det_batch.heads, vh_det_kp1)
            target_vh_stoch = qh_stoch
        else:
            a_tilde = jnp.broadcast_to(adv_l_bar[:, :, None], stoch_batch.log_pis.shape)
            safe_frac = jnp.mean(jnp.all(stoch_batch.heads <= 0.0, axis=-1).astype(jnp.float32))
            target_vh = jnp.zeros_like(stoch_batch.heads)
            target_vh_stoch = jnp.zeros_like(stoch_batch.heads)

        obs_k = jtu.tree_map(lambda x: x[:, :-1], stoch_batch.obs_seq)
        det_obs_k = jtu.tree_map(lambda x: x[:, :-1], det_batch.obs_seq)

        flat_indices = mb_indices.reshape(-1, mb_indices.shape[-1])
        ent_keys = jr.split(rng_key, flat_indices.shape[0])

        def minibatch_step(carry, inp):
            a_st, vl_st, vh_st = carry
            idx, e_key = inp

            mb_obs = jtu.tree_map(lambda x: x[idx], obs_k)
            mb_act = stoch_batch.actions[idx]
            mb_old_logp = stoch_batch.log_pis[idx]
            mb_atilde = a_tilde[idx]
            mb_tvl = target_vl[idx]

            def policy_loss_fn(p):
                means, stds = jax.vmap(jax.vmap(lambda g: a_st.apply_fn(p, g)))(mb_obs)
                sub_keys = jr.split(e_key, means.shape[0] * means.shape[1]).reshape(means.shape[:2] + (2,))
                log_pi, ent = jax.vmap(jax.vmap(tanh_gaussian_log_prob_and_entropy))(
                    means, stds, mb_act, sub_keys
                )
                ratio = jnp.exp(jnp.clip(log_pi - mb_old_logp, -10.0, 10.0))
                surr1 = ratio * mb_atilde
                surr2 = jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_atilde
                ppo_obj = jnp.mean(jnp.maximum(surr1, surr2))
                mean_ent = jnp.mean(ent)
                loss = ppo_obj - cfg.coef_ent * mean_ent
                clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > cfg.clip_eps).astype(jnp.float32))
                return loss, (ppo_obj, mean_ent, clip_frac, jnp.mean(stds))

            (_, (ppo_obj, mean_ent, clip_frac, mean_std)), g_a = jax.value_and_grad(
                policy_loss_fn, has_aux=True
            )(a_st.params)
            a_st = a_st.apply_gradients(grads=g_a)

            def vl_loss_fn(p):
                pred = jax.vmap(jax.vmap(lambda g: vl_st.apply_fn(p, g)))(mb_obs)
                return jnp.mean(jnp.square(pred - mb_tvl))

            loss_vl, g_vl = jax.value_and_grad(vl_loss_fn)(vl_st.params)
            vl_st = vl_st.apply_gradients(grads=g_vl)

            if self.use_barrier_critic:
                mb_det_obs = jtu.tree_map(lambda x: x[idx], det_obs_k)
                mb_det_heads = det_batch.heads[idx]
                mb_tvh = target_vh[idx]
                mb_st_heads = stoch_batch.heads[idx]
                mb_tvh_st = target_vh_stoch[idx]

                def _vh_grad(p, obs_mb, heads_mb, tvh_mb):
                    def sub_loss(p_inner):
                        raw = jax.vmap(jax.vmap(lambda g: vh_st.apply_fn(p_inner, g)))(obs_mb)
                        pred = dominate_vh(raw, heads_mb)
                        return (
                            0.95 * jnp.mean(jnp.square(pred - tvh_mb))
                            + 0.05 * jnp.mean(jnp.square(raw - tvh_mb))
                        )
                    return jax.value_and_grad(sub_loss)(p)

                l_det, g_det = _vh_grad(vh_st.params, mb_det_obs, mb_det_heads, mb_tvh)
                l_st, g_st = _vh_grad(vh_st.params, mb_obs, mb_st_heads, mb_tvh_st)
                loss_vh = 0.75 * l_det + 0.25 * l_st
                g_vh = jtu.tree_map(lambda gd, gs: 0.75 * gd + 0.25 * gs, g_det, g_st)
                vh_st = vh_st.apply_gradients(grads=g_vh)
            else:
                loss_vh = jnp.asarray(0.0, dtype=jnp.float32)

            metrics = dict(
                policy_loss=ppo_obj,
                entropy=mean_ent,
                clip_frac=clip_frac,
                policy_std=mean_std,
                vl_loss=loss_vl,
                vh_loss=loss_vh,
            )
            return (a_st, vl_st, vh_st), metrics

        (actor_state, vl_state, vh_state), mb_metrics = jax.lax.scan(
            minibatch_step, (actor_state, vl_state, vh_state), (flat_indices, ent_keys)
        )

        if cfg.algo == "mappo_lagrangian":
            mean_viol = jnp.mean(pos_viol, axis=(0, 1, 2))
            new_lagr = jnp.clip(lagr_mult + cfg.lr_lagr * mean_viol, 0.0, 20.0)
        else:
            new_lagr = lagr_mult

        out_metrics = jtu.tree_map(lambda x: jnp.mean(x), mb_metrics)
        out_metrics["safe_data"] = safe_frac
        out_metrics["nu_t"] = nu_t
        return actor_state, vl_state, vh_state, new_lagr, out_metrics

    def step_train(self, update_idx: int, n_env: int) -> tuple[dict, HetTrajectoryBatch]:
        cfg = self.cfg
        assert n_env % cfg.minibatches == 0

        k_s, k_d, k_u, k_perm, self.key = jr.split(self.key, 5)
        stoch_batch = self.collect_stochastic(self.actor_state.params, jr.split(k_s, n_env))
        if self.use_barrier_critic:
            det_batch = self.collect_deterministic(self.actor_state.params, jr.split(k_d, n_env))
        else:
            det_batch = stoch_batch

        perm_keys = jr.split(k_perm, cfg.ppo_epochs)
        perms = jax.vmap(lambda pk: jr.permutation(pk, n_env).reshape(cfg.minibatches, -1))(perm_keys)

        nu_t = jnp.asarray(self.barrier_weight(update_idx), dtype=jnp.float32)
        pen_w = jnp.asarray(self.penalty_schedule(update_idx), dtype=jnp.float32)

        self.actor_state, self.vl_state, self.vh_state, self.lagr_multipliers, metrics = self._update_jit(
            self.actor_state,
            self.vl_state,
            self.vh_state,
            stoch_batch,
            det_batch,
            perms,
            nu_t,
            pen_w,
            self.lagr_multipliers,
            k_u,
        )
        batch_for_eval = det_batch if self.use_barrier_critic else stoch_batch
        return {k: float(v) for k, v in metrics.items()}, batch_for_eval

    def save(self, checkpoint_dir: Path, step: str | int):
        d = Path(checkpoint_dir) / str(step)
        d.mkdir(parents=True, exist_ok=True)
        payload = dict(
            actor=jax.device_get(self.actor_state.params),
            vl=jax.device_get(self.vl_state.params),
            vh=jax.device_get(self.vh_state.params),
            lagr=np.asarray(self.lagr_multipliers),
            step=step,
            env_cfg=self.env.cfg._asdict(),
            algo_cfg=self.cfg._asdict(),
        )
        with (d / "checkpoint.pkl").open("wb") as f:
            pickle.dump(payload, f)

    def load(self, checkpoint_path: Path):
        p = Path(checkpoint_path)
        if p.is_dir():
            p = p / "checkpoint.pkl"
        with p.open("rb") as f:
            payload = pickle.load(f)
        self.actor_state = self.actor_state.replace(params=payload["actor"])
        if "vl" in payload:
            try:
                self.vl_state = self.vl_state.replace(params=payload["vl"])
            except Exception:
                pass
        if "vh" in payload:
            try:
                self.vh_state = self.vh_state.replace(params=payload["vh"])
            except Exception:
                pass
        if "lagr" in payload:
            self.lagr_multipliers = jnp.asarray(payload["lagr"], dtype=jnp.float32)
