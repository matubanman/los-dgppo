"""Dual-Rollout Constrained Policy Optimization for LOS-DGPPO (Paper Sec. IV-C & Algorithm 1).

Implements Equations (37)-(42) verbatim:
  - Eq. (37): C_{psi,i}^{(m)} = V_psi^{h^(m)}(o_{i,k+1}) - (1 - gamma_cbf) V_psi^{h^(m)}(o_{i,k})
              (dimensionless O(1) residual, without destructive 1/dt amplification!)
  - Eq. (39): Centralized cost critic GAE & L2 loss on l_k = l_task + l_LoS
  - Eq. (40): Per-head independent discounted max-Bellman target on deterministic rollout
  - Eq. (41): Per-agent-step decoupled pseudo-advantage switching with 50%/75% nu_t schedule
  - Eq. (42): Clipped PPO minimization with Tanh-Gaussian entropy regularization
"""

from typing import NamedTuple
import functools as ft
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
import optax
from flax.training.train_state import TrainState

from ..env.los_lidar_env import LosLidarEnv
from ..graph import LocalObsGraph
from ..nn import (
    ActorNet,
    BarrierCriticNet,
    CentralizedCostCriticNet,
    sample_tanh_gaussian,
    tanh_gaussian_log_prob_and_entropy,
)


class TrajectoryBatch(NamedTuple):
    obs_seq: LocalObsGraph     # (B, K+1, ...) stripped of env_state! obs_seq[:, :-1] is o_k, obs_seq[:, 1:] is o_{k+1}
    actions: jnp.ndarray       # (B, K, N, 2)
    log_pis: jnp.ndarray       # (B, K, N)
    stage_costs: jnp.ndarray   # (B, K)         l_k = l_task + l_LoS
    task_costs: jnp.ndarray    # (B, K)         l_task (Eq. 25)
    heads: jnp.ndarray         # (B, K, N, M_c) active constraint heads h_i^{(m)}(o_{i,k})
    any_collision: jnp.ndarray # (B, K) bool
    los_connected: jnp.ndarray # (B, K) bool
    all_at_goal: jnp.ndarray   # (B, K) bool
    all_ever_goal: jnp.ndarray # (B, K) bool
    agent_collision: jnp.ndarray = None  # (B, K, N) bool optional per-robot collision
    agent_at_goal: jnp.ndarray = None    # (B, K, N) bool optional per-robot goal reach


class AlgoConfig(NamedTuple):
    algo: str = "los_dgppo"    # los_dgppo | vanilla_dgppo | gnn_ppo_penalty | mappo_lagrangian
    seed: int = 0
    embed_dim: int = 64
    n_heads: int = 4
    actor_gnn_layers: int = 2
    vl_gnn_layers: int = 2
    vh_gnn_layers: int = 2
    lr_actor: float = 3e-4
    lr_vl: float = 1e-3
    lr_vh: float = 1e-3
    lr_schedule: str = "cosine"   # cosine | constant (smoothly stabilizes late updates when nu_t doubles)
    lr_end_factor: float = 0.15   # final LR multiplier at T_upd under cosine schedule
    max_grad_norm: float = 1.0
    gamma_d: float = 0.99      # task discount gamma_d (Eq. 28, 39)
    gae_lambda: float = 0.95   # task GAE lambda
    gamma_cbf: float = 0.30    # DGCBF decay rate gamma in (0, 1) (Eq. 15, 37; Sec. V-A: 0.3)
    beta_cbf: float = 0.95     # max-Bellman discount beta_cbf (Eq. 40; Sec. V-A: 0.95)
    vh_gae_lambda: float = 0.90  # O(K) lambda-trace of Eq. (40) (0.0 = 1-step Eq. 40; same fixed point)
    cbf_eps: float = 0.005     # small invariance margin on C_{psi,i}^{(m)}
    nu_0: float = 1.5          # initial barrier weight nu_0 (Algorithm 1)
    nu_schedule: bool = True   # double nu_t at 50% and 75% of updates (Algorithm 1 lines 11-13)
    clip_eps: float = 0.20     # PPO clip epsilon (Eq. 42)
    coef_ent: float = 0.008    # entropy coefficient c_ent (Eq. 42)
    ppo_epochs: int = 2
    minibatches: int = 8       # minibatches over the B parallel environments (128 / 8 = 16 envs x 200 steps = 3200 transitions)
    total_updates: int = 5000
    # Soft-penalty / Lagrangian baseline parameters (Table I)
    penalty_weight: float = 2.0
    lagr_init: float = 0.5
    lr_lagr: float = 5e-3


def compute_cost_gae(stage_costs: jnp.ndarray, values_kp1: jnp.ndarray,
                     gamma_d: float, gae_lambda: float) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Paper Eq. (39): GAE on stage costs l_k.

    stage_costs: (K,), values_kp1: (K+1,)
    Returns (advantages (K,), targets (K,)).
    """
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
    """Paper Eq. (40): per-head independent discounted max-Bellman targets y_{i,k}^{(m)}.

    heads:  (K, N, M_c)
    vh_kp1: (K+1, N, M_c)
    Each head m in {1..M_c} is backed up strictly independently (no cross-head max bleed).
    When lam == 0.0 this is identically 1-step Eq. (40); for lam in (0, 1) it is its O(K)
    multi-step trace sharing the exact same fixed point.
    """
    vh_next_all = vh_kp1[1:]

    def scan_fn(g_next, inp):
        h_k, v_next = inp
        boot = (1.0 - lam) * v_next + lam * g_next
        y_k = (1.0 - beta_cbf) * h_k + beta_cbf * jnp.maximum(h_k, boot)
        return y_k, y_k

    _, targets = jax.lax.scan(scan_fn, vh_kp1[-1], (heads, vh_next_all), reverse=True)
    return targets


class LosDgppoAlgo:
    """Algorithm 1 implementation supporting LOS-DGPPO + Table I/II RL variants."""

    def __init__(self, env: LosLidarEnv, cfg: AlgoConfig):
        self.env = env
        self.cfg = cfg
        self.key = jr.PRNGKey(cfg.seed)

        self.actor_net = ActorNet(
            action_dim=env.action_dim,
            embed_dim=cfg.embed_dim,
            n_heads=cfg.n_heads,
            gnn_layers=cfg.actor_gnn_layers,
        )
        self.vl_net = CentralizedCostCriticNet(
            embed_dim=cfg.embed_dim,
            n_heads=cfg.n_heads,
            gnn_layers=cfg.vl_gnn_layers,
        )
        self.use_barrier_critic = cfg.algo in ("los_dgppo", "vanilla_dgppo")
        self.vh_net = BarrierCriticNet(
            n_cost=env.n_cost,
            embed_dim=cfg.embed_dim,
            n_heads=cfg.n_heads,
            gnn_layers=cfg.vh_gnn_layers,
        )

        # Initialize parameters on a dummy reset graph (stripped of env_state)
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
        # Dual Lagrange multipliers for MAPPO-Lagrangian baseline (Table I)
        self.lagr_multipliers = jnp.full((env.n_cost,), cfg.lagr_init, dtype=jnp.float32)

        # Compile vectorized rollout collectors for training env
        self.collect_stochastic = self.build_rollout_collector(env, deterministic=False)
        self.collect_deterministic = self.build_rollout_collector(env, deterministic=True)

    # ------------------------------------------------------------------
    # Online decentralized execution (Algorithm 1 line 15)
    # ------------------------------------------------------------------
    def act_deterministic(self, actor_params, obs: LocalObsGraph) -> jnp.ndarray:
        mean, _ = self.actor_net.apply(actor_params, obs.strip_env_state())
        return jnp.tanh(mean)

    def act_stochastic(self, actor_params, obs: LocalObsGraph,
                       key: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        mean, std = self.actor_net.apply(actor_params, obs.strip_env_state())
        return sample_tanh_gaussian(mean, std, key)

    def build_rollout_collector(self, env: LosLidarEnv, deterministic: bool = False,
                                record_obs: bool = True):
        """JIT-compiled vectorized rollout across B parallel environments.

        Set record_obs=False during pure metric evaluation (evaluate.py / ScaleUp N=128)
        so jax.lax.scan only accumulates the 6 scalar per-step metrics (< 50 MB VRAM).
        """

        def single_episode(actor_params, ep_key):
            k_reset, k_loop = jr.split(ep_key)
            init_graph = env.reset(k_reset)
            init_stripped = init_graph.strip_env_state() if record_obs else None
            step_keys = jr.split(k_loop, env.max_episode_steps)

            def body(graph, sk):
                if deterministic:
                    mean, _ = self.actor_net.apply(actor_params, graph.strip_env_state())
                    action = jnp.tanh(mean)
                    log_pi = jnp.zeros((env.num_agents,), dtype=jnp.float32)
                else:
                    mean, std = self.actor_net.apply(actor_params, graph.strip_env_state())
                    action, log_pi = sample_tanh_gaussian(mean, std, sk)
                next_graph, _, active_heads, _, info = env.step(graph, action)
                if record_obs:
                    step_out = (
                        next_graph.strip_env_state(),
                        action,
                        log_pi,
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
                return next_graph, step_out

            _, outs = jax.lax.scan(body, init_graph, step_keys)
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
            )

        return jax.jit(jax.vmap(single_episode, in_axes=(None, 0)))

    # ------------------------------------------------------------------
    # Scheduled barrier weight nu_t (Algorithm 1 lines 11-13)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Chunked forward evaluation (keeps peak VRAM < 1.5 GB for B=128, K=200)
    # ------------------------------------------------------------------
    @staticmethod
    def _eval_over_bk(fn, obs_seq: LocalObsGraph, env_chunk: int = 16):
        b = obs_seq.ego_feat.shape[0]
        if b % env_chunk == 0 and b > env_chunk:
            n_chunks = b // env_chunk
            reshaped = jtu.tree_map(
                lambda x: x.reshape((n_chunks, env_chunk) + x.shape[1:]), obs_seq
            )
            out = jax.lax.map(lambda ch: jax.vmap(jax.vmap(fn))(ch), reshaped)
            return out.reshape((b,) + out.shape[2:])
        return jax.vmap(jax.vmap(fn))(obs_seq)

    # ------------------------------------------------------------------
    # JIT-compiled inner update step (Algorithm 1 lines 4-10)
    # ------------------------------------------------------------------
    @ft.partial(jax.jit, static_argnums=(0,))
    def _update_jit(
        self,
        actor_state: TrainState,
        vl_state: TrainState,
        vh_state: TrainState,
        stoch_batch: TrajectoryBatch,
        det_batch: TrajectoryBatch,
        mb_indices: jnp.ndarray,   # (ppo_epochs, minibatches, B_mb)
        nu_t: jnp.ndarray,
        pen_w: jnp.ndarray,
        lagr_mult: jnp.ndarray,
        rng_key: jnp.ndarray,
    ):
        cfg = self.cfg

        # 1. Evaluate centralized cost critic V_phi^l on stochastic rollouts (B, K+1)
        vl_kp1 = self._eval_over_bk(lambda g: vl_state.apply_fn(vl_state.params, g), stoch_batch.obs_seq)

        # Augment stage cost only for soft-penalty / Lagrangian baselines (NOT for LOS-DGPPO!)
        pos_viol = jnp.maximum(0.0, stoch_batch.heads)  # (B, K, N, M_c)
        if cfg.algo == "gnn_ppo_penalty":
            eff_costs = stoch_batch.stage_costs + pen_w * jnp.mean(jnp.sum(pos_viol, axis=-1), axis=-1)
        elif cfg.algo == "mappo_lagrangian":
            eff_costs = stoch_batch.stage_costs + jnp.mean(jnp.sum(pos_viol * lagr_mult, axis=-1), axis=-1)
        else:
            eff_costs = stoch_batch.stage_costs

        adv_l, target_vl = jax.vmap(
            ft.partial(compute_cost_gae, gamma_d=cfg.gamma_d, gae_lambda=cfg.gae_lambda)
        )(eff_costs, vl_kp1)  # (B, K), (B, K)

        # Batch-standardize cost GAE (Paper Eq. 41: \bar{A}_k^{l,GAE})
        adv_l_bar = (adv_l - jnp.mean(adv_l)) / (jnp.std(adv_l) + 1e-8)  # (B, K)

        # 2. Composite pseudo-advantage \tilde{A}_{i,k} (Paper Eq. 37 & 41)
        if self.use_barrier_critic:
            vh_stoch_kp1 = self._eval_over_bk(
                lambda g: vh_state.apply_fn(vh_state.params, g), stoch_batch.obs_seq
            )  # (B, K+1, N, M_c)
            # Eq. (37): C_{psi,i}^{(m)} = V^h(o_{i,k+1}) - (1 - gamma_cbf) V^h(o_{i,k})
            c_res = vh_stoch_kp1[:, 1:] - (1.0 - cfg.gamma_cbf) * vh_stoch_kp1[:, :-1]
            c_hat = jnp.max(jnp.maximum(0.0, c_res + cfg.cbf_eps), axis=-1)  # (B, K, N)
            is_safe = jnp.all(c_res <= 0.0, axis=-1)                          # (B, K, N)
            safe_frac = jnp.mean(is_safe.astype(jnp.float32))
            # Eq. (41): decoupled projection switching per agent-step
            a_tilde = jnp.where(is_safe, adv_l_bar[:, :, None], 0.0) + nu_t * c_hat

            # Deterministic rollout max-Bellman targets (Eq. 40)
            vh_det_kp1 = self._eval_over_bk(
                lambda g: vh_state.apply_fn(vh_state.params, g), det_batch.obs_seq
            )
            target_vh = jax.vmap(
                ft.partial(compute_per_head_max_bellman, beta_cbf=cfg.beta_cbf, lam=cfg.vh_gae_lambda)
            )(det_batch.heads, vh_det_kp1)  # (B, K, N, M_c)
        else:
            a_tilde = jnp.broadcast_to(adv_l_bar[:, :, None], stoch_batch.log_pis.shape)
            safe_frac = jnp.mean(jnp.all(stoch_batch.heads <= 0.0, axis=-1).astype(jnp.float32))
            target_vh = jnp.zeros_like(stoch_batch.heads)

        obs_k = jtu.tree_map(lambda x: x[:, :-1], stoch_batch.obs_seq)
        det_obs_k = jtu.tree_map(lambda x: x[:, :-1], det_batch.obs_seq)

        # 3. Minibatch PPO + Critic updates (Algorithm 1 lines 8-10)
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

            # Policy loss Eq. (42)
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

            # Cost critic loss Eq. (39)
            def vl_loss_fn(p):
                pred = jax.vmap(jax.vmap(lambda g: vl_st.apply_fn(p, g)))(mb_obs)
                return jnp.mean(jnp.square(pred - mb_tvl))

            loss_vl, g_vl = jax.value_and_grad(vl_loss_fn)(vl_st.params)
            vl_st = vl_st.apply_gradients(grads=g_vl)

            # Barrier critic loss Eq. (40)
            if self.use_barrier_critic:
                mb_det_obs = jtu.tree_map(lambda x: x[idx], det_obs_k)
                mb_tvh = target_vh[idx]

                def vh_loss_fn(p):
                    pred_vh = jax.vmap(jax.vmap(lambda g: vh_st.apply_fn(p, g)))(mb_det_obs)
                    return jnp.mean(jnp.square(pred_vh - mb_tvh))

                loss_vh, g_vh = jax.value_and_grad(vh_loss_fn)(vh_st.params)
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

        # Dual ascent for MAPPO-Lagrangian baseline
        if cfg.algo == "mappo_lagrangian":
            mean_viol = jnp.mean(pos_viol, axis=(0, 1, 2))
            new_lagr = jnp.clip(lagr_mult + cfg.lr_lagr * mean_viol, 0.0, 20.0)
        else:
            new_lagr = lagr_mult

        out_metrics = jtu.tree_map(lambda x: jnp.mean(x), mb_metrics)
        out_metrics["safe_data"] = safe_frac
        out_metrics["nu_t"] = nu_t
        return actor_state, vl_state, vh_state, new_lagr, out_metrics

    # ------------------------------------------------------------------
    # One full dual-rollout Algorithm 1 iteration
    # ------------------------------------------------------------------
    def step_train(self, update_idx: int, n_env: int) -> tuple[dict, TrajectoryBatch]:
        cfg = self.cfg
        assert n_env % cfg.minibatches == 0, f"n_env={n_env} must be divisible by minibatches={cfg.minibatches}"

        k_s, k_d, k_u, k_perm, self.key = jr.split(self.key, 5)
        stoch_batch = self.collect_stochastic(self.actor_state.params, jr.split(k_s, n_env))
        if self.use_barrier_critic:
            det_batch = self.collect_deterministic(self.actor_state.params, jr.split(k_d, n_env))
        else:
            det_batch = stoch_batch

        # Build shuffled minibatch indices (ppo_epochs, minibatches, B_mb)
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

    # ------------------------------------------------------------------
    # Save / Load checkpoints
    # ------------------------------------------------------------------
    def save(self, checkpoint_dir: Path, step: int):
        d = Path(checkpoint_dir) / str(step)
        d.mkdir(parents=True, exist_ok=True)
        payload = dict(
            actor=jax.device_get(self.actor_state.params),
            vl=jax.device_get(self.vl_state.params),
            vh=jax.device_get(self.vh_state.params),
            lagr=np.asarray(self.lagr_multipliers),
            step=step,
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
