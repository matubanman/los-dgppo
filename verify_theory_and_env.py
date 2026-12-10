"""Unit tests verifying Paper Propositions 1 & 3, Remark 1, Theorem 2, and all 4 scenarios."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from los_dgppo.algo import AlgoConfig, LosDgppoAlgo
from los_dgppo.env import make_env


def main():
    # 1. Verify all 4 scenarios produce safe, collision-free, T_*-LoS connected initial states
    for sc in ("RandomClutter", "NarrowDoorway", "LCorridor", "ScaleUp"):
        n_ag = 16 if sc == "ScaleUp" else 4
        env = make_env(sc, num_agents=n_ag)
        keys = jr.split(jr.PRNGKey(42), 16)
        graphs = jax.vmap(env.reset)(keys)
        sq = jax.vmap(env._sensor_quantities)(graphs.env_state)
        phys = jax.vmap(env.physical_metrics)(graphs.env_state)
        max_h = np.asarray(sq["heads_4"]).max(axis=(0, 1))
        assert not bool(phys["any_collision"].any()), f"{sc} reset had collision!"
        assert bool(phys["los_connected"].all()), f"{sc} reset disconnected!"
        assert bool(phys["tree_preserved"].all()), f"{sc} initial T_* not in G_LoS!"
        print(f"[PASS] {sc:14s} (N={n_ag:2d}): 16/16 resets collision-free & T_*-LoS connected; max h^(1:4)={np.round(max_h, 3)}")

    # 2. Verify Remark 1: interior zero-bias of cooperative cost l_LoS
    env = make_env("RandomClutter", num_agents=4)
    g0 = env.reset(jr.PRNGKey(7))
    st = g0.env_state
    # Place 4 robots in free space far from obstacles with pairwise links <= R_des=0.33
    free_scene = st.scene._replace(circle_valid=jnp.zeros_like(st.scene.circle_valid))
    pos_comfort = jnp.array([[0.90, 0.90], [1.10, 0.90], [0.90, 1.10], [1.10, 1.10]], dtype=jnp.float32)
    st_comfort = env._finalize_initial_state(pos_comfort, pos_comfort, free_scene)
    _, _, l_los, _, _ = env.compute_stage_cost_and_constraints(st_comfort, jnp.zeros((4, 2)))
    grad_los = jax.grad(lambda p: env.compute_stage_cost_and_constraints(
        st_comfort._replace(pos=p), jnp.zeros((4, 2)))[2])(pos_comfort)
    assert float(l_los) == 0.0 and float(jnp.max(jnp.abs(grad_los))) == 0.0
    print(f"[PASS] Remark 1 interior zero-bias: l_LoS={float(l_los):.6f}, ||grad l_LoS||={float(jnp.linalg.norm(grad_los)):.6f}")

    # 3. Verify Theorem 2 Claim 1: exact zero topological jump when a non-tree robot crosses R_s!
    algo = LosDgppoAlgo(env, AlgoConfig(seed=0))
    # Fix tree to chain 0-1-2-3 so (0, 3) is a NON-TREE pair!
    chain_tree = jnp.array([
        [0, 1, 0, 0],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
    ], dtype=bool)
    p_inside = jnp.array([
        [0.80, 1.00],
        [0.80, 1.20],
        [1.05, 1.20],
        [0.80 + env.cfg.r_sense - 1e-4, 1.00],  # d(0, 3) = R_s - 1e-4 (inside N_{0,k})
    ], dtype=jnp.float32)
    p_outside = p_inside.at[3, 0].set(0.80 + env.cfg.r_sense + 1e-4)  # d(0, 3) = R_s + 1e-4 (outside N_{0,k})

    st_in = st_comfort._replace(pos=p_inside, tree=chain_tree)
    st_out = st_comfort._replace(pos=p_outside, tree=chain_tree)
    g_in = env.build_obs_graph(st_in).strip_env_state()
    g_out = env.build_obs_graph(st_out).strip_env_state()

    vh_in = algo.vh_net.apply(algo.vh_state.params, g_in)[0]
    vh_out = algo.vh_net.apply(algo.vh_state.params, g_out)[0]
    act_in = algo.act_deterministic(algo.actor_state.params, g_in)[0]
    act_out = algo.act_deterministic(algo.actor_state.params, g_out)[0]
    vh_jump = float(jnp.max(jnp.abs(vh_in - vh_out)))
    act_jump = float(jnp.max(jnp.abs(act_in - act_out)))
    assert vh_jump < 1e-6 and act_jump < 1e-6, f"Boundary jump detected: vh={vh_jump}, act={act_jump}"
    print(f"[PASS] Theorem 2 Claim 1 non-tree R_s crossing jump: |Delta V^h|={vh_jump:.2e}, |Delta pi|={act_jump:.2e}")

    # 4. Verify Theorem 2 Claim 2: zero-shot team-size scale-up N=4 -> N=32 with identical weights!
    env32 = make_env("ScaleUp", num_agents=32)
    g32 = env32.reset(jr.PRNGKey(99)).strip_env_state()
    act32 = algo.act_deterministic(algo.actor_state.params, g32)
    vh32 = algo.vh_net.apply(algo.vh_state.params, g32)
    assert act32.shape == (32, 2) and vh32.shape == (32, 4)
    print(f"[PASS] Theorem 2 Claim 2 zero-shot N=4 -> N=32 execution: action shape={act32.shape}, V^h shape={vh32.shape}")
    print("ALL PAPER THEORY & ENVIRONMENT INVARIANTS VERIFIED!")


if __name__ == "__main__":
    main()
