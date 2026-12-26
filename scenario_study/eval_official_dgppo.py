"""Evaluate a frozen upstream LidarTarget actor in the shared paper simulator.

Run from los_dgppo with the upstream checkout on PYTHONPATH. The adapter
uses the paper simulator's ray hits with the original LidarTarget graph
builder and deterministic recurrent actor.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import dgppo
from dgppo.algo import make_algo
from dgppo.env import make_env
from dgppo.env.lidar_env.base import LidarEnvState

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from los_dgppo.env.geometry import lidar_scan, pairwise_segment_clearance
from los_dgppo.env.los_lidar_env import EnvConfig, LosLidarEnv
from .maps import layouts
from .run import STEPS, metrics


REFERENCES = {
    "DenseClutter": "cbf_test",
    "Switchback": "cbf_test",
    "Inspection": "cbf_test",
    "SwitchbackFilled": "six_turn_filled_table2",
}
ROOT = Path(__file__).resolve().parents[1]


def official_controller(run, step):
    config = yaml.unsafe_load_all((run / "config.yaml").read_text())
    saved = next(config)
    if (saved.algo, saved.env) != ("dgppo", "LidarTarget"):
        raise ValueError("Expected upstream DGPPO trained on LidarTarget")
    env = make_env(saved.env, num_agents=4, num_obs=saved.obs,
                   n_rays=saved.n_rays, full_observation=saved.full_observation)
    algo = make_algo(
        algo=saved.algo, env=env, node_dim=env.node_dim, edge_dim=env.edge_dim,
        state_dim=env.state_dim, action_dim=env.action_dim, n_agents=env.num_agents,
        cost_weight=saved.cost_weight, actor_gnn_layers=saved.actor_gnn_layers,
        Vl_gnn_layers=saved.Vl_gnn_layers, Vh_gnn_layers=saved.Vh_gnn_layers,
        lr_actor=saved.lr_actor, lr_Vl=saved.lr_Vl, max_grad_norm=2.0,
        seed=saved.seed, use_rnn=saved.use_rnn, rnn_layers=saved.rnn_layers,
        use_lstm=saved.use_lstm,
    )
    algo.load(str(run / "models"), step)
    return env, algo, saved


def evaluate(official_env, algo, states, steps, batch_size):
    cfg = EnvConfig(max_steps=steps, use_occluder_graph=False)
    env = LosLidarEnv(cfg)
    limit = official_env.params["comm_radius"]
    rays = official_env.params["n_rays"]
    k_hits = official_env.params["top_k_rays"]

    def episode(state):
        def one_step(carry, _):
            graph, rnn = carry
            st = graph.env_state
            hits, ranges, _ = lidar_scan(st.pos, st.scene, rays, limit)
            indices = jnp.argsort(ranges, axis=-1)[:, :k_hits]
            hits = jnp.take_along_axis(hits, indices[..., None], axis=1) + st.pos[:, None]
            agent = jnp.concatenate([st.pos, st.vel], axis=-1)
            goal = jnp.concatenate([st.goal, jnp.zeros_like(st.goal)], axis=-1)
            obs = official_env.get_graph(LidarEnvState(agent, goal, None), hits)
            action, next_rnn = algo.act(obs, rnn)
            nxt, _, _, _, info = env.step(graph, action)
            clearance = pairwise_segment_clearance(st.pos, st.scene)
            dist = jnp.linalg.norm(st.pos[:, None] - st.pos[None], axis=-1)
            adj = (clearance >= cfg.r_los_0) & (dist <= cfg.r_los_max)
            adj = adj & ~jnp.eye(env.num_agents, dtype=bool)
            record = dict(pos=st.pos, adj=adj, safe=~info["any_collision"],
                          connected=info["los_connected"], reach=info["all_at_goal"],
                          cost=info["task_cost"], action=action,
                          obs_collision=info["obs_collision"],
                          pair_collision=info["pair_collision"])
            return (nxt, next_rnn), record

        start = env.build_obs_graph(state), algo.init_rnn_state
        return jax.lax.scan(one_step, start, None, length=steps)[1]

    rollout = jax.jit(jax.vmap(episode))
    blocks = []
    for i in range(0, len(states.pos), batch_size):
        chunk = jax.tree_util.tree_map(lambda a: a[i:i + batch_size], states)
        blocks.append(jax.device_get(rollout(chunk)))
    data = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    assert np.isfinite(data["pos"]).all() and np.isfinite(data["action"]).all()
    assert np.abs(data["action"]).max() <= 1.000001
    sc = states.scene
    data.update(goal=states.goal, tree=states.tree, size=sc.area_size[0],
                centers=sc.circle_centers, radii=sc.circle_radii, valid=sc.circle_valid,
                rect=sc.rect_centers, wh=sc.rect_wh, rect_valid=sc.rect_valid)
    np.testing.assert_array_equal(
        np.linalg.matrix_power(data["adj"].astype(int) + np.eye(4, dtype=int), 3).all((-1, -2)),
        data["connected"],
    )
    np.testing.assert_array_equal(data["safe"], ~(data["obs_collision"] | data["pair_collision"]))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", choices=tuple(REFERENCES), default=list(REFERENCES))
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    official_dir = Path(dgppo.__file__).resolve().parents[1]
    official_env, algo, saved = official_controller(args.run, args.step)
    actor_path = args.run.resolve() / "models" / str(args.step) / "actor.pkl"
    protocol = dict(
        upstream_checkout=str(official_dir),
        upstream_commit=subprocess.check_output(
            ["git", "-C", str(official_dir), "rev-parse", "HEAD"], text=True).strip(),
        actor=str(actor_path),
        actor_sha256=hashlib.sha256(actor_path.read_bytes()).hexdigest(),
        training_environment=saved.env,
        training_agents=saved.num_agents,
        training_obstacles=saved.obs,
        training_seed=saved.seed,
        eval_seed=20261213,
        eval_episodes=256,
        sensor_adapter="Paper LiDAR rays, original nearest-hit count and LidarTarget graph",
        dynamics_and_metrics="Shared paper environment",
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    rows = []
    for case in args.cases:
        states, levels = layouts(case, protocol["eval_seed"], protocol["eval_episodes"])
        ref = ROOT / "results/scenario_study" / REFERENCES[case] / f"{case}__vanilla_dgppo.npz"
        with np.load(ref) as a:
            np.testing.assert_array_equal(states.pos, a["pos"][:, 0])
            np.testing.assert_array_equal(states.goal, a["goal"])
            np.testing.assert_array_equal(states.tree, a["tree"])
            for key, field in [("centers", "circle_centers"), ("radii", "circle_radii"),
                               ("valid", "circle_valid"), ("rect", "rect_centers"),
                               ("wh", "rect_wh"), ("rect_valid", "rect_valid")]:
                np.testing.assert_array_equal(getattr(states.scene, field), a[key])
        data = evaluate(official_env, algo, states, STEPS[case], args.batch)
        np.testing.assert_array_equal(data["pos"][:, 0], states.pos)
        row = dict(case=case, steps=STEPS[case], **metrics(data))
        rows.append(row)
        print(row, flush=True)
        np.savez_compressed(args.out / f"{case}__official_dgppo.npz", level=levels, **data)
        with (args.out / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
