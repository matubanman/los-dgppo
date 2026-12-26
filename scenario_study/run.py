"""Evaluate frozen paper checkpoints and decentralized CBF-QP on shared states."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from los_dgppo.algo.dec_cbf_qp import DEFAULT_DEC_CBF_ALPHA, INNER_GAIN, NOMINAL_PD, dec_cbf_qp_action
from los_dgppo.env.geometry import pairwise_segment_clearance
from los_dgppo.env.los_lidar_env import EnvConfig, LosLidarEnv
from los_dgppo.nn import ActorNet
from .maps import layouts, check_all, obstacle_gap
from .tree_metrics import tree_intact

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["los_dgppo", "gnn_ppo_penalty", "vanilla_dgppo", "dec_cbf_qp"]
STEPS = dict(DenseClutter=240, Switchback=720, Inspection=280, DigitTwo=1500)
STEPS["SwitchbackFilled"] = STEPS["Switchback"]


@lru_cache(None)
def rollout(cfg, net_args, handcrafted, steps):
    env = LosLidarEnv(cfg)
    if not handcrafted:
        net = ActorNet(action_dim=2, embed_dim=net_args[0], n_heads=net_args[1], gnn_layers=net_args[2])

    def episode(params, state):
        def step(graph, _):
            if handcrafted:
                action, slack = dec_cbf_qp_action(env, graph.strip_env_state(), params)
            else:
                mean, _ = net.apply(params, graph.strip_env_state())
                action = jnp.tanh(mean)
            nxt, _, _, _, info = env.step(graph, action)
            st = graph.env_state
            clr = pairwise_segment_clearance(st.pos, st.scene)
            d = jnp.linalg.norm(st.pos[:,None] - st.pos[None,:], axis=-1)
            adj = (clr >= cfg.r_los_0) & (d <= cfg.r_los_max) & ~jnp.eye(4, dtype=bool)
            out = dict(pos=st.pos, adj=adj, safe=~info["any_collision"],
                       connected=info["los_connected"], reach=info["all_at_goal"],
                       cost=info["task_cost"])
            if handcrafted:
                out.update(slack=slack, action=action, vel=st.vel)
            return nxt, out
        return jax.lax.scan(step, env.build_obs_graph(state), None, length=steps)[1]
    return jax.jit(jax.vmap(episode, in_axes=(None, 0)))


def resolve_model_dir(model_name: str):
    cand = ROOT / "runs/RandomClutter" / model_name
    if cand.is_dir():
        return cand
    return ROOT / "pretrained" / model_name


def load(name, steps, alpha):
    if name == "dec_cbf_qp":
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("CBF gains must be finite and positive")
        return (rollout(EnvConfig(max_steps=steps), (), True, steps), jnp.float32(alpha),
                dict(alpha0=INNER_GAIN, alpha=alpha, nominal_pd=NOMINAL_PD,
                     solver="2D half-plane projection, minimum common slack if infeasible"))
    folder = resolve_model_dir(name + "_n4_s0")
    config = yaml.safe_load((folder / "config.yaml").read_text())
    cfg = EnvConfig(**config["env_cfg"])._replace(max_steps=steps)
    net = config["algo_cfg"]
    net_args = (net["embed_dim"], net["n_heads"], net["actor_gnn_layers"])
    path = folder / "checkpoints/best/checkpoint.pkl"
    payload = path.read_bytes()
    weights = pickle.loads(payload)
    return (rollout(cfg, net_args, False, steps), weights["actor"],
            dict(checkpoint=str(path.relative_to(ROOT)), sha256=hashlib.sha256(payload).hexdigest(),
                 step=weights.get("step")))


def evaluate(states, method, k, batch=64, alpha=DEFAULT_DEC_CBF_ALPHA):
    fn, params, record = load(method, k, alpha)
    blocks = []
    for i in range(0, len(states.pos), batch):
        chunk = jax.tree_util.tree_map(lambda a: a[i:i+batch], states)
        blocks.append(jax.device_get(fn(params, chunk)))
    data = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    if method == "dec_cbf_qp":
        cfg = EnvConfig()
        v_next = data["vel"] + cfg.dt * cfg.a_max * data["action"]
        if (not all(np.isfinite(data[name]).all() for name in ("vel", "action", "slack"))
                or np.max(np.abs(data["action"])) > 1. + 1e-6
                or np.max(np.abs(v_next)) > cfg.v_max + 1e-6):
            raise ValueError("Nonfinite control or hard input/speed constraint violation")
    state = jax.device_get(states)
    sc = state.scene
    data.update(goal=state.goal, tree=state.tree, size=sc.area_size[0], centers=sc.circle_centers,
                radii=sc.circle_radii, valid=sc.circle_valid, rect=sc.rect_centers,
                wh=sc.rect_wh, rect_valid=sc.rect_valid)
    np.testing.assert_allclose(state.pos, data["pos"][:,0], atol=1e-6)
    np.testing.assert_array_equal(
        np.linalg.matrix_power(data["adj"].astype(int) + np.eye(4, dtype=int), 3).all((-1,-2)),
        data["connected"])
    return data, record


def metrics(x):
    s, l, r = x["safe"].all(1), x["connected"].all(1), x["reach"][:, -1]
    # Preserve the historical los/joint fields for the archived validation protocol.
    intact = tree_intact(x["tree"], x["adj"])
    if (intact & ~x["connected"]).any():
        raise ValueError("A preserved spanning tree must connect the physical graph")
    tree = intact.all(1)
    return dict(n=len(s), safe=s.sum(), tree=tree.sum(), reach=r.sum(),
                tree_joint=(s & tree & r).sum(), tree_steps=intact.sum(),
                los=l.sum(), joint=(s & l & r).sum(),
                cost=x["cost"].sum(1).mean(), wall_contact=np.any(
                    (x["pos"] < .05) | (x["pos"] > float(x["size"])-.05), axis=(1,2,3)).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--alpha", type=float, default=DEFAULT_DEC_CBF_ALPHA, help="Outer CBF gain")
    parser.add_argument("--pilot", action="store_true")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    records = dict(seed=a.seed, n=a.n, pilot=a.pilot, cases=a.cases, methods={})
    rows = []
    for case in a.cases:
        variant = dict(DenseClutter="original", Switchback="six_bends", Inspection="paired_stations",
                       DigitTwo="staggered_bollards", SwitchbackFilled="sealed_walls_three_bollards")[case]
        tag = case
        k = STEPS[case]
        states, levels = layouts(case, a.seed, a.n)
        allow_wall_contact = case == "SwitchbackFilled"
        gap = float(obstacle_gap(states.scene, allow_wall_contact=allow_wall_contact))
        if gap <= 0 and not allow_wall_contact:
            raise ValueError(f"{case}: overlapping or touching obstacle pair (gap={gap})")
        margins = np.asarray(check_all(states))
        extent = np.stack([margins[:,:,0].min(0), margins[:,:,1].min(0),
                           margins[:,:,2].max(0), margins[:,:,3].min(0)], 1)
        print(case, "obstacle separation", gap, "start/goal (obs gap, robot gap, longest link, LoS gap)", extent, flush=True)
        records[case] = dict(steps=k, min_obstacle_gap=gap, endpoint_checks=extent.tolist())
        if case != "DenseClutter":
            assert np.all(extent[:,0] >= .072) and np.all(extent[:,1] >= .122)
            assert np.all(extent[:,2] <= .44) and np.all(extent[:,3] >= .05)
        np.testing.assert_array_equal(np.asarray(states.tree).sum((1,2)), np.full(a.n,6))
        for method in a.methods:
            x, rec = evaluate(states, method, k, alpha=a.alpha)
            records["methods"][method] = rec
            x["level"] = levels
            row = dict(case=case, variant=variant, method=method, **metrics(x))
            print(tag, method, "safe/tree/reach/tree_joint/cost/wall",
                  *[round(float(row[k]),3) for k in ("safe","tree","reach","tree_joint","cost","wall_contact")], flush=True)
            rows.append(row)
            np.savez_compressed(a.out / f"{tag}__{method}.npz", **x)
            with (a.out / "results.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            (a.out / "protocol.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
