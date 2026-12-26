"""Interactive Visual Manual Tester for LOS-DGPPO (`http://127.0.0.1:8765`).

Allows interactive manual testing of trained LOS-DGPPO checkpoints against baselines:
  - Drag robot start/live positions and drag goals ★ dynamically (even mid-flight!)
  - Draw, drag, resize, rotate (mouse wheel), and delete cylindrical or rotated-rectangle obstacles
  - Manually toggle designated spanning-tree edges T_* or auto-recompute Euclidean MST
  - Switch live between trained checkpoints, DecCBF-QP+LoS, the legacy two-step controller, and Nominal PD,
    and replay the exact same hand-crafted obstacle map from start for direct comparison
  - Optional keyboard override (WASD / Arrow keys) to drive any selected robot manually and
    observe emergent LoS corner-relay behavior from teammates
  - Real-time 32-ray LiDAR visualization and 4-head constraint h_i^{(1:4)} & neural barrier V_psi^h meters
  - One-click GIF export of manual test trajectories
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlparse
import webbrowser

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from PIL import Image, ImageDraw
import yaml

from los_dgppo.algo import DEFAULT_DEC_CBF_ALPHA, AlgoConfig, LosDgppoAlgo, dec_cbf_qp_action
from los_dgppo.algo.baselines import reactive_los_cbf_qp_action
from los_dgppo.env import make_env
from los_dgppo.env.geometry import (
    ObstacleScene,
    bounded_degree_euclidean_mst,
    is_graph_connected,
    pairwise_segment_clearance,
)
from los_dgppo.env.los_lidar_env import EnvConfig, EnvState, LosLidarEnv
from test_dense_scattered import sample_dense_scattered_scene


ROOT_DIR = Path(__file__).resolve().parent
EXPORT_DIR = ROOT_DIR / "visualizations" / "manual_tests"
MAX_CIRCLES = 40
MAX_RECTS = 40


def discover_checkpoints() -> list[dict]:
    """Scan pretrained/ and runs/ for all available trained checkpoints."""
    items = []
    search_roots = []
    pretrained_dir = ROOT_DIR / "pretrained"
    if pretrained_dir.exists():
        search_roots.extend(sorted(pretrained_dir.glob("*/config.yaml")))
    runs_dir = ROOT_DIR / "runs"
    if runs_dir.exists():
        search_roots.extend(sorted(runs_dir.glob("*/*/config.yaml")))

    for cfg_path in search_roots:
        run_dir = cfg_path.parent
        rel_run = run_dir.relative_to(ROOT_DIR)
        ckpt_root = run_dir / "checkpoints"
        if not ckpt_root.exists():
            continue
        if (ckpt_root / "best" / "checkpoint.pkl").exists():
            step_info = ""
            best_json = run_dir / "best.json"
            if best_json.exists():
                try:
                    bdata = json.loads(best_json.read_text())
                    step_info = f" (step={bdata.get('step')}, SafeLoS={bdata.get('safe_los_reach_pct', 0):.1f}%)"
                except Exception:
                    pass
            items.append(dict(
                id=f"ckpt::{rel_run}::best",
                label=f"LOS-DGPPO | {rel_run} [best]{step_info}",
                kind="ckpt",
                run_dir=str(run_dir),
                ckpt_name="best",
            ))
        # Also list final checkpoint if distinct
        numeric_ckpts = sorted(
            [d.name for d in ckpt_root.iterdir() if d.is_dir() and d.name.isdigit() and (d / "checkpoint.pkl").exists()],
            key=lambda s: int(s),
        )
        if numeric_ckpts:
            last_c = numeric_ckpts[-1]
            items.append(dict(
                id=f"ckpt::{rel_run}::{last_c}",
                label=f"LOS-DGPPO | {rel_run} [step {last_c}]",
                kind="ckpt",
                run_dir=str(run_dir),
                ckpt_name=last_c,
            ))

    items.append(dict(
        id="baseline::dec_cbf_qp",
        label=f"Baseline | DecCBF-QP+LoS (外层增益 {DEFAULT_DEC_CBF_ALPHA:g})",
        kind="dec_cbf_qp",
    ))
    items.append(dict(
        id="baseline::reactive_cbf_qp",
        label="Baseline | 两步预测控制器 (历史复现，非 QP)",
        kind="reactive",
    ))
    items.append(dict(
        id="baseline::nominal_pd",
        label="Baseline | Nominal PD (无避障/无连通约束纯趋向控制)",
        kind="pd",
    ))
    return items


def pad_scene_arrays(circles: list[dict], rects: list[dict], area_size: float) -> ObstacleScene:
    """Pack Python obstacle lists into fixed-shape ObstacleScene so JAX never recompiles on edits."""
    cc = np.full((MAX_CIRCLES, 2), -100.0, dtype=np.float32)
    cr = np.zeros((MAX_CIRCLES,), dtype=np.float32)
    cv = np.zeros((MAX_CIRCLES,), dtype=bool)
    for idx, c in enumerate(circles[:MAX_CIRCLES]):
        cc[idx] = [float(c["x"]), float(c["y"])]
        cr[idx] = max(float(c["r"]), 0.01)
        cv[idx] = True

    rc = np.full((MAX_RECTS, 2), -100.0, dtype=np.float32)
    rwh = np.zeros((MAX_RECTS, 2), dtype=np.float32)
    rth = np.zeros((MAX_RECTS,), dtype=np.float32)
    rv = np.zeros((MAX_RECTS,), dtype=bool)
    for idx, r in enumerate(rects[:MAX_RECTS]):
        rc[idx] = [float(r["x"]), float(r["y"])]
        rwh[idx] = [max(float(r["w"]), 0.01), max(float(r["h"]), 0.01)]
        rth[idx] = float(r.get("theta", 0.0))
        rv[idx] = True

    return ObstacleScene(
        circle_centers=jnp.asarray(cc),
        circle_radii=jnp.asarray(cr),
        circle_valid=jnp.asarray(cv),
        rect_centers=jnp.asarray(rc),
        rect_wh=jnp.asarray(rwh),
        rect_theta=jnp.asarray(rth),
        rect_valid=jnp.asarray(rv),
        area_size=jnp.asarray(float(area_size), dtype=jnp.float32),
        include_boundary_walls=True,
    )


def unpack_scene_to_lists(scene: ObstacleScene) -> tuple[list[dict], list[dict]]:
    sc = jax.device_get(scene)
    circles = []
    for c, rad, val in zip(sc.circle_centers, sc.circle_radii, sc.circle_valid):
        if bool(val) and float(rad) > 0.0:
            circles.append(dict(x=round(float(c[0]), 4), y=round(float(c[1]), 4), r=round(float(rad), 4)))
    rects = []
    for c, wh, th, val in zip(sc.rect_centers, sc.rect_wh, sc.rect_theta, sc.rect_valid):
        if bool(val) and float(wh[0]) > 0.0 and float(wh[1]) > 0.0:
            rects.append(dict(
                x=round(float(c[0]), 4),
                y=round(float(c[1]), 4),
                w=round(float(wh[0]), 4),
                h=round(float(wh[1]), 4),
                theta=round(float(th), 4),
            ))
    return circles, rects


class CompiledKernel:
    """Cached JIT-compiled functions for a fixed team size N and EnvConfig."""

    def __init__(self, env: LosLidarEnv):
        self.env = env

        def compute_tree(pos: jnp.ndarray, scene: ObstacleScene) -> jnp.ndarray:
            n = env.num_agents
            eye = jnp.eye(n, dtype=bool)
            dist = jnp.linalg.norm(pos[:, None, :] - pos[None, :, :] + eye[:, :, None], axis=-1)
            seg_clr = pairwise_segment_clearance(pos, scene)
            valid_los = (~eye) & (dist <= env.cfg.r_los_max) & (seg_clr >= env.cfg.r_los_0)
            return bounded_degree_euclidean_mst(pos, valid_los, max_degree=env.cfg.max_tree_degree)

        def inspect_state(state: EnvState):
            sq = env._sensor_quantities(state)
            obs_graph = env.build_obs_graph(state, sq)
            phys = env.physical_metrics(state)
            n = env.num_agents
            eye = jnp.eye(n, dtype=bool)
            pair_d = sq["dist_ij"]
            seg_clr = pairwise_segment_clearance(state.pos, state.scene)
            e_los = (~eye) & (pair_d <= env.cfg.r_los_max) & (seg_clr >= env.cfg.r_los_0)
            return obs_graph, sq, phys, e_los, seg_clr

        def dec_cbf_act(obs_graph):
            return dec_cbf_qp_action(env, obs_graph, DEFAULT_DEC_CBF_ALPHA)[0]

        def reactive_act(obs_graph):
            return reactive_los_cbf_qp_action(env, obs_graph)

        def pd_act(obs_graph):
            vel = obs_graph.ego_feat[:, :2]
            gvec = obs_graph.ego_feat[:, 2:4]
            return jnp.clip(0.45 * gvec - 0.50 * vel, -1.0, 1.0)

        def step_dynamics(state: EnvState, action: jnp.ndarray):
            obs_graph = env.build_obs_graph(state)
            next_graph, _, _, _, info = env.step(obs_graph, action)
            return next_graph.env_state, info

        self.compute_tree_jit = jax.jit(compute_tree)
        self.inspect_jit = jax.jit(inspect_state)
        self.dec_cbf_act_jit = jax.jit(dec_cbf_act)
        self.reactive_act_jit = jax.jit(reactive_act)
        self.pd_act_jit = jax.jit(pd_act)
        self.step_dynamics_jit = jax.jit(step_dynamics)


class ManualTesterSession:
    """Thread-safe interactive simulation state."""

    def __init__(self):
        self.lock = threading.Lock()
        self.checkpoints = discover_checkpoints()
        self.controller_id = self.checkpoints[0]["id"]

        self.num_agents = 4
        self.area_size = 2.0
        self.preset_name = "RandomClutter"
        self.seed = 2026

        self.kernels: dict[tuple, CompiledKernel] = {}
        self.loaded_algos: dict[tuple[str, str, int], tuple[LosDgppoAlgo, object, object]] = {}

        # Editable initial configuration (for "Reset to Start" comparison!)
        self.init_pos = np.zeros((4, 2), dtype=np.float32)
        self.init_goal = np.zeros((4, 2), dtype=np.float32)
        self.init_tree = np.zeros((4, 4), dtype=bool)
        self.circles: list[dict] = []
        self.rects: list[dict] = []

        # Live rollout state
        self.state: EnvState | None = None
        self.cum_task_cost = 0.0
        self.cum_los_cost = 0.0
        self.collision_steps = 0
        self.los_break_steps = 0
        self.last_action = np.zeros((4, 2), dtype=np.float32)
        self.history: list[dict] = []

        self.load_preset("RandomClutter", num_agents=4, seed=2026, area_size=2.0)

    def _get_env_and_kernel(self, num_agents: int, area_size: float) -> tuple[LosLidarEnv, CompiledKernel]:
        # Match checkpoint env_cfg if a checkpoint controller is active
        ctrl = self._current_controller_meta()
        env_kw = {}
        if ctrl["kind"] == "ckpt":
            cfg_data = yaml.safe_load((Path(ctrl["run_dir"]) / "config.yaml").read_text())
            env_kw = dict(cfg_data["env_cfg"])
            for drop_k in ("scenario", "num_agents", "area_size", "max_steps", "n_obs"):
                env_kw.pop(drop_k, None)

        key = (num_agents, tuple(sorted(env_kw.items())))
        if key not in self.kernels:
            cfg = EnvConfig(
                scenario="RandomClutter",
                num_agents=num_agents,
                n_obs=8,
                area_size=area_size,
                max_steps=999999,
                **env_kw,
            )
            env = LosLidarEnv(cfg)
            self.kernels[key] = CompiledKernel(env)
        kernel = self.kernels[key]
        return kernel.env, kernel

    def _current_controller_meta(self) -> dict:
        self.checkpoints = discover_checkpoints()
        for c in self.checkpoints:
            if c["id"] == self.controller_id:
                return c
        self.controller_id = self.checkpoints[0]["id"]
        return self.checkpoints[0]

    def _get_loaded_ckpt_fns(self, ctrl: dict, env: LosLidarEnv):
        cache_key = (ctrl["run_dir"], ctrl["ckpt_name"], env.num_agents)
        if cache_key not in self.loaded_algos:
            cfg_data = yaml.safe_load((Path(ctrl["run_dir"]) / "config.yaml").read_text())
            algo_cfg = AlgoConfig(**cfg_data["algo_cfg"])
            algo = LosDgppoAlgo(env, algo_cfg)
            algo.load(Path(ctrl["run_dir"]) / "checkpoints" / ctrl["ckpt_name"])
            act_jit = jax.jit(lambda g: algo.act_deterministic(algo.actor_state.params, g))
            if algo.use_barrier_critic:
                vh_jit = jax.jit(lambda g: algo.vh_net.apply(algo.vh_state.params, g.strip_env_state()))
            else:
                vh_jit = None
            self.loaded_algos[cache_key] = (algo, act_jit, vh_jit)
        return self.loaded_algos[cache_key]

    def _sync_scene_into_state(self, recompute_tree: bool = False):
        _, kernel = self._get_env_and_kernel(self.num_agents, self.area_size)
        scene = pad_scene_arrays(self.circles, self.rects, self.area_size)
        pos = self.state.pos if self.state is not None else jnp.asarray(self.init_pos)
        vel = self.state.vel if self.state is not None else jnp.zeros_like(pos)
        goal = self.state.goal if self.state is not None else jnp.asarray(self.init_goal)
        tree = kernel.compute_tree_jit(pos, scene) if recompute_tree else (
            self.state.tree if self.state is not None else jnp.asarray(self.init_tree)
        )
        at_goal = jnp.linalg.norm(pos - goal, axis=-1) <= kernel.env.cfg.goal_radius
        ever = (self.state.ever_reached | at_goal) if self.state is not None else at_goal
        step_c = self.state.step_count if self.state is not None else jnp.asarray(0, dtype=jnp.int32)
        self.state = EnvState(
            pos=pos,
            vel=vel,
            goal=goal,
            tree=tree,
            scene=scene,
            step_count=step_c,
            ever_reached=ever,
        )
        if int(step_c) == 0:
            self.init_tree = np.asarray(jax.device_get(tree), dtype=bool)

    def _record_frame(self, payload: dict):
        if len(self.history) < 1200:
            self.history.append(dict(
                step=payload["step"],
                area_size=payload["area_size"],
                pos=payload["pos"],
                goal=payload["goal"],
                tree=payload["tree"],
                e_los=payload["e_los"],
                circles=payload["circles"],
                rects=payload["rects"],
                any_collision=payload["any_collision"],
                los_connected=payload["los_connected"],
            ))

    def reset_to_start(self, recompute_tree: bool = False):
        _, kernel = self._get_env_and_kernel(self.num_agents, self.area_size)
        scene = pad_scene_arrays(self.circles, self.rects, self.area_size)
        pos_j = jnp.asarray(self.init_pos, dtype=jnp.float32)
        goal_j = jnp.asarray(self.init_goal, dtype=jnp.float32)
        if recompute_tree:
            tree_j = kernel.compute_tree_jit(pos_j, scene)
            self.init_tree = np.asarray(jax.device_get(tree_j), dtype=bool)
        else:
            tree_j = jnp.asarray(self.init_tree, dtype=bool)
        at_goal = jnp.linalg.norm(pos_j - goal_j, axis=-1) <= kernel.env.cfg.goal_radius
        self.state = EnvState(
            pos=pos_j,
            vel=jnp.zeros_like(pos_j),
            goal=goal_j,
            tree=tree_j,
            scene=scene,
            step_count=jnp.asarray(0, dtype=jnp.int32),
            ever_reached=at_goal,
        )
        self.cum_task_cost = 0.0
        self.cum_los_cost = 0.0
        self.collision_steps = 0
        self.los_break_steps = 0
        self.last_action = np.zeros((self.num_agents, 2), dtype=np.float32)
        self.history = []
        snap = self.snapshot()
        self._record_frame(snap)
        return snap

    def load_preset(self, preset: str, num_agents: int = 4, seed: int = 2026,
                    area_size: float | None = None):
        num_agents = int(np.clip(num_agents, 2, 16))
        self.preset_name = preset
        self.num_agents = num_agents
        self.seed = int(seed)

        if preset == "DenseScattered":
            L = float(area_size) if area_size is not None else (2.2 if num_agents <= 4 else round(2.2 * np.sqrt(num_agents / 4.0), 2))
            self.area_size = L
            if num_agents == 4:
                pos_np, goal_np, rdict = sample_dense_scattered_scene(
                    seed=self.seed,
                    area_size=L,
                    n_blocks=18,
                    random_direction=(self.seed % 2 == 1),
                )
            else:
                # Generalize dense scattered blocks for arbitrary N in 2..16
                tmp_env = make_env("ScaleUp", num_agents=num_agents, area_size=L, n_obs=1)
                st0 = jax.device_get(tmp_env.reset(jr.PRNGKey(self.seed)).env_state)
                pos_np, goal_np = np.asarray(st0.pos), np.asarray(st0.goal)
                _, _, rdict = sample_dense_scattered_scene(seed=self.seed, area_size=L, n_blocks=int(16 * np.sqrt(num_agents / 4.0)))
                # Filter out blocks colliding with multi-agent start/goal positions
                keep_c, keep_wh, keep_th = [], [], []
                for c, wh, th, v in zip(rdict["centers"], rdict["wh"], rdict["theta"], rdict["valid"]):
                    if not v:
                        continue
                    rad_b = 0.5 * float(np.hypot(wh[0], wh[1])) + 0.11
                    if np.min(np.linalg.norm(pos_np - c[None, :], axis=-1)) > rad_b and np.min(np.linalg.norm(goal_np - c[None, :], axis=-1)) > rad_b:
                        keep_c.append(c)
                        keep_wh.append(wh)
                        keep_th.append(th)
                rdict = dict(centers=keep_c, wh=keep_wh, theta=keep_th, valid=[True] * len(keep_c))

            self.circles = []
            self.rects = [
                dict(x=round(float(c[0]), 4), y=round(float(c[1]), 4),
                     w=round(float(wh[0]), 4), h=round(float(wh[1]), 4),
                     theta=round(float(th), 4))
                for c, wh, th, val in zip(rdict["centers"], rdict["wh"], rdict["theta"], rdict["valid"])
                if bool(val)
            ]
            self.init_pos = np.asarray(pos_np, dtype=np.float32)
            self.init_goal = np.asarray(goal_np, dtype=np.float32)
            return self.reset_to_start(recompute_tree=True)

        if preset == "Empty":
            L = float(area_size) if area_size is not None else (2.0 if num_agents <= 4 else round(2.0 * np.sqrt(num_agents / 4.0), 2))
            self.area_size = L
            cols = int(np.ceil(np.sqrt(num_agents)))
            rows = int(np.ceil(num_agents / cols))
            gx, gy = np.meshgrid(np.arange(cols) - 0.5 * (cols - 1), np.arange(rows) - 0.5 * (rows - 1))
            offs = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)[:num_agents] * 0.22
            offs = (offs - offs.mean(axis=0, keepdims=True)).astype(np.float32)
            self.init_pos = np.clip(np.array([0.24 * L, 0.50 * L], dtype=np.float32) + offs, 0.15, L - 0.15)
            self.init_goal = np.clip(np.array([0.76 * L, 0.50 * L], dtype=np.float32) + offs, 0.15, L - 0.15)
            self.circles = []
            self.rects = []
            return self.reset_to_start(recompute_tree=True)

        # Standard paper scenarios: RandomClutter | NarrowDoorway | LCorridor
        sc_name = preset if preset in ("RandomClutter", "NarrowDoorway", "LCorridor") else "RandomClutter"
        tmp_env = make_env(scenario=sc_name, num_agents=num_agents, area_size=area_size)
        self.area_size = float(tmp_env.area_size)
        init_g = tmp_env.reset(jr.PRNGKey(self.seed))
        st = jax.device_get(init_g.env_state)
        self.init_pos = np.asarray(st.pos, dtype=np.float32)
        self.init_goal = np.asarray(st.goal, dtype=np.float32)
        self.init_tree = np.asarray(st.tree, dtype=bool)
        self.circles, self.rects = unpack_scene_to_lists(st.scene)
        return self.reset_to_start(recompute_tree=False)

    def compute_action(self, obs_graph, kernel: CompiledKernel) -> tuple[np.ndarray, np.ndarray | None]:
        ctrl = self._current_controller_meta()
        vh_vals = None
        if ctrl["kind"] == "ckpt":
            _, act_jit, vh_jit = self._get_loaded_ckpt_fns(ctrl, kernel.env)
            act = np.asarray(jax.device_get(act_jit(obs_graph)), dtype=np.float32)
            if vh_jit is not None:
                vh_raw = np.asarray(jax.device_get(vh_jit(obs_graph)), dtype=np.float32)
                # Pad to 4 heads if model was 2-head / 3-head ablation
                vh_vals = np.full((self.num_agents, 4), np.nan, dtype=np.float32)
                for slot_i, head_idx in enumerate(kernel.env.cfg.active_head_indices):
                    vh_vals[:, head_idx] = vh_raw[:, slot_i]
        elif ctrl["kind"] == "dec_cbf_qp":
            act = np.asarray(jax.device_get(kernel.dec_cbf_act_jit(obs_graph)), dtype=np.float32)
        elif ctrl["kind"] == "reactive":
            act = np.asarray(jax.device_get(kernel.reactive_act_jit(obs_graph)), dtype=np.float32)
        else:
            act = np.asarray(jax.device_get(kernel.pd_act_jit(obs_graph)), dtype=np.float32)
        return act, vh_vals

    def step(self, n_steps: int = 1, override_robot: int = -1,
             override_action: list[float] | None = None) -> dict:
        n_steps = int(np.clip(n_steps, 1, 8))
        env, kernel = self._get_env_and_kernel(self.num_agents, self.area_size)
        for _ in range(n_steps):
            obs_graph, _, _, _, _ = kernel.inspect_jit(self.state)
            act, _ = self.compute_action(obs_graph, kernel)
            if 0 <= override_robot < self.num_agents and override_action is not None:
                act = act.copy()
                act[override_robot] = np.clip(np.asarray(override_action[:2], dtype=np.float32), -1.0, 1.0)
            self.last_action = act
            next_state, info = kernel.step_dynamics_jit(self.state, jnp.asarray(act))
            info_np = jax.device_get(info)
            self.cum_task_cost += float(info_np["task_cost"])
            self.cum_los_cost += float(info_np["los_cost"])
            if bool(info_np["any_collision"]):
                self.collision_steps += 1
            if not bool(info_np["los_connected"]):
                self.los_break_steps += 1
            self.state = next_state
            snap = self.snapshot()
            self._record_frame(snap)
        return snap

    def apply_edit(self, edit: dict) -> dict:
        kind = edit.get("type")
        step_zero = int(self.state.step_count) == 0

        if kind == "set_controller":
            self.controller_id = str(edit["controller_id"])

        elif kind == "move_goal":
            idx = int(edit["index"])
            if 0 <= idx < self.num_agents:
                xy = np.clip([float(edit["x"]), float(edit["y"])], 0.06, self.area_size - 0.06).astype(np.float32)
                g = np.asarray(jax.device_get(self.state.goal), dtype=np.float32).copy()
                g[idx] = xy
                if step_zero or bool(edit.get("update_init", True)):
                    self.init_goal[idx] = xy
                self.state = self.state._replace(goal=jnp.asarray(g))

        elif kind == "move_robot":
            idx = int(edit["index"])
            if 0 <= idx < self.num_agents:
                xy = np.clip([float(edit["x"]), float(edit["y"])], 0.06, self.area_size - 0.06).astype(np.float32)
                p = np.asarray(jax.device_get(self.state.pos), dtype=np.float32).copy()
                v = np.asarray(jax.device_get(self.state.vel), dtype=np.float32).copy()
                p[idx] = xy
                v[idx] = [0.0, 0.0]
                if step_zero:
                    self.init_pos[idx] = xy
                self.state = self.state._replace(pos=jnp.asarray(p), vel=jnp.asarray(v))
                if bool(edit.get("auto_tree", step_zero)):
                    self._sync_scene_into_state(recompute_tree=True)

        elif kind == "set_obstacles":
            if "circles" in edit:
                self.circles = list(edit["circles"])[:MAX_CIRCLES]
            if "rects" in edit:
                self.rects = list(edit["rects"])[:MAX_RECTS]
            self._sync_scene_into_state(recompute_tree=bool(edit.get("recompute_tree", False)))

        elif kind == "toggle_tree_edge":
            i, j = int(edit["i"]), int(edit["j"])
            if 0 <= i < self.num_agents and 0 <= j < self.num_agents and i != j:
                tr = np.asarray(jax.device_get(self.state.tree), dtype=bool).copy()
                new_val = not tr[i, j]
                tr[i, j] = new_val
                tr[j, i] = new_val
                self.init_tree = tr.copy()
                self.state = self.state._replace(tree=jnp.asarray(tr))

        elif kind == "recompute_tree":
            self._sync_scene_into_state(recompute_tree=True)

        return self.snapshot()

    def snapshot(self) -> dict:
        env, kernel = self._get_env_and_kernel(self.num_agents, self.area_size)
        obs_graph, sq, phys, e_los, _ = kernel.inspect_jit(self.state)
        _, vh_vals = self.compute_action(obs_graph, kernel)

        st_np = jax.device_get(self.state)
        sq_np = jax.device_get(sq)
        phys_np = jax.device_get(phys)
        e_los_np = np.asarray(jax.device_get(e_los), dtype=bool)

        vh_list = None
        if vh_vals is not None:
            vh_list = [
                [None if np.isnan(x) else round(float(x), 4) for x in row]
                for row in vh_vals
            ]

        return dict(
            controller_id=self.controller_id,
            checkpoints=self.checkpoints,
            preset=self.preset_name,
            seed=self.seed,
            num_agents=self.num_agents,
            area_size=round(float(self.area_size), 4),
            step=int(st_np.step_count),
            time_s=round(int(st_np.step_count) * env.cfg.dt, 2),
            cfg=dict(
                dt=env.cfg.dt,
                car_radius=env.cfg.car_radius,
                r_sense=env.cfg.r_sense,
                r_lidar=env.cfg.r_lidar,
                r_los_max=env.cfg.r_los_max,
                r_des=round(env.cfg.r_des, 4),
                r_los_thr=env.cfg.r_los_thr,
                goal_radius=env.cfg.goal_radius,
            ),
            pos=np.round(np.asarray(st_np.pos), 4).tolist(),
            vel=np.round(np.asarray(st_np.vel), 4).tolist(),
            goal=np.round(np.asarray(st_np.goal), 4).tolist(),
            action=np.round(self.last_action, 4).tolist(),
            tree=np.asarray(st_np.tree, dtype=bool).tolist(),
            e_los=e_los_np.tolist(),
            circles=self.circles,
            rects=self.rects,
            lidar_rel=np.round(np.asarray(sq_np["rel_hits"]), 4).tolist(),
            lidar_hit=np.asarray(sq_np["hit_mask"], dtype=bool).tolist(),
            heads_4=np.round(np.asarray(sq_np["heads_4"]), 4).tolist(),
            vh_4=vh_list,
            any_collision=bool(phys_np["any_collision"]),
            obs_collision=bool(phys_np["obs_collision"]),
            pair_collision=bool(phys_np["pair_collision"]),
            agent_collision=np.asarray(phys_np["agent_collision"], dtype=bool).tolist(),
            los_connected=bool(phys_np["los_connected"]),
            tree_preserved=bool(phys_np["tree_preserved"]),
            at_goal=np.asarray(phys_np["at_goal"], dtype=bool).tolist(),
            all_at_goal=bool(phys_np["all_at_goal"]),
            mean_goal_dist=round(float(phys_np["mean_goal_dist"]), 4),
            cum_task_cost=round(self.cum_task_cost, 2),
            cum_los_cost=round(self.cum_los_cost, 2),
            collision_steps=self.collision_steps,
            los_break_steps=self.los_break_steps,
        )

    def export_gif(self) -> dict:
        if len(self.history) < 2:
            return dict(ok=False, error="当前轨迹少于 2 帧，请先运行几步仿真再导出 GIF。")

        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        fname = f"manual_test_{time.strftime('%Y%m%d_%H%M%S')}.gif"
        out_path = EXPORT_DIR / fname

        W = 600
        PAD = 36
        palette = [
            (31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189),
            (255, 127, 14), (23, 190, 207), (227, 119, 194), (140, 86, 75),
        ]
        stride = max(1, len(self.history) // 90)
        pil_frames = []

        for f_idx in range(0, len(self.history), stride):
            fr = self.history[f_idx]
            L = float(fr["area_size"])
            scale = (W - 2 * PAD) / max(L, 1e-3)

            def to_px(x, y):
                return (PAD + x * scale, W - PAD - y * scale)

            img = Image.new("RGB", (W, W), (250, 251, 253))
            dr = ImageDraw.Draw(img)
            dr.rectangle([PAD, PAD, W - PAD, W - PAD], outline=(70, 80, 95), width=2, fill=(255, 255, 255))

            # Draw obstacles
            for c in fr["circles"]:
                cx, cy = to_px(c["x"], c["y"])
                rr = c["r"] * scale
                dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(85, 92, 105), outline=(45, 50, 60))
            for r in fr["rects"]:
                hw, hh = 0.5 * r["w"], 0.5 * r["h"]
                ct, st = np.cos(r["theta"]), np.sin(r["theta"])
                pts = []
                for lx, ly in [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]:
                    wx = r["x"] + lx * ct - ly * st
                    wy = r["y"] + lx * st + ly * ct
                    pts.append(to_px(wx, wy))
                dr.polygon(pts, fill=(139, 30, 30), outline=(85, 15, 15))

            # Draw trails up to f_idx
            n_ag = len(fr["pos"])
            for i in range(n_ag):
                col = palette[i % len(palette)]
                trail = [to_px(self.history[k]["pos"][i][0], self.history[k]["pos"][i][1]) for k in range(0, f_idx + 1, max(1, stride // 2))]
                if len(trail) >= 2:
                    dr.line(trail, fill=col, width=2)

            # Draw T_* links
            for i in range(n_ag):
                for j in range(i + 1, n_ag):
                    if fr["tree"][i][j]:
                        ok_e = fr["e_los"][i][j]
                        p1 = to_px(fr["pos"][i][0], fr["pos"][i][1])
                        p2 = to_px(fr["pos"][j][0], fr["pos"][j][1])
                        dr.line([p1, p2], fill=(27, 158, 119) if ok_e else (220, 53, 69), width=3)

            # Draw goals & robots
            rr_car = max(4.0, 0.05 * scale)
            for i in range(n_ag):
                col = palette[i % len(palette)]
                gx, gy = to_px(fr["goal"][i][0], fr["goal"][i][1])
                dr.regular_polygon((gx, gy, 7), n_sides=5, fill=col, outline=(20, 20, 20))
                px, py = to_px(fr["pos"][i][0], fr["pos"][i][1])
                dr.ellipse([px - rr_car, py - rr_car, px + rr_car, py + rr_car], fill=col, outline=(20, 20, 20), width=2)

            status_txt = (
                f"step={fr['step']} | Safe={'OK' if not fr['any_collision'] else 'COLLISION'} | "
                f"LoS={'CONNECTED' if fr['los_connected'] else 'BROKEN'}"
            )
            dr.text((PAD, 10), status_txt, fill=(25, 110, 50) if (not fr["any_collision"] and fr["los_connected"]) else (190, 30, 30))
            pil_frames.append(img)

        pil_frames[0].save(
            out_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=55,
            loop=0,
        )
        return dict(ok=True, path=str(out_path), download_url=f"/download/{fname}")


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>LOS-DGPPO 交互式手动测试器</title>
<style>
  :root {
    --bg: #f4f6f9;
    --card: #ffffff;
    --border: #dce1e8;
    --primary: #1971c2;
    --primary-hover: #1864ab;
    --success: #2b8a3e;
    --danger: #c92a2a;
    --warn: #e67700;
    --text: #1f2937;
    --muted: #6b7280;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text);
    display: grid;
    grid-template-columns: 350px 1fr 340px;
    height: 100vh; overflow: hidden;
  }
  .sidebar, .rightbar {
    background: var(--card);
    border-right: 1px solid var(--border);
    padding: 14px 16px;
    overflow-y: auto;
    display: flex; flex-direction: column; gap: 12px;
  }
  .rightbar { border-right: none; border-left: 1px solid var(--border); }
  h1 { font-size: 16px; margin: 0 0 2px 0; color: #111827; }
  .sub { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .section {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    background: #fafbfc;
  }
  .section-title {
    font-size: 12.5px; font-weight: 700; color: #374151;
    margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;
  }
  label { font-size: 12px; color: #4b5563; display: block; margin-bottom: 3px; }
  select, input[type="number"] {
    width: 100%; padding: 6px 8px; font-size: 12.5px;
    border: 1px solid #cbd5e1; border-radius: 6px; background: #fff;
  }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }
  button {
    padding: 7px 10px; font-size: 12.5px; font-weight: 600;
    border: 1px solid #cbd5e1; border-radius: 6px;
    background: #fff; color: var(--text); cursor: pointer;
    transition: all 0.12s;
  }
  button:hover { background: #f1f5f9; }
  button.primary { background: var(--primary); color: #fff; border-color: var(--primary); }
  button.primary:hover { background: var(--primary-hover); }
  button.success { background: var(--success); color: #fff; border-color: var(--success); }
  button.danger { background: #fff5f5; color: var(--danger); border-color: #ffc9c9; }
  button.active-tool {
    background: #e7f5ff; color: #1864ab; border-color: #339af0;
    box-shadow: inset 0 0 0 1px #339af0;
  }
  .tool-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .center-stage {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 12px; position: relative; overflow: hidden;
  }
  .topbar-badges {
    display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; justify-content: center;
  }
  .badge {
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;
    border: 1px solid transparent; background: #fff;
  }
  .badge.ok { background: #ebfbee; color: #2b8a3e; border-color: #b2f2bb; }
  .badge.bad { background: #fff5f5; color: #c92a2a; border-color: #ffc9c9; }
  .badge.neutral { background: #fff; color: #374151; border-color: var(--border); }
  canvas {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
    cursor: crosshair;
  }
  .hint-bar {
    margin-top: 8px; font-size: 12px; color: var(--muted); text-align: center;
  }
  .metric-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 12px;
  }
  .metric-box {
    background: #fff; border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px;
  }
  .metric-box .k { color: var(--muted); font-size: 11px; }
  .metric-box .v { font-size: 14px; font-weight: 700; margin-top: 2px; }
  .head-row { margin-bottom: 8px; }
  .head-label { display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 2px; }
  .bar-track {
    height: 8px; background: #e5e7eb; border-radius: 4px; position: relative; overflow: hidden;
  }
  .bar-zero {
    position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: #374151; z-index: 2;
  }
  .bar-fill { height: 100%; border-radius: 4px; transition: width 0.08s; }
  .chk-row { display: flex; align-items: center; gap: 6px; font-size: 12px; margin-bottom: 5px; }
  .robot-pills { display: flex; gap: 4px; flex-wrap: wrap; margin-bottom: 8px; }
  .r-pill {
    padding: 3px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
    cursor: pointer; border: 2px solid transparent; color: #fff; opacity: 0.72;
  }
  .r-pill.sel { opacity: 1.0; border-color: #111827; transform: scale(1.05); }
  #toast {
    font-size: 11.5px; color: #1864ab; word-break: break-all; margin-top: 4px;
  }
</style>
</head>
<body>

<!-- LEFT SIDEBAR -->
<div class="sidebar">
  <div>
    <h1>LOS-DGPPO 手动测试器</h1>
    <div class="sub">实时手绘障碍 / 拖拽起终点 / 对比基线与屏障值</div>
  </div>

  <div class="section">
    <div class="section-title">1. 控制器 / 权重选择</div>
    <select id="ctrlSelect" onchange="onControllerChange()"></select>
    <div style="font-size:11px;color:#6b7280;margin-top:5px;">
      小技巧：手绘好障碍后先跑一遍 LOS-DGPPO，点“重置回起点”再切到 DecCBF-QP+LoS 可同图直观对比死锁/断连。
    </div>
  </div>

  <div class="section">
    <div class="section-title">2. 预设场景与规模</div>
    <div class="row2" style="margin-bottom:6px;">
      <div>
        <label>预设地图</label>
        <select id="presetSelect">
          <option value="RandomClutter">RandomClutter (杂波)</option>
          <option value="DenseScattered">DenseScattered (密集矩形)</option>
          <option value="NarrowDoorway">NarrowDoorway (窄门)</option>
          <option value="LCorridor">LCorridor (90° L走廊)</option>
          <option value="Empty">Empty (空白手绘场地)</option>
        </select>
      </div>
      <div>
        <label>机器人数量 N (2~16)</label>
        <input id="numAgentsInput" type="number" min="2" max="16" value="4">
      </div>
    </div>
    <div class="row2" style="margin-bottom:8px;">
      <div>
        <label>场地边长 L (m)</label>
        <input id="areaInput" type="number" step="0.2" min="1.5" max="5.0" value="2.0">
      </div>
      <div>
        <label>随机种子 Seed</label>
        <input id="seedInput" type="number" value="2026">
      </div>
    </div>
    <div class="row2">
      <button class="primary" onclick="loadPreset(false)">加载场景</button>
      <button onclick="loadPreset(true)">🎲 随机换一张图</button>
    </div>
  </div>

  <div class="section">
    <div class="section-title">3. 鼠标交互编辑工具</div>
    <div class="tool-grid">
      <button id="tool_goal" class="active-tool" onclick="setTool('goal')">★ 拖拽目标点</button>
      <button id="tool_robot" onclick="setTool('robot')">● 拖拽机器人</button>
      <button id="tool_add_rect" onclick="setTool('add_rect')">▭ 画旋转矩形墙</button>
      <button id="tool_add_circle" onclick="setTool('add_circle')">◯ 画圆柱障碍</button>
      <button id="tool_move_obs" onclick="setTool('move_obs')">✥ 移动/滚轮转障碍</button>
      <button id="tool_del_obs" onclick="setTool('del_obs')">✕ 点击删除障碍</button>
      <button id="tool_tree" onclick="setTool('tree')">🔗 点击两车改树边</button>
      <button onclick="recomputeTree()">🌲 自动重算 MST</button>
    </div>
    <div style="margin-top:6px;" class="row2">
      <button class="danger" onclick="clearObstacles()">清空全部障碍物</button>
      <button onclick="swapStartGoal()">⇄ 起终点对调</button>
    </div>
  </div>

  <div class="section">
    <div class="section-title">4. 仿真播放与键盘接管</div>
    <div class="row3" style="margin-bottom:8px;">
      <button id="playBtn" class="success" onclick="togglePlay()">▶ 开始</button>
      <button onclick="stepOnce()">⏭ 单步</button>
      <button onclick="resetToStart()">↺ 回起点</button>
    </div>
    <div class="row2" style="align-items:center;margin-bottom:6px;">
      <label style="margin:0;">步进倍速 (每次请求步数):</label>
      <select id="speedSelect">
        <option value="1">1x (精细 0.03s/帧)</option>
        <option value="2" selected>2x (流畅标准)</option>
        <option value="4">4x (快速预览)</option>
      </select>
    </div>
    <label class="chk-row" style="color:#1864ab;font-weight:600;">
      <input type="checkbox" id="kbOverrideChk">
      键盘 WASD/方向键 手动驾驶当前选中机器人
    </label>
    <button style="width:100%;margin-top:4px;" onclick="exportGif()">🎬 导出当前测试轨迹 GIF</button>
    <div id="toast"></div>
  </div>
</div>

<!-- CENTER CANVAS -->
<div class="center-stage">
  <div class="topbar-badges">
    <span id="badgeSafe" class="badge ok">Safety: OK</span>
    <span id="badgeLos" class="badge ok">Global LoS: CONNECTED</span>
    <span id="badgeTree" class="badge ok">Tree T*: PRESERVED</span>
    <span id="badgeGoal" class="badge neutral">At Goal: 0 / 4</span>
    <span id="badgeStep" class="badge neutral">Step: 0 (0.00 s)</span>
  </div>
  <canvas id="arenaCanvas" width="660" height="660"></canvas>
  <div class="hint-bar" id="toolHint">
    当前工具：【★ 拖拽目标点】— 鼠标左键直接拖动任意五角星目标（支持仿真运行中实时移动目标点！快捷键：空格=暂停/继续，R=回起点）
  </div>
</div>

<!-- RIGHT TELEMETRY -->
<div class="rightbar">
  <div class="section">
    <div class="section-title">全局累计指标</div>
    <div class="metric-grid">
      <div class="metric-box"><div class="k">累计 Task Cost</div><div class="v" id="mTaskCost">0.00</div></div>
      <div class="metric-box"><div class="k">累计 LoS Cost</div><div class="v" id="mLosCost">0.00</div></div>
      <div class="metric-box"><div class="k">碰撞发生步数</div><div class="v" id="mColSteps">0</div></div>
      <div class="metric-box"><div class="k">断连发生步数</div><div class="v" id="mLosSteps">0</div></div>
      <div class="metric-box"><div class="k">平均距目标 (m)</div><div class="v" id="mGoalDist">0.000</div></div>
      <div class="metric-box"><div class="k">连接树边数 |E*|</div><div class="v" id="mTreeEdges">3</div></div>
    </div>
  </div>

  <div class="section">
    <div class="section-title">
      <span>单机局部 4 头约束 h & 屏障 V^h</span>
      <span style="font-size:11px;color:#6b7280;">(≤ 0 为安全)</span>
    </div>
    <div class="robot-pills" id="robotPills"></div>
    <div id="headsContainer"></div>
  </div>

  <div class="section">
    <div class="section-title">图层显示开关</div>
    <label class="chk-row"><input type="checkbox" id="showTrails" checked onchange="draw()"> 显示运动轨迹尾迹</label>
    <label class="chk-row"><input type="checkbox" id="showTree" checked onchange="draw()"> 显示指定生成树 T* 视线边</label>
    <label class="chk-row"><input type="checkbox" id="showAllLos" onchange="draw()"> 显示所有非树可行视线边 G_LoS</label>
    <label class="chk-row"><input type="checkbox" id="showLidar" checked onchange="draw()"> 显示选中机器人 32 线激光雷达</label>
    <label class="chk-row"><input type="checkbox" id="showRadii" checked onchange="draw()"> 显示选中机器人 R_LoS (0.44m) & R_s (0.50m)</label>
  </div>
</div>

<script>
const COLORS = [
  "#1f77b4", "#d62728", "#2ca02c", "#9467bd",
  "#ff7f0e", "#17becf", "#e377c2", "#8c564b",
  "#3b82f6", "#ef4444", "#10b981", "#8b5cf6",
  "#f59e0b", "#06b6d4", "#ec4899", "#6366f1"
];

let state = null;
let playing = false;
let busy = false;
let currentTool = "goal";
let selectedRobot = 0;
let treeFirstRobot = null;
let trails = [];
let dragInfo = null;
let keysDown = {};

const canvas = document.getElementById("arenaCanvas");
const ctx = canvas.getContext("2d");
const PAD = 34;

function worldToCanvas(x, y) {
  const L = state ? state.area_size : 2.0;
  const s = (canvas.width - 2 * PAD) / L;
  return [PAD + x * s, canvas.height - PAD - y * s];
}
function canvasToWorld(px, py) {
  const L = state ? state.area_size : 2.0;
  const s = (canvas.width - 2 * PAD) / L;
  return [(px - PAD) / s, (canvas.height - PAD - py) / s];
}
function mToPx(m) {
  const L = state ? state.area_size : 2.0;
  return m * (canvas.width - 2 * PAD) / L;
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body || {})
  });
  return await res.json();
}

function resetTrails(st) {
  trails = st.pos.map(p => [[p[0], p[1]]]);
}
function pushTrails(st) {
  if (!trails || trails.length !== st.num_agents) {
    resetTrails(st);
    return;
  }
  for (let i = 0; i < st.num_agents; i++) {
    const arr = trails[i];
    const last = arr[arr.length - 1];
    const dx = st.pos[i][0] - last[0], dy = st.pos[i][1] - last[1];
    if (dx * dx + dy * dy > 1e-5) arr.push([st.pos[i][0], st.pos[i][1]]);
  }
}

function updateUI(st, clearHistory = false) {
  state = st;
  if (selectedRobot >= st.num_agents) selectedRobot = 0;
  if (clearHistory || st.step === 0) resetTrails(st);
  else pushTrails(st);

  // Populate checkpoints dropdown
  const sel = document.getElementById("ctrlSelect");
  if (sel.options.length !== st.checkpoints.length) {
    sel.innerHTML = "";
    for (const c of st.checkpoints) {
      const opt = document.createElement("option");
      opt.value = c.id;
      opt.textContent = c.label;
      sel.appendChild(opt);
    }
  }
  sel.value = st.controller_id;

  // Badges
  const bSafe = document.getElementById("badgeSafe");
  bSafe.textContent = st.any_collision ? (st.obs_collision ? "Safety: OBSTACLE COLLISION!" : "Safety: ROBOT COLLISION!") : "Safety: OK";
  bSafe.className = "badge " + (st.any_collision ? "bad" : "ok");

  const bLos = document.getElementById("badgeLos");
  bLos.textContent = st.los_connected ? "Global LoS: CONNECTED" : "Global LoS: DISCONNECTED!";
  bLos.className = "badge " + (st.los_connected ? "ok" : "bad");

  const bTree = document.getElementById("badgeTree");
  bTree.textContent = st.tree_preserved ? "Tree T*: PRESERVED" : "Tree T*: LINK VIOLATED";
  bTree.className = "badge " + (st.tree_preserved ? "ok" : "bad");

  const reachCnt = st.at_goal.filter(Boolean).length;
  const bGoal = document.getElementById("badgeGoal");
  bGoal.textContent = `At Goal: ${reachCnt} / ${st.num_agents}`;
  bGoal.className = "badge " + (st.all_at_goal ? "ok" : "neutral");

  document.getElementById("badgeStep").textContent = `Step: ${st.step} (${st.time_s.toFixed(2)} s)`;

  // Metrics
  document.getElementById("mTaskCost").textContent = st.cum_task_cost.toFixed(2);
  document.getElementById("mLosCost").textContent = st.cum_los_cost.toFixed(2);
  document.getElementById("mColSteps").textContent = st.collision_steps;
  document.getElementById("mColSteps").style.color = st.collision_steps > 0 ? "#c92a2a" : "#1f2937";
  document.getElementById("mLosSteps").textContent = st.los_break_steps;
  document.getElementById("mLosSteps").style.color = st.los_break_steps > 0 ? "#c92a2a" : "#1f2937";
  document.getElementById("mGoalDist").textContent = st.mean_goal_dist.toFixed(3);

  let edgeCnt = 0;
  for (let i = 0; i < st.num_agents; i++)
    for (let j = i + 1; j < st.num_agents; j++)
      if (st.tree[i][j]) edgeCnt++;
  document.getElementById("mTreeEdges").textContent = edgeCnt;

  // Robot selector pills
  const pills = document.getElementById("robotPills");
  pills.innerHTML = "";
  for (let i = 0; i < st.num_agents; i++) {
    const sp = document.createElement("span");
    sp.className = "r-pill" + (i === selectedRobot ? " sel" : "");
    sp.style.background = COLORS[i % COLORS.length];
    sp.textContent = `R${i}`;
    sp.onclick = () => { selectedRobot = i; updateUI(state, false); };
    pills.appendChild(sp);
  }

  // 4-head meters for selectedRobot
  const names = [
    "h^(1) 障碍物避碰 (LiDAR)",
    "h^(2) 机器人间避碰",
    "h^(3) 生成树通信距离 (≤ R_LoS)",
    "h^(4) 生成树视线遮挡 (≥ r_LoS)"
  ];
  const hc = document.getElementById("headsContainer");
  hc.innerHTML = "";
  const h4 = st.heads_4[selectedRobot];
  const vh4 = st.vh_4 ? st.vh_4[selectedRobot] : [null, null, null, null];
  for (let m = 0; m < 4; m++) {
    const hv = h4[m];
    const vv = vh4[m];
    const pct = Math.min(100, Math.max(0, (hv + 1.0) / 2.0 * 100));
    const col = hv > 0.0 ? "#c92a2a" : (hv > -0.12 ? "#e67700" : "#2b8a3e");
    const vhTxt = (vv === null || vv === undefined) ? "n/a" : vv.toFixed(3);
    const div = document.createElement("div");
    div.className = "head-row";
    div.innerHTML = `
      <div class="head-label">
        <span>${names[m]}</span>
        <span style="font-weight:700;color:${col};">h=${hv.toFixed(3)} | V^h=${vhTxt}</span>
      </div>
      <div class="bar-track">
        <div class="bar-zero"></div>
        <div class="bar-fill" style="width:${pct}%;background:${col};"></div>
      </div>`;
    hc.appendChild(div);
  }

  draw();
}

function drawStar(cx, cy, spikes, outerR, innerR, fillStyle) {
  let rot = Math.PI / 2 * 3;
  let step = Math.PI / spikes;
  ctx.beginPath();
  ctx.moveTo(cx, cy - outerR);
  for (let i = 0; i < spikes; i++) {
    ctx.lineTo(cx + Math.cos(rot) * outerR, cy + Math.sin(rot) * outerR);
    rot += step;
    ctx.lineTo(cx + Math.cos(rot) * innerR, cy + Math.sin(rot) * innerR);
    rot += step;
  }
  ctx.closePath();
  ctx.fillStyle = fillStyle;
  ctx.fill();
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = "#111827";
  ctx.stroke();
}

function draw() {
  if (!state) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const L = state.area_size;

  // Grid & Arena boundary
  const [x0, y0] = worldToCanvas(0, L);
  const [x1, y1] = worldToCanvas(L, 0);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(x0, y0, x1 - x0, y1 - y0);

  ctx.strokeStyle = "#eef2f6";
  ctx.lineWidth = 1;
  const stepGrid = L <= 2.5 ? 0.25 : 0.5;
  for (let g = stepGrid; g < L - 1e-4; g += stepGrid) {
    const [gx] = worldToCanvas(g, 0);
    const [, gy] = worldToCanvas(0, g);
    ctx.beginPath(); ctx.moveTo(gx, y0); ctx.lineTo(gx, y1); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x0, gy); ctx.lineTo(x1, gy); ctx.stroke();
  }
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 2.5;
  ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

  // Selected robot R_s and R_LoS circles
  if (document.getElementById("showRadii").checked && selectedRobot < state.num_agents) {
    const [rx, ry] = worldToCanvas(state.pos[selectedRobot][0], state.pos[selectedRobot][1]);
    ctx.save();
    ctx.beginPath();
    ctx.arc(rx, ry, mToPx(state.cfg.r_sense), 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(100, 116, 139, 0.35)";
    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1.3;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(rx, ry, mToPx(state.cfg.r_los_max), 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(27, 158, 119, 0.45)";
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.restore();
  }

  // Obstacles: Circles
  for (const c of state.circles) {
    const [cx, cy] = worldToCanvas(c.x, c.y);
    ctx.beginPath();
    ctx.arc(cx, cy, mToPx(c.r), 0, Math.PI * 2);
    ctx.fillStyle = "#525866";
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#272a30";
    ctx.stroke();
  }

  // Obstacles: Rotated Rectangles (dark-red style)
  for (const r of state.rects) {
    const [cx, cy] = worldToCanvas(r.x, r.y);
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-r.theta);
    const pw = mToPx(r.w), ph = mToPx(r.h);
    ctx.fillStyle = "#8b1e1e";
    ctx.strokeStyle = "#4a0e0e";
    ctx.lineWidth = 1.5;
    ctx.fillRect(-pw / 2, -ph / 2, pw, ph);
    ctx.strokeRect(-pw / 2, -ph / 2, pw, ph);
    ctx.restore();
  }

  // Interactive preview while drawing a new obstacle
  if (dragInfo && (dragInfo.mode === "new_rect" || dragInfo.mode === "new_circle")) {
    ctx.save();
    ctx.strokeStyle = "#1971c2";
    ctx.fillStyle = "rgba(25, 113, 194, 0.18)";
    ctx.lineWidth = 1.8;
    if (dragInfo.mode === "new_circle") {
      const [cx, cy] = worldToCanvas(dragInfo.x0, dragInfo.y0);
      const rad = Math.hypot(dragInfo.x1 - dragInfo.x0, dragInfo.y1 - dragInfo.y0);
      ctx.beginPath(); ctx.arc(cx, cy, mToPx(rad), 0, Math.PI * 2);
      ctx.fill(); ctx.stroke();
    } else {
      const mx = 0.5 * (dragInfo.x0 + dragInfo.x1), my = 0.5 * (dragInfo.y0 + dragInfo.y1);
      const dx = dragInfo.x1 - dragInfo.x0, dy = dragInfo.y1 - dragInfo.y0;
      const len = Math.max(0.04, Math.hypot(dx, dy));
      const th = Math.atan2(dy, dx);
      const [cx, cy] = worldToCanvas(mx, my);
      ctx.translate(cx, cy);
      ctx.rotate(-th);
      ctx.fillRect(-mToPx(len) / 2, -mToPx(0.08) / 2, mToPx(len), mToPx(0.08));
      ctx.strokeRect(-mToPx(len) / 2, -mToPx(0.08) / 2, mToPx(len), mToPx(0.08));
    }
    ctx.restore();
  }

  // Selected robot LiDAR beams
  if (document.getElementById("showLidar").checked && selectedRobot < state.num_agents) {
    const p = state.pos[selectedRobot];
    const [px, py] = worldToCanvas(p[0], p[1]);
    const rays = state.lidar_rel[selectedRobot];
    const hits = state.lidar_hit[selectedRobot];
    for (let b = 0; b < rays.length; b++) {
      const [hx, hy] = worldToCanvas(p[0] + rays[b][0], p[1] + rays[b][1]);
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(hx, hy);
      ctx.strokeStyle = hits[b] ? "rgba(230, 119, 0, 0.35)" : "rgba(148, 163, 184, 0.18)";
      ctx.lineWidth = 1.0;
      ctx.stroke();
      if (hits[b]) {
        ctx.beginPath();
        ctx.arc(hx, hy, 2.3, 0, Math.PI * 2);
        ctx.fillStyle = "#e67700";
        ctx.fill();
      }
    }
  }

  // Trails
  if (document.getElementById("showTrails").checked) {
    for (let i = 0; i < state.num_agents; i++) {
      const tr = trails[i] || [];
      if (tr.length < 2) continue;
      ctx.beginPath();
      for (let k = 0; k < tr.length; k++) {
        const [tx, ty] = worldToCanvas(tr[k][0], tr[k][1]);
        if (k === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
      }
      ctx.strokeStyle = COLORS[i % COLORS.length];
      ctx.globalAlpha = 0.55;
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.globalAlpha = 1.0;
    }
  }

  // Non-tree G_LoS edges
  if (document.getElementById("showAllLos").checked) {
    for (let i = 0; i < state.num_agents; i++) {
      for (let j = i + 1; j < state.num_agents; j++) {
        if (!state.tree[i][j] && state.e_los[i][j]) {
          const [xA, yA] = worldToCanvas(state.pos[i][0], state.pos[i][1]);
          const [xB, yB] = worldToCanvas(state.pos[j][0], state.pos[j][1]);
          ctx.beginPath(); ctx.moveTo(xA, yA); ctx.lineTo(xB, yB);
          ctx.strokeStyle = "rgba(14, 165, 233, 0.28)";
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
      }
    }
  }

  // Designated Spanning Tree T_* edges
  if (document.getElementById("showTree").checked) {
    for (let i = 0; i < state.num_agents; i++) {
      for (let j = i + 1; j < state.num_agents; j++) {
        if (!state.tree[i][j]) continue;
        const pA = state.pos[i], pB = state.pos[j];
        const dist = Math.hypot(pA[0] - pB[0], pA[1] - pB[1]);
        const ok = state.e_los[i][j];
        const warn = ok && (dist > state.cfg.r_des);
        const [xA, yA] = worldToCanvas(pA[0], pA[1]);
        const [xB, yB] = worldToCanvas(pB[0], pB[1]);
        ctx.save();
        ctx.beginPath(); ctx.moveTo(xA, yA); ctx.lineTo(xB, yB);
        ctx.strokeStyle = !ok ? "#e03131" : (warn ? "#f08c00" : "#1b9e77");
        ctx.lineWidth = !ok ? 3.0 : 2.5;
        if (!ok) ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  // Goals ★
  for (let i = 0; i < state.num_agents; i++) {
    const col = COLORS[i % COLORS.length];
    const [gx, gy] = worldToCanvas(state.goal[i][0], state.goal[i][1]);
    ctx.beginPath();
    ctx.arc(gx, gy, mToPx(state.cfg.goal_radius), 0, Math.PI * 2);
    ctx.fillStyle = col + "18";
    ctx.fill();
    drawStar(gx, gy, 5, 9, 4.2, col);
  }

  // Robots ●
  for (let i = 0; i < state.num_agents; i++) {
    const col = COLORS[i % COLORS.length];
    const [px, py] = worldToCanvas(state.pos[i][0], state.pos[i][1]);
    const rPx = Math.max(6, mToPx(state.cfg.car_radius));

    if (i === selectedRobot || i === treeFirstRobot) {
      ctx.beginPath();
      ctx.arc(px, py, rPx + 4, 0, Math.PI * 2);
      ctx.strokeStyle = i === treeFirstRobot ? "#1971c2" : "#111827";
      ctx.lineWidth = 2.2;
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(px, py, rPx, 0, Math.PI * 2);
    ctx.fillStyle = state.agent_collision[i] ? "#fa5252" : col;
    ctx.fill();
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = "#111827";
    ctx.stroke();

    // Velocity vector
    const vx = state.vel[i][0], vy = state.vel[i][1];
    if (vx * vx + vy * vy > 1e-4) {
      const [ex, ey] = worldToCanvas(state.pos[i][0] + 0.16 * vx, state.pos[i][1] + 0.16 * vy);
      ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(ex, ey);
      ctx.strokeStyle = "#111827"; ctx.lineWidth = 1.8; ctx.stroke();
    }

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 10px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(i), px, py);
  }
}

// Tool Switching
const TOOL_HINTS = {
  goal: "当前工具：【★ 拖拽目标点】— 鼠标左键拖动任意五角星目标，支持在运行途中实时改变目的地！",
  robot: "当前工具：【● 拖拽机器人】— 鼠标左键拖动任意机器人改变位置（第 0 步时同步更新初始起点）。",
  add_rect: "当前工具：【▭ 画旋转矩形墙】— 在画布上按下左键并沿墙体走向拖拽，松开即生成对应朝向的矩形障碍！",
  add_circle: "当前工具：【◯ 画圆柱障碍】— 在圆心处按下左键向外拖拽决定半径，松开即生成圆柱障碍！",
  move_obs: "当前工具：【✥ 移动/滚轮转障碍】— 左键拖拽任意障碍移动；鼠标悬停在矩形障碍上滚动滚轮可旋转角度！",
  del_obs: "当前工具：【✕ 删除障碍】— 左键点击任意圆柱或矩形障碍即可将其删除。",
  tree: "当前工具：【🔗 编辑生成树边 T*】— 依次点击两台机器人，手动连接或断开它们之间的指定视线树边。"
};

function setTool(t) {
  currentTool = t;
  treeFirstRobot = null;
  for (const id of ["goal", "robot", "add_rect", "add_circle", "move_obs", "del_obs", "tree"]) {
    const el = document.getElementById("tool_" + id);
    if (el) el.className = (id === t) ? "active-tool" : "";
  }
  document.getElementById("toolHint").textContent = TOOL_HINTS[t] || "";
  draw();
}

function hitTestRobot(wx, wy, tol = 0.08) {
  let best = -1, bestD = tol;
  for (let i = 0; i < state.num_agents; i++) {
    const d = Math.hypot(state.pos[i][0] - wx, state.pos[i][1] - wy);
    if (d < bestD) { bestD = d; best = i; }
  }
  return best;
}
function hitTestGoal(wx, wy, tol = 0.09) {
  let best = -1, bestD = tol;
  for (let i = 0; i < state.num_agents; i++) {
    const d = Math.hypot(state.goal[i][0] - wx, state.goal[i][1] - wy);
    if (d < bestD) { bestD = d; best = i; }
  }
  return best;
}
function hitTestObstacle(wx, wy) {
  for (let i = state.rects.length - 1; i >= 0; i--) {
    const r = state.rects[i];
    const dx = wx - r.x, dy = wy - r.y;
    const c = Math.cos(r.theta), s = Math.sin(r.theta);
    const lx = dx * c + dy * s, ly = -dx * s + dy * c;
    if (Math.abs(lx) <= 0.5 * r.w + 0.02 && Math.abs(ly) <= 0.5 * r.h + 0.02)
      return {kind: "rect", index: i};
  }
  for (let i = state.circles.length - 1; i >= 0; i--) {
    const c = state.circles[i];
    if (Math.hypot(wx - c.x, wy - c.y) <= c.r + 0.02)
      return {kind: "circle", index: i};
  }
  return null;
}

canvas.addEventListener("mousedown", async (e) => {
  if (!state || e.button !== 0) return;
  const rect = canvas.getBoundingClientRect();
  const [wx, wy] = canvasToWorld(e.clientX - rect.left, e.clientY - rect.top);

  const rHit = hitTestRobot(wx, wy, 0.075);
  if (rHit >= 0 && currentTool !== "goal" && currentTool !== "tree") {
    selectedRobot = rHit;
  }

  if (currentTool === "goal") {
    const gIdx = hitTestGoal(wx, wy, 0.10);
    if (gIdx >= 0) dragInfo = {mode: "goal", index: gIdx};
    else if (rHit >= 0) { selectedRobot = rHit; updateUI(state, false); }
  } else if (currentTool === "robot") {
    if (rHit >= 0) { selectedRobot = rHit; dragInfo = {mode: "robot", index: rHit}; }
  } else if (currentTool === "add_circle") {
    dragInfo = {mode: "new_circle", x0: wx, y0: wy, x1: wx + 0.07, y1: wy};
  } else if (currentTool === "add_rect") {
    dragInfo = {mode: "new_rect", x0: wx, y0: wy, x1: wx + 0.14, y1: wy};
  } else if (currentTool === "move_obs") {
    const hit = hitTestObstacle(wx, wy);
    if (hit) dragInfo = {mode: "move_obs", kind: hit.kind, index: hit.index, ox: wx, oy: wy};
  } else if (currentTool === "del_obs") {
    const hit = hitTestObstacle(wx, wy);
    if (hit) {
      const circles = state.circles.slice();
      const rects = state.rects.slice();
      if (hit.kind === "circle") circles.splice(hit.index, 1);
      else rects.splice(hit.index, 1);
      const st = await apiPost("/api/edit", {type: "set_obstacles", circles, rects});
      updateUI(st, false);
    }
  } else if (currentTool === "tree") {
    if (rHit >= 0) {
      if (treeFirstRobot === null) {
        treeFirstRobot = rHit;
        draw();
      } else if (treeFirstRobot !== rHit) {
        const st = await apiPost("/api/edit", {type: "toggle_tree_edge", i: treeFirstRobot, j: rHit});
        treeFirstRobot = null;
        updateUI(st, false);
      } else {
        treeFirstRobot = null;
        draw();
      }
    }
  }
});

canvas.addEventListener("mousemove", async (e) => {
  if (!dragInfo || !state) return;
  const rect = canvas.getBoundingClientRect();
  const [wx, wy] = canvasToWorld(e.clientX - rect.left, e.clientY - rect.top);

  if (dragInfo.mode === "new_circle" || dragInfo.mode === "new_rect") {
    dragInfo.x1 = wx; dragInfo.y1 = wy;
    draw();
  } else if (dragInfo.mode === "goal") {
    if (busy) return;
    busy = true;
    const st = await apiPost("/api/edit", {type: "move_goal", index: dragInfo.index, x: wx, y: wy});
    busy = false;
    updateUI(st, false);
  } else if (dragInfo.mode === "robot") {
    if (busy) return;
    busy = true;
    const st = await apiPost("/api/edit", {type: "move_robot", index: dragInfo.index, x: wx, y: wy});
    busy = false;
    updateUI(st, false);
  } else if (dragInfo.mode === "move_obs") {
    const dx = wx - dragInfo.ox, dy = wy - dragInfo.oy;
    dragInfo.ox = wx; dragInfo.oy = wy;
    const circles = state.circles.map(c => ({...c}));
    const rects = state.rects.map(r => ({...r}));
    if (dragInfo.kind === "circle") {
      circles[dragInfo.index].x += dx; circles[dragInfo.index].y += dy;
    } else {
      rects[dragInfo.index].x += dx; rects[dragInfo.index].y += dy;
    }
    if (!busy) {
      busy = true;
      const st = await apiPost("/api/edit", {type: "set_obstacles", circles, rects});
      busy = false;
      updateUI(st, false);
    }
  }
});

window.addEventListener("mouseup", async () => {
  if (!dragInfo || !state) return;
  const info = dragInfo;
  dragInfo = null;
  if (info.mode === "new_circle") {
    const rad = Math.max(0.035, Math.min(0.45, Math.hypot(info.x1 - info.x0, info.y1 - info.y0)));
    const circles = state.circles.concat([{x: info.x0, y: info.y0, r: rad}]);
    const st = await apiPost("/api/edit", {type: "set_obstacles", circles, rects: state.rects});
    updateUI(st, false);
  } else if (info.mode === "new_rect") {
    const dx = info.x1 - info.x0, dy = info.y1 - info.y0;
    const len = Math.max(0.06, Math.hypot(dx, dy));
    const th = Math.atan2(dy, dx);
    const rects = state.rects.concat([{
      x: 0.5 * (info.x0 + info.x1),
      y: 0.5 * (info.y0 + info.y1),
      w: len, h: 0.08, theta: th
    }]);
    const st = await apiPost("/api/edit", {type: "set_obstacles", circles: state.circles, rects});
    updateUI(st, false);
  }
});

canvas.addEventListener("wheel", async (e) => {
  if (!state) return;
  const rect = canvas.getBoundingClientRect();
  const [wx, wy] = canvasToWorld(e.clientX - rect.left, e.clientY - rect.top);
  const hit = hitTestObstacle(wx, wy);
  if (hit) {
    e.preventDefault();
    const circles = state.circles.map(c => ({...c}));
    const rects = state.rects.map(r => ({...r}));
    if (hit.kind === "rect") {
      rects[hit.index].theta += (e.deltaY > 0 ? -0.12 : 0.12);
    } else {
      circles[hit.index].r = Math.max(0.03, Math.min(0.45, circles[hit.index].r + (e.deltaY > 0 ? -0.01 : 0.01)));
    }
    const st = await apiPost("/api/edit", {type: "set_obstacles", circles, rects});
    updateUI(st, false);
  }
}, {passive: false});

// Controls
async function onControllerChange() {
  const id = document.getElementById("ctrlSelect").value;
  const st = await apiPost("/api/edit", {type: "set_controller", controller_id: id});
  updateUI(st, false);
}

async function loadPreset(randomSeed) {
  setPlaying(false);
  if (randomSeed) {
    document.getElementById("seedInput").value = Math.floor(1000 + Math.random() * 90000);
  }
  const preset = document.getElementById("presetSelect").value;
  const n = parseInt(document.getElementById("numAgentsInput").value || "4", 10);
  const L = parseFloat(document.getElementById("areaInput").value || "2.0");
  const seed = parseInt(document.getElementById("seedInput").value || "2026", 10);
  document.getElementById("toast").textContent = "正在加载场景 (首次切换机器人数量 N 需约 2~5 秒编译)...";
  const st = await apiPost("/api/preset", {preset, num_agents: n, area_size: L, seed});
  document.getElementById("areaInput").value = st.area_size;
  document.getElementById("toast").textContent = "";
  updateUI(st, true);
}

async function resetToStart() {
  setPlaying(false);
  const st = await apiPost("/api/reset_start", {});
  updateUI(st, true);
}

async function recomputeTree() {
  const st = await apiPost("/api/edit", {type: "recompute_tree"});
  updateUI(st, false);
}

async function clearObstacles() {
  const st = await apiPost("/api/edit", {type: "set_obstacles", circles: [], rects: []});
  updateUI(st, false);
}

async function swapStartGoal() {
  if (!state) return;
  setPlaying(false);
  const oldPos = state.pos.map(p => [...p]);
  const oldGoal = state.goal.map(g => [...g]);
  for (let i = 0; i < state.num_agents; i++) {
    await apiPost("/api/edit", {type: "move_robot", index: i, x: oldGoal[i][0], y: oldGoal[i][1], auto_tree: false});
    await apiPost("/api/edit", {type: "move_goal", index: i, x: oldPos[i][0], y: oldPos[i][1]});
  }
  const st = await apiPost("/api/edit", {type: "recompute_tree"});
  updateUI(st, true);
}

function getKeyboardOverride() {
  if (!document.getElementById("kbOverrideChk").checked) return [-1, null];
  let ux = 0.0, uy = 0.0;
  if (keysDown["KeyA"] || keysDown["ArrowLeft"]) ux -= 1.0;
  if (keysDown["KeyD"] || keysDown["ArrowRight"]) ux += 1.0;
  if (keysDown["KeyW"] || keysDown["ArrowUp"]) uy += 1.0;
  if (keysDown["KeyS"] || keysDown["ArrowDown"]) uy -= 1.0;
  return [selectedRobot, [ux, uy]];
}

async function stepOnce(nStepsOverride) {
  if (busy) return;
  busy = true;
  const nSteps = nStepsOverride || 1;
  const [ovRobot, ovAct] = getKeyboardOverride();
  try {
    const st = await apiPost("/api/step", {n_steps: nSteps, override_robot: ovRobot, override_action: ovAct});
    updateUI(st, false);
  } finally {
    busy = false;
  }
}

function setPlaying(p) {
  playing = p;
  const btn = document.getElementById("playBtn");
  btn.textContent = playing ? "⏸ 暂停" : "▶ 开始";
  btn.className = playing ? "primary" : "success";
}
function togglePlay() {
  setPlaying(!playing);
}

async function exportGif() {
  document.getElementById("toast").textContent = "正在渲染 GIF...";
  const res = await apiPost("/api/export_gif", {});
  if (!res.ok) {
    document.getElementById("toast").textContent = res.error;
    return;
  }
  document.getElementById("toast").innerHTML =
    `已保存: <code>${res.path}</code> — <a href="${res.download_url}" target="_blank">点击下载/预览 GIF</a>`;
}

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  keysDown[e.code] = true;
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.code === "KeyR") { e.preventDefault(); resetToStart(); }
  else if (e.code === "Period") { e.preventDefault(); stepOnce(1); }
});
window.addEventListener("keyup", (e) => { keysDown[e.code] = false; });

async function loop() {
  if (playing && !busy) {
    const mult = parseInt(document.getElementById("speedSelect").value || "2", 10);
    await stepOnce(mult);
  }
  setTimeout(loop, 35);
}

(async function init() {
  const res = await fetch("/api/state");
  const st = await res.json();
  updateUI(st, true);
  loop();
})();
</script>
</body>
</html>
"""


def make_handler(session: ManualTesterSession):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Keep terminal output clean during 30 FPS interactive stepping
            return

        def _send_json(self, obj: dict, code: int = 200):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/state":
                with session.lock:
                    snap = session.snapshot()
                self._send_json(snap)
                return

            if parsed.path.startswith("/download/"):
                fname = Path(parsed.path).name
                fpath = EXPORT_DIR / fname
                if fpath.exists() and fpath.suffix.lower() == ".gif":
                    data = fpath.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/gif")
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_error(404, "File not found")
                return

            self.send_error(404, "Not found")

        def do_POST(self):
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            with session.lock:
                if parsed.path == "/api/step":
                    out = session.step(
                        n_steps=int(body.get("n_steps", 1)),
                        override_robot=int(body.get("override_robot", -1)),
                        override_action=body.get("override_action"),
                    )
                elif parsed.path == "/api/reset_start":
                    out = session.reset_to_start(recompute_tree=bool(body.get("recompute_tree", False)))
                elif parsed.path == "/api/preset":
                    out = session.load_preset(
                        preset=str(body.get("preset", "RandomClutter")),
                        num_agents=int(body.get("num_agents", 4)),
                        seed=int(body.get("seed", 2026)),
                        area_size=float(body["area_size"]) if body.get("area_size") is not None else None,
                    )
                elif parsed.path == "/api/edit":
                    out = session.apply_edit(body)
                elif parsed.path == "/api/export_gif":
                    out = session.export_gif()
                else:
                    self._send_json(dict(error="unknown endpoint"), code=404)
                    return
            self._send_json(out)

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not auto-open browser window")
    p.add_argument("--self-test", action="store_true", help="run automated backend API check and exit")
    args = p.parse_args()

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

    print("[1/2] 正在初始化 LOS-DGPPO 交互式仿真内核并预热 JAX JIT (约 10~15 秒)...", flush=True)
    session = ManualTesterSession()
    # Warm up step JIT once so browser interaction is instant (< 2 ms/step)
    session.step(n_steps=1)
    session.reset_to_start()

    if args.self_test:
        for preset in ("RandomClutter", "DenseScattered", "NarrowDoorway", "LCorridor", "Empty"):
            snap = session.load_preset(preset, num_agents=4, seed=2026)
            assert len(snap["pos"]) == 4
        session.apply_edit(dict(type="set_obstacles", circles=[dict(x=1.0, y=1.0, r=0.1)], rects=[dict(x=0.8, y=1.1, w=0.3, h=0.08, theta=0.4)]))
        t0 = time.perf_counter()
        snap = session.step(n_steps=5)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        gif_res = session.export_gif()
        assert gif_res["ok"], gif_res
        print(f"[PASS] self-test complete |warm step={dt_ms:.2f} ms | step={snap['step']} | gif={gif_res['path']}", flush=True)
        return

    server = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    url = f"http://{args.host}:{args.port}"
    print("=" * 64, flush=True)
    print("  [2/2] LOS-DGPPO 交互式手动测试器已启动!", flush=True)
    print(f"  请在浏览器打开:  {url}", flush=True)
    print("  按 Ctrl+C 可随时停止测试服务。", flush=True)
    print("=" * 64, flush=True)

    if not args.no_browser and os.environ.get("DISPLAY"):
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已关闭手动测试器。", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
