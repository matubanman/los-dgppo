#!/usr/bin/env python3
"""Automated Headless ROS/Gazebo System-Level Comparison Runner & Visualizer.

Launches isolated ROS Noetic + headless Gazebo (gzserver) sessions on dedicated ports,
runs Bai et al. (2026, PVR + Topo-Opt MST) and Zero-Shot LOS-DGPPO back-to-back on the
exact same live Gazebo 2-D laser scan & obstacle worlds under both 1st-order kinematic
and 2nd-order bounded-acceleration regimes, computes unified physical metrics, and
renders side-by-side trajectory comparison figures.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import yaml

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from world_geometry import (
    evaluate_gazebo_trajectory,
    load_gazebo_world_primitives,
    segment_obstacle_clearance,
)


ROBOT_COLORS = ["#e63946", "#2a9d8f", "#264653", "#8338ec"]


def build_ros_bash_cmd(bai_stack_dir: Path, ros_port: int, gz_port: int, inner_cmd: str) -> str:
    env_sh = bai_stack_dir / "deploy" / "env.sh"
    return (
        f"source '{env_sh}' >/dev/null && "
        f"export ROS_MASTER_URI='http://127.0.0.1:{ros_port}' && "
        f"export GAZEBO_MASTER_URI='http://127.0.0.1:{gz_port}' && "
        f"export JAX_PLATFORMS=cpu && "
        f"unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY && "
        f"{inner_cmd}"
    )


def wait_for_gazebo_topics(bai_stack_dir: Path, ros_port: int, gz_port: int, timeout_s: float = 55.0) -> None:
    check_py = (
        "python3 -c \""
        "import rospy; "
        "from gazebo_msgs.msg import ModelStates; "
        "from nav_msgs.msg import Odometry; "
        "from std_msgs.msg import Float32MultiArray; "
        "rospy.init_node('wait_ready', anonymous=True); "
        "ms = rospy.wait_for_message('/gazebo/model_states', ModelStates, timeout=30.0); "
        "assert 'robot_4' in ms.name, ms.name; "
        "rospy.wait_for_message('/robot_1/state_estimation', Odometry, timeout=25.0); "
        "rospy.wait_for_message('/robot_4/state_estimation', Odometry, timeout=25.0); "
        "rospy.wait_for_message('/robot_1/vertices_convexhull', Float32MultiArray, timeout=20.0); "
        "rospy.wait_for_message('/robot_4/vertices_convexhull', Float32MultiArray, timeout=20.0); "
        "print('GAZEBO_AND_PERCEPTION_READY')\""
    )
    t0 = time.time()
    last_err = ""
    while time.time() - t0 < timeout_s:
        res = subprocess.run(
            ["bash", "-lc", build_ros_bash_cmd(bai_stack_dir, ros_port, gz_port, check_py)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and "GAZEBO_AND_PERCEPTION_READY" in res.stdout:
            return
        last_err = (res.stderr or res.stdout)[-400:]
        time.sleep(1.0)
    raise RuntimeError(f"Gazebo world failed to become ready within {timeout_s}s: {last_err}")


def draw_obstacles(ax, boxes: np.ndarray, cyls: np.ndarray):
    for cx, cy, r in cyls:
        circ = mpatches.Circle(
            (cx, cy), r, facecolor="#6c757d", edgecolor="#343a40", linewidth=1.0, alpha=0.82, zorder=2
        )
        ax.add_patch(circ)
    for cx, cy, sx, sy, yaw in boxes:
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = -0.5 * sx, -0.5 * sy
        corner_x = cx + c * dx - s * dy
        corner_y = cy + s * dx + c * dy
        rect = mpatches.Rectangle(
            (corner_x, corner_y),
            sx,
            sy,
            angle=math.degrees(yaw),
            facecolor="#6c757d",
            edgecolor="#343a40",
            linewidth=1.0,
            alpha=0.82,
            zorder=2,
        )
        ax.add_patch(rect)


def render_task_comparison(
    task_name: str,
    task_cfg: dict,
    runs_by_key: dict,
    metrics_by_key: dict,
    boxes: np.ndarray,
    cyls: np.ndarray,
    out_png: Path,
    comm_range_m: float = 5.28,
):
    modes = [
        ("bai_2026_native", "first_order", "Bai et al. (2026) [Full 4xFAR + 1st-Order, R=30m]"),
        ("bai_2026_native", "second_order", "Bai et al. (2026) [Full 4xFAR + 2nd-Order, R=30m]"),
        ("los_dgppo", "second_order", f"LoS-DGPPO (Ours, Zero-Shot, No-FAR) [2nd-Order, R={comm_range_m:.2f}m]"),
        ("bai_2026_matched", "second_order", f"Bai et al. (2026) [Full 4xFAR, R={comm_range_m:.2f}m]"),
    ]
    present = [(c, d, lbl) for (c, d, lbl) in modes if (c, d) in runs_by_key]
    if not present:
        return

    ncols = len(present)
    fig, axes = plt.subplots(1, ncols, figsize=(4.6 * ncols, 5.2), squeeze=False)

    all_pts = []
    for r in task_cfg["robots"]:
        all_pts.append(r["start"][:2])
        if r.get("target"):
            all_pts.append(r["target"][:2])
    for (c, d, _) in present:
        pos = np.asarray(runs_by_key[(c, d)]["positions"], dtype=np.float64)
        all_pts.extend(pos.reshape(-1, 2).tolist())
    pts_arr = np.asarray(all_pts, dtype=np.float64)
    pad = 2.6
    xmin, xmax = float(np.min(pts_arr[:, 0])) - pad, float(np.max(pts_arr[:, 0])) + pad
    ymin, ymax = float(np.min(pts_arr[:, 1])) - pad, float(np.max(pts_arr[:, 1])) + pad

    for idx, (c, d, lbl) in enumerate(present):
        ax = axes[0, idx]
        payload = runs_by_key[(c, d)]
        met = metrics_by_key[(c, d)]
        pos = np.asarray(payload["positions"], dtype=np.float64)
        k_end = int(met["steps_to_completion"])
        pos_vis = pos[:k_end]

        draw_obstacles(ax, boxes, cyls)

        # Draw trajectories, start disks, final positions, and goals
        for r in range(pos_vis.shape[1]):
            col = ROBOT_COLORS[r % len(ROBOT_COLORS)]
            ax.plot(pos_vis[:, r, 0], pos_vis[:, r, 1], color=col, linewidth=2.0, alpha=0.92, zorder=4)
            ax.scatter(
                pos_vis[0, r, 0], pos_vis[0, r, 1], color=col, marker="o", s=45, edgecolors="white", linewidths=0.8, zorder=5
            )
            ax.scatter(
                pos_vis[-1, r, 0], pos_vis[-1, r, 1], color=col, marker="s", s=52, edgecolors="black", linewidths=0.8, zorder=6
            )
            if r in met.get("colliding_robots", []) and met.get("first_col_pos") is not None:
                cxy = met["first_col_pos"][r]
                ax.scatter(
                    cxy[0], cxy[1], color="#d00000", marker="X", s=115, edgecolors="white", linewidths=0.9, zorder=8
                )
            if payload["has_goal"][r]:
                gx, gy = payload["goals"][r][:2]
                g_circ = mpatches.Circle(
                    (gx, gy), payload["goal_tol"], facecolor="none", edgecolor=col, linestyle="--", linewidth=1.1, alpha=0.65, zorder=3
                )
                ax.add_patch(g_circ)
                ax.scatter(gx, gy, color=col, marker="*", s=110, edgecolors="black", linewidths=0.5, zorder=5)

        # Draw final visible LoS links at completion/end frame under matched comm_range_m
        p_last = pos_vis[-1]
        tree_mat = np.asarray(payload["tree"], dtype=bool) if payload.get("tree") is not None else None
        link_limit = 30.0 if c == "bai_2026_native" else comm_range_m
        for i in range(p_last.shape[0]):
            for j in range(i + 1, p_last.shape[0]):
                if tree_mat is not None and not tree_mat[i, j]:
                    continue
                dist_ij = float(np.linalg.norm(p_last[i] - p_last[j]))
                if dist_ij <= link_limit and segment_obstacle_clearance(p_last[i], p_last[j], boxes, cyls) >= 0.05:
                    ax.plot(
                        [p_last[i, 0], p_last[j, 0]],
                        [p_last[i, 1], p_last[j, 1]],
                        color="#1d3557",
                        linestyle="-" if tree_mat is not None else ":",
                        linewidth=1.5 if tree_mat is not None else 1.1,
                        alpha=0.72 if tree_mat is not None else 0.55,
                        zorder=3,
                    )

        is_succ = met["safe_los_native_success"] if c == "bai_2026_native" else met["safe_los_success"]
        los_pct_disp = met["los_native_step_pct"] if c == "bai_2026_native" else met["los_step_pct"]
        far_ms = float(payload.get("far_mean_runtime_ms", 0.0))
        tot_ms = met["mean_control_ms"] + far_ms
        badge = "SUCCESS" if is_succ else ("COLLISION" if not met["collision_free"] else "FAIL")
        badge_col = "#1b7f3b" if is_succ else "#c1121f"
        subtitle = (
            f"[{badge}] Reach={met['robots_ever_reached']}/{met['n_targeted_robots']} | "
            f"Safe={'YES' if met['collision_free'] else 'NO'} | LoS={los_pct_disp:.0f}% (5.3m:{met['los_step_pct']:.0f}%)\n"
            f"T={met['reach_time_s']:.1f}s | MinClr={met['min_obs_clearance_m']:+.2f}m | "
            f"Time/Step={tot_ms:.1f}ms | Comm={met['comm_bytes_per_robot_step']:.0f}B"
        )
        ax.set_title(f"{lbl}\n{subtitle}", fontsize=9.1, fontweight="bold", color=badge_col if not is_succ else "#111111")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.28)
        ax.set_xlabel("x (m)")
        if idx == 0:
            ax.set_ylabel("y (m)")

    fig.suptitle(f"ROS/Gazebo System-Level Comparison — {task_cfg['title']}", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bai-stack-dir",
        type=str,
        default=os.environ.get("BAI_STACK_DIR", str(REPO_ROOT.parent / "los")),
        help="Path containing LoS_constrained_navigation/, realm_navigation_stack/, and deploy/",
    )
    parser.add_argument(
        "--jax-python",
        type=str,
        default=sys.executable,
        help="Python interpreter with JAX/Flax installed for LOS-DGPPO CPU worker",
    )
    parser.add_argument(
        "--task-yaml",
        type=str,
        default=str(BENCH_DIR / "tasks_tii_aligned.yaml"),
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=str(REPO_ROOT / "runs" / "RandomClutter" / "los_dgppo_n4_s0"),
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["clutter_belt", "corner_90deg", "clutter_larger_corridor", "larger_garage_bay", "map4_baffle"],
    )
    parser.add_argument(
        "--dynamics",
        nargs="+",
        default=["second_order"],
    )
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=["bai_2026_native", "bai_2026_matched", "los_dgppo"],
    )
    parser.add_argument(
        "--reuse-controllers",
        nargs="*",
        default=[],
        help="Controllers whose existing trajectory JSONs should be reused if already recorded",
    )
    parser.add_argument("--scale", type=float, default=12.0)
    parser.add_argument("--v-max", type=float, default=1.5)
    parser.add_argument("--a-max", type=float, default=3.5)
    parser.add_argument("--goal-tol", type=float, default=1.2)
    parser.add_argument("--terminate-on-collision", action="store_true", default=False)
    parser.add_argument("--ros-port", type=int, default=11321)
    parser.add_argument("--gazebo-port", type=int, default=11365)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "results" / "ros_gazebo_full_stack"),
    )
    args = parser.parse_args()
    if not Path("/opt/ros/noetic/setup.bash").exists():
        raise RuntimeError("/opt/ros/noetic/setup.bash is not accessible in current environment")

    bai_stack_dir = Path(args.bai_stack_dir).resolve()
    bai_scripts_dir = (
        bai_stack_dir
        / "LoS_constrained_navigation"
        / "catkin_ws_connectivity"
        / "src"
        / "connectivity_exploration"
        / "scripts"
    )
    worlds_dir = bai_stack_dir / "realm_navigation_stack" / "src" / "p2os_urdf" / "world"
    launch_file = BENCH_DIR / "launch" / "bench_world_full.launch"
    task_yaml = Path(args.task_yaml).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    task_db = yaml.safe_load(task_yaml.read_text())["tasks"]
    tasks_by_world = defaultdict(list)
    for tname in args.tasks:
        tasks_by_world[task_db[tname]["world_name"]].append(tname)

    all_summary_rows = []
    runs_store = defaultdict(dict)
    metrics_store = defaultdict(dict)

    run_specs = [
        ("bai_2026_native", "first_order", True),
        ("bai_2026_native", "second_order", True),
        ("los_dgppo", "second_order", False),
    ]

    for w_idx, (world_name, world_tasks) in enumerate(tasks_by_world.items()):
        all_cached = all(
            (ctrl in args.reuse_controllers)
            and (out_dir / "trajectories" / f"{tname}__{ctrl}__{dyn}.json").exists()
            for tname in world_tasks
            for (ctrl, dyn, _) in run_specs
        )
        sim_proc = None
        sim_log = None
        ros_port = args.ros_port + w_idx * 10
        gz_port = args.gazebo_port + w_idx * 10
        if not all_cached:
            for attempt in range(3):
                ros_port = args.ros_port + w_idx * 10 + attempt * 2
                gz_port = args.gazebo_port + w_idx * 10 + attempt * 2
                print(
                    f"\n=== Launching Headless ROS/Gazebo World: {world_name}.world "
                    f"(attempt {attempt + 1}/3, ROS:{ros_port}, GZ:{gz_port}) ==="
                )
                sim_log = open(out_dir / f"sim_{world_name}.log", "w")
                launch_cmd = f"exec roslaunch '{launch_file}' world_name:={world_name} gazebo_gui:=false"
                sim_proc = subprocess.Popen(
                    ["bash", "-lc", build_ros_bash_cmd(bai_stack_dir, ros_port, gz_port, launch_cmd)],
                    stdout=sim_log,
                    stderr=subprocess.STDOUT,
                    preexec_fn=os.setsid,
                )
                try:
                    wait_for_gazebo_topics(bai_stack_dir, ros_port, gz_port, timeout_s=55.0)
                    break
                except Exception as exc:
                    print(f"  [WARN] Gazebo startup attempt {attempt + 1} failed ({exc}); retrying...")
                    try:
                        os.killpg(os.getpgid(sim_proc.pid), signal.SIGTERM)
                        sim_proc.wait(timeout=5.0)
                    except Exception:
                        try:
                            os.killpg(os.getpgid(sim_proc.pid), signal.SIGKILL)
                        except Exception:
                            pass
                    sim_log.close()
                    sim_proc = None
                    time.sleep(2.0)
            if sim_proc is None:
                raise RuntimeError(f"Failed to start Gazebo world {world_name} after 3 attempts")

        try:
            if not all_cached:
                print(f"[OK] {world_name}.world + 4x Pioneer3AT + 3D Velodyne + 4x FAR Planner + 2D Hokuyo + C++ PVR online!")
            boxes, cyls = load_gazebo_world_primitives(worlds_dir / f"{world_name}.world")

            for tname in world_tasks:
                tcfg = task_db[tname]
                for ctrl, dyn, use_far in run_specs:
                    if True:
                        traj_json = out_dir / "trajectories" / f"{tname}__{ctrl}__{dyn}.json"
                        if ctrl in args.reuse_controllers and traj_json.exists():
                            print(f"  -> Reusing recorded {tname} | {ctrl} | {dyn}")
                        else:
                            world_sdf = worlds_dir / f"{world_name}.world"
                            col_flag = "--terminate-on-collision " if args.terminate_on_collision else ""
                            far_flag = "--use-far-planner " if use_far else ""
                            ctrl_cmd = (
                                f"python3 '{BENCH_DIR / 'gazebo_bench_controller.py'}' "
                                f"--controller {ctrl} "
                                f"--dynamics {dyn} "
                                f"--task-yaml '{task_yaml}' "
                                f"--task-name {tname} "
                                f"--world-sdf '{world_sdf}' "
                                f"--bai-scripts-dir '{bai_scripts_dir}' "
                                f"--jax-python '{args.jax_python}' "
                                f"--run-dir '{args.run_dir}' "
                                f"--scale {args.scale} "
                                f"--v-max {args.v_max} "
                                f"--a-max {args.a_max} "
                                f"--goal-tol {args.goal_tol} "
                                f"{far_flag}"
                                f"{col_flag}"
                                f"--out-json '{traj_json}'"
                            )
                            print(f"  -> Running {tname} | {ctrl} | {dyn} (FAR={use_far}) ...")
                            res = subprocess.run(
                                ["bash", "-lc", build_ros_bash_cmd(bai_stack_dir, ros_port, gz_port, ctrl_cmd)],
                                capture_output=True,
                                text=True,
                                timeout=320.0,
                            )
                            if res.returncode != 0:
                                print(f"  [ERROR] {tname}/{ctrl}/{dyn} failed:\n{res.stderr[-600:]}\n{res.stdout[-600:]}")
                                continue
                            for line in res.stdout.splitlines():
                                if "[BENCH DONE]" in line:
                                    print("    ", line)

                        payload = json.loads(traj_json.read_text())
                        matched_comm_m = round(0.44 * float(payload["scale"]), 3)
                        met = evaluate_gazebo_trajectory(
                            positions=np.asarray(payload["positions"], dtype=np.float64),
                            timestamps=np.asarray(payload["timestamps"], dtype=np.float64),
                            goals=payload["goals"],
                            has_goal_mask=payload["has_goal"],
                            loop_ms=payload["loop_ms"],
                            boxes=boxes,
                            cyls=cyls,
                            comm_range_m=matched_comm_m,
                            goal_tol_m=float(payload["goal_tol"]),
                            tree_adj=np.asarray(payload["tree"], dtype=bool) if payload.get("tree") is not None else None,
                            comm_bytes_per_robot_step=float(payload.get("comm_bytes_per_robot_step", 0.0)),
                        )
                        row = dict(
                            task=tname,
                            world=world_name,
                            dynamics=dyn,
                            controller=ctrl,
                            use_far_planner=bool(payload.get("use_far_planner", False)),
                            far_mean_runtime_ms=round(float(payload.get("far_mean_runtime_ms", 0.0)), 2),
                            far_wp_counts=payload.get("far_wp_counts", []),
                            stop_reason=payload["stop_reason"],
                            **met,
                        )
                        all_summary_rows.append(row)
                        runs_store[tname][(ctrl, dyn)] = payload
                        metrics_store[tname][(ctrl, dyn)] = met
                        print(
                            f"     Eval: SafeLoS_5.28m={met['safe_los_success']} (30m={met['safe_los_native_success']}) | "
                            f"Reach={met['robots_ever_reached']}/{met['n_targeted_robots']} | "
                            f"ColFree={met['collision_free']} (min_clr={met['min_obs_clearance_m']:+.2f}m) | "
                            f"LoS={met['los_step_pct']:.1f}% (30m:{met['los_native_step_pct']:.1f}%) | T={met['reach_time_s']:.1f}s | "
                            f"Loop={met['mean_control_ms']:.2f}ms | Comm={met['comm_bytes_per_robot_step']:.0f}B"
                        )

                fig_path = out_dir / f"compare_{tname}.png"
                render_task_comparison(
                    tname,
                    tcfg,
                    runs_store[tname],
                    metrics_store[tname],
                    boxes,
                    cyls,
                    fig_path,
                    comm_range_m=round(0.44 * float(args.scale), 3),
                )
                print(f"  [PLOT] Saved {fig_path}")

        finally:
            if sim_proc is not None:
                try:
                    os.killpg(os.getpgid(sim_proc.pid), signal.SIGINT)
                    sim_proc.wait(timeout=8.0)
                except Exception:
                    try:
                        os.killpg(os.getpgid(sim_proc.pid), signal.SIGKILL)
                    except Exception:
                        pass
            if sim_log is not None:
                sim_log.close()
                time.sleep(1.5)

    summary_json = out_dir / "summary_metrics.json"
    summary_json.write_text(json.dumps(all_summary_rows, indent=2))

    # Write clean Markdown summary report
    md_lines = [
        "# Complete Upstream Stack ROS/Gazebo Comparison: Bai et al. (2026, Full 4xFAR + 3D LiDAR + PVR + MST) vs. Zero-Shot LoS-DGPPO",
        "",
        "| Task (World) | System / Dynamics | Safe-LoS (30m / 5.28m) | Targets Reached | Collision-Free | Min Obs Clr (m) | LoS % (30m / 5.28m) | Time (s) | Ctrl+FAR (ms) | Comm (B/robot/step) | Stop Reason |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in all_summary_rows:
        s_m = "YES" if r["safe_los_success"] else "NO"
        s_n = "YES" if r["safe_los_native_success"] else "NO"
        cf = "YES" if r["collision_free"] else "NO"
        if r["controller"] == "los_dgppo":
            ctrl_lbl = "LoS-DGPPO (Ours, Zero-Shot, No-FAR, 2nd-Order)"
        elif r["dynamics"] == "first_order":
            ctrl_lbl = "Bai et al. (2026, Full 4xFAR + 1st-Order Native)"
        else:
            ctrl_lbl = "Bai et al. (2026, Full 4xFAR + 2nd-Order)"
        tot_ms = r["mean_control_ms"] + r.get("far_mean_runtime_ms", 0.0)
        md_lines.append(
            f"| `{r['task']}` (`{r['world']}`) | **{ctrl_lbl}** | "
            f"{s_n} / **{s_m}** | `{r['robots_ever_reached']}/{r['n_targeted_robots']}` | "
            f"`{cf}` | `{r['min_obs_clearance_m']:+.2f}` | "
            f"`{r['los_native_step_pct']:.1f}%` / `{r['los_step_pct']:.1f}%` | `{r['reach_time_s']:.1f}` | "
            f"`{tot_ms:.2f}` (`{r['mean_control_ms']:.1f}`+`{r.get('far_mean_runtime_ms', 0.0):.1f}`) | `{r['comm_bytes_per_robot_step']:.0f}` | `{r['stop_reason']}` |"
        )
    (out_dir / "summary_report.md").write_text("\n".join(md_lines) + "\n")
    print(f"\n=== All System-Level Benchmark Results Saved to {out_dir} ===")


if __name__ == "__main__":
    main()
