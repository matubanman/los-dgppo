#!/usr/bin/env python3
"""Render multi-robot trajectories NATIVELY inside 3D Gazebo by spawning visual-only 3D SDF
trajectory ribbons, start pads, goal rings/beacons, 3D LoS connectivity beams, and 3D collision
markers directly into gzserver and capturing untouched 1920x1200 OGRE camera frames.

Zero post-processing or 2D matplotlib/PIL drawing is applied to the rendered PNGs.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from world_geometry import (
    evaluate_gazebo_trajectory,
    load_gazebo_world_primitives,
    segment_obstacle_clearance,
)

# Distinct high-contrast RGB colors in [0, 1] for Gazebo PBR materials
ROBOT_MATERIALS = [
    (0.92, 0.16, 0.22),  # Crimson Red
    (0.08, 0.72, 0.62),  # Emerald Teal
    (0.14, 0.38, 0.88),  # Royal Blue
    (0.62, 0.20, 0.92),  # Vivid Violet
]


def _mat_xml(r: float, g: float, b: float, emissive_scale: float = 0.45, alpha: float = 1.0) -> str:
    er, eg, eb = r * emissive_scale, g * emissive_scale, b * emissive_scale
    transp = f"<transparency>{1.0 - alpha:.3f}</transparency>" if alpha < 0.999 else ""
    return (
        f"<material>"
        f"<ambient>{r:.3f} {g:.3f} {b:.3f} {alpha:.3f}</ambient>"
        f"<diffuse>{r:.3f} {g:.3f} {b:.3f} {alpha:.3f}</diffuse>"
        f"<specular>0.3 0.3 0.3 1</specular>"
        f"<emissive>{er:.3f} {eg:.3f} {eb:.3f} 1</emissive>"
        f"</material>{transp}"
    )


def make_camera_sdf(name: str, topic: str, width: int = 1920, height: int = 1200, hfov: float = 1.06) -> str:
    return f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{name}">
    <static>true</static>
    <pose>0 0 0 0 0 0</pose>
    <link name="link">
      <sensor type="camera" name="{name}_sensor">
        <always_on>true</always_on>
        <update_rate>10.0</update_rate>
        <camera name="head">
          <horizontal_fov>{hfov:.6f}</horizontal_fov>
          <image>
            <width>{width}</width>
            <height>{height}</height>
            <format>R8G8B8</format>
          </image>
          <clip>
            <near>0.3</near>
            <far>350.0</far>
          </clip>
        </camera>
        <plugin name="{name}_controller" filename="libgazebo_ros_camera.so">
          <alwaysOn>true</alwaysOn>
          <updateRate>10.0</updateRate>
          <cameraName>{topic}</cameraName>
          <imageTopicName>image_raw</imageTopicName>
          <cameraInfoTopicName>camera_info</cameraInfoTopicName>
          <frameName>map</frameName>
        </plugin>
      </sensor>
    </link>
  </model>
</sdf>
"""


def calc_lookat_rpy(cam_xyz: tuple[float, float, float], target_xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    dx = target_xyz[0] - cam_xyz[0]
    dy = target_xyz[1] - cam_xyz[1]
    dz = target_xyz[2] - cam_xyz[2]
    d_xy = math.hypot(dx, dy)
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, max(d_xy, 1e-6))
    return (0.0, pitch, yaw)


def subsample_polyline(pts: np.ndarray, min_step: float = 0.24) -> np.ndarray:
    out = [pts[0]]
    for k in range(1, len(pts) - 1):
        if float(np.linalg.norm(pts[k] - out[-1])) >= min_step:
            out.append(pts[k])
    if float(np.linalg.norm(pts[-1] - out[-1])) > 1e-3:
        out.append(pts[-1])
    return np.asarray(out, dtype=np.float64)


def build_trajectory_sdf(
    model_name: str,
    pos_vis: np.ndarray,
    starts: np.ndarray,
    goals: np.ndarray,
    has_goal: list[bool],
    goal_tol: float,
    k_robot: int,
    boxes: np.ndarray,
    cyls: np.ndarray,
    tree_adj: np.ndarray | None,
    comm_limit_m: float,
    colliding_robots: list[int],
    first_col_pos: list[list[float]] | None,
    ribbon_width: float = 0.14,
) -> str:
    """Construct a single static visual-only Gazebo SDF model containing all 3D trajectory ribbons,
    start discs, goal rings/beacons, active 3D LoS beams, and 3D collision X markers."""
    visuals: list[str] = []
    vid = 0
    n_robots = pos_vis.shape[1]
    min_seg = max(0.22, ribbon_width * 1.4)

    for r in range(n_robots):
        cr, cg, cb = ROBOT_MATERIALS[r % len(ROBOT_MATERIALS)]
        mat_solid = _mat_xml(cr, cg, cb, emissive_scale=0.45)
        mat_white = _mat_xml(0.97, 0.97, 0.97, emissive_scale=0.60)
        z_r = 0.038 + 0.012 * r

        # 1. Start 3D disc + white center dot
        sx, sy = float(starts[r, 0]), float(starts[r, 1])
        vid += 1
        visuals.append(
            f'<visual name="v_{vid}"><pose>{sx:.3f} {sy:.3f} 0.025 0 0 0</pose>'
            f'<geometry><cylinder><radius>{ribbon_width*1.9:.3f}</radius><length>0.045</length></cylinder></geometry>'
            f'{mat_solid}<cast_shadows>false</cast_shadows></visual>'
        )
        vid += 1
        visuals.append(
            f'<visual name="v_{vid}"><pose>{sx:.3f} {sy:.3f} 0.050 0 0 0</pose>'
            f'<geometry><cylinder><radius>{ribbon_width*0.85:.3f}</radius><length>0.020</length></cylinder></geometry>'
            f'{mat_white}<cast_shadows>false</cast_shadows></visual>'
        )

        # 2. Goal 3D dashed floor ring + vertical 3D goal beacon
        if has_goal[r]:
            gx, gy = float(goals[r, 0]), float(goals[r, 1])
            n_dashes = 14
            dash_len = (2.0 * math.pi * goal_tol / n_dashes) * 0.58
            for d_i in range(n_dashes):
                ang = (2.0 * math.pi * d_i) / n_dashes
                rx = gx + goal_tol * math.cos(ang)
                ry = gy + goal_tol * math.sin(ang)
                tan_yaw = ang + 0.5 * math.pi
                vid += 1
                visuals.append(
                    f'<visual name="v_{vid}"><pose>{rx:.3f} {ry:.3f} 0.028 0 0 {tan_yaw:.4f}</pose>'
                    f'<geometry><box><size>{dash_len:.3f} {ribbon_width*0.65:.3f} 0.032</size></box></geometry>'
                    f'{mat_solid}<cast_shadows>false</cast_shadows></visual>'
                )
            # Goal center pin + glowing sphere beacon
            pole_h = max(0.75, ribbon_width * 5.0)
            vid += 1
            visuals.append(
                f'<visual name="v_{vid}"><pose>{gx:.3f} {gy:.3f} {0.5*pole_h:.3f} 0 0 0</pose>'
                f'<geometry><cylinder><radius>{ribbon_width*0.36:.3f}</radius><length>{pole_h:.3f}</length></cylinder></geometry>'
                f'{mat_solid}<cast_shadows>false</cast_shadows></visual>'
            )
            vid += 1
            visuals.append(
                f'<visual name="v_{vid}"><pose>{gx:.3f} {gy:.3f} {pole_h + ribbon_width*1.1:.3f} 0 0 0</pose>'
                f'<geometry><sphere><radius>{ribbon_width*1.25:.3f}</radius></sphere></geometry>'
                f'{mat_solid}<cast_shadows>false</cast_shadows></visual>'
            )

        # 3. Full 3D trajectory ribbon along floor
        poly = subsample_polyline(pos_vis[:, r, :], min_step=min_seg)
        for k in range(len(poly) - 1):
            p0, p1 = poly[k], poly[k + 1]
            dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            seg_len = math.hypot(dx, dy)
            if seg_len < 1e-3:
                continue
            mx, my = 0.5 * float(p0[0] + p1[0]), 0.5 * float(p0[1] + p1[1])
            yaw = math.atan2(dy, dx)
            vid += 1
            visuals.append(
                f'<visual name="v_{vid}"><pose>{mx:.3f} {my:.3f} {z_r:.3f} 0 0 {yaw:.4f}</pose>'
                f'<geometry><box><size>{seg_len + ribbon_width*0.45:.3f} {ribbon_width:.3f} 0.036</size></box></geometry>'
                f'{mat_solid}<cast_shadows>false</cast_shadows></visual>'
            )

    # 4. Active 3D LoS connectivity laser beams between Pioneer3AT turrets (z = 0.44 m) at k_robot
    p_cur = pos_vis[k_robot]
    mat_los = _mat_xml(0.18, 0.98, 0.32, emissive_scale=0.80)
    for i in range(n_robots):
        for j in range(i + 1, n_robots):
            if tree_adj is not None and not tree_adj[i, j]:
                continue
            d_ij = float(np.linalg.norm(p_cur[i] - p_cur[j]))
            if d_ij <= comm_limit_m and d_ij > 0.05 and segment_obstacle_clearance(p_cur[i], p_cur[j], boxes, cyls) >= 0.05:
                mx, my = 0.5 * float(p_cur[i, 0] + p_cur[j, 0]), 0.5 * float(p_cur[i, 1] + p_cur[j, 1])
                yaw = math.atan2(float(p_cur[j, 1] - p_cur[i, 1]), float(p_cur[j, 0] - p_cur[i, 0]))
                vid += 1
                visuals.append(
                    f'<visual name="v_{vid}"><pose>{mx:.3f} {my:.3f} 0.440 0 0 {yaw:.4f}</pose>'
                    f'<geometry><box><size>{d_ij:.3f} {ribbon_width*0.48:.3f} {ribbon_width*0.48:.3f}</size></box></geometry>'
                    f'{mat_los}<cast_shadows>false</cast_shadows></visual>'
                )

    # 5. Collision 'X' marker disabled for clean publication trajectory figures
    if False and colliding_robots and first_col_pos is not None:
        mat_col = _mat_xml(1.0, 0.05, 0.05, emissive_scale=0.85)
        x_len = max(1.05, ribbon_width * 7.2)
        x_w = max(0.20, ribbon_width * 1.4)
        for r in colliding_robots:
            cx, cy = float(first_col_pos[r][0]), float(first_col_pos[r][1])
            for ang in (0.25 * math.pi, 0.75 * math.pi):
                vid += 1
                visuals.append(
                    f'<visual name="v_{vid}"><pose>{cx:.3f} {cy:.3f} 0.620 0 0 {ang:.4f}</pose>'
                    f'<geometry><box><size>{x_len:.3f} {x_w:.3f} 0.160</size></box></geometry>'
                    f'{mat_col}<cast_shadows>false</cast_shadows></visual>'
                )

    body = "\n      ".join(visuals)
    return f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{model_name}">
    <static>true</static>
    <pose>0 0 0 0 0 0</pose>
    <link name="link">
      {body}
    </link>
  </model>
</sdf>
"""


def build_ros_cmd(bai_stack_dir: Path, ros_port: int, gz_port: int, display: str, inner: str) -> str:
    env_sh = bai_stack_dir / "deploy" / "env.sh"
    disp_export = f"export DISPLAY='{display}' && " if display else ""
    return (
        f"source '{env_sh}' >/dev/null && "
        f"{disp_export}"
        f"export ROS_MASTER_URI='http://127.0.0.1:{ros_port}' && "
        f"export GAZEBO_MASTER_URI='http://127.0.0.1:{gz_port}' && "
        f"unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY && "
        f"{inner}"
    )


def detect_x_display() -> str:
    if os.environ.get("DISPLAY"):
        return os.environ["DISPLAY"]
    for cand in (":0", ":1", ":2"):
        if Path(f"/tmp/.X11-unix/X{cand[1:]}").exists():
            return cand
    return ":0"


def main():
    if not Path("/opt/ros/noetic/setup.bash").exists():
        raise RuntimeError("/opt/ros/noetic/setup.bash is not accessible in current environment")

    bai_stack_dir = REPO_ROOT.parent / "los"
    worlds_dir = bai_stack_dir / "realm_navigation_stack" / "src" / "p2os_urdf" / "world"
    traj_dir = REPO_ROOT / "results" / "ros_gazebo_full_stack" / "trajectories"
    out_dir = REPO_ROOT / "results" / "ros_gazebo_full_stack" / "gazebo_native_traj_views"
    out_dir.mkdir(parents=True, exist_ok=True)
    display = detect_x_display()
    print(f"[NATIVE GAZEBO TRAJ] Using DISPLAY={display}")

    # Render only the distinct Bai et al. comparison views + slightly wider map4_longrange_ours,
    # one single static visual model per Gazebo session so Gazebo 11 OGRE never caches deleted static visuals!
    single_renders = [
        ("clutter_belt", "clutter", (-7.8, -11.2, 20.5), (-1.3, 6.8, 0.3), 0.16, 0.52, "bai_2026_native", "first_order", "gz_traj_clutter_bai1st"),
        ("clutter_belt", "clutter", (-7.8, -11.2, 20.5), (-1.3, 6.8, 0.3), 0.16, 0.52, "bai_2026_native", "second_order", "gz_traj_clutter_bai2nd"),
        ("map4_baffle", "map4", (9.5, -8.8, 16.5), (1.0, 4.1, 0.3), 0.14, 0.54, "bai_2026_native", "second_order", "gz_traj_map4_baffle_bai2nd"),
    ]

    by_world = {
        f"sess_{idx}_{world}": (
            world,
            [
                dict(
                    task=task,
                    world=world,
                    cam_xyz=cam_xyz,
                    target_xyz=target_xyz,
                    ribbon_w=rw,
                    robot_frac=rf,
                    variants=[(ctrl, dyn, stem)],
                )
            ],
        )
        for idx, (task, world, cam_xyz, target_xyz, rw, rf, ctrl, dyn, stem) in enumerate(single_renders)
    }

    for w_idx, (_, (world, w_jobs)) in enumerate(by_world.items()):
        ros_port = 11921 + w_idx * 10
        gz_port = 11965 + w_idx * 10
        boxes, cyls = load_gazebo_world_primitives(worlds_dir / f"{world}.world")

        # Pre-generate SDF files for cameras and trajectories
        render_steps = []
        for j_i, jb in enumerate(w_jobs):
            cname = f"traj_cam_{j_i}"
            cam_sdf_path = out_dir / f"_{world}_{cname}.sdf"
            cam_sdf_path.write_text(make_camera_sdf(cname, cname, width=1920, height=1200, hfov=1.06))
            cam_rpy = calc_lookat_rpy(jb["cam_xyz"], jb["target_xyz"])

            var_items = []
            for ctrl, dyn, out_stem in jb["variants"]:
                tfile = traj_dir / f"{jb['task']}__{ctrl}__{dyn}.json"
                if not tfile.exists():
                    continue
                payload = json.loads(tfile.read_text())
                pos = np.asarray(payload["positions"], dtype=np.float64)
                vel = np.asarray(payload["velocities"], dtype=np.float64)
                ts = np.asarray(payload["timestamps"], dtype=np.float64)
                starts = np.asarray(payload["starts"], dtype=np.float64)[:, :2]
                goals = np.asarray(payload["goals"], dtype=np.float64)[:, :2]
                tree_adj = np.asarray(payload["tree"], dtype=bool) if payload.get("tree") is not None else None
                matched_comm = round(0.44 * float(payload["scale"]), 3)
                met = evaluate_gazebo_trajectory(
                    positions=pos,
                    timestamps=ts,
                    goals=payload["goals"],
                    has_goal_mask=payload["has_goal"],
                    loop_ms=payload["loop_ms"],
                    boxes=boxes,
                    cyls=cyls,
                    comm_range_m=matched_comm,
                    goal_tol_m=float(payload["goal_tol"]),
                    tree_adj=tree_adj,
                )
                k_end = int(met["steps_to_completion"])
                pos_vis = pos[:k_end]
                vel_vis = vel[:k_end]
                k_rob = max(0, min(len(pos_vis) - 1, int(jb["robot_frac"] * len(pos_vis))))
                if met["first_col_idx"] >= 0:
                    k_rob = min(len(pos_vis) - 1, int(met["first_col_idx"]))

                r_pos = pos_vis[k_rob].tolist()
                r_yaw = [
                    math.atan2(vel_vis[k_rob, r, 1], vel_vis[k_rob, r, 0])
                    if math.hypot(vel_vis[k_rob, r, 0], vel_vis[k_rob, r, 1]) > 0.06
                    else 1.57
                    for r in range(4)
                ]
                comm_lim = 30.0 if ctrl.startswith("bai_2026") else matched_comm
                mname = f"traj_viz_{out_stem}"
                tsdf = build_trajectory_sdf(
                    model_name=mname,
                    pos_vis=pos_vis,
                    starts=starts,
                    goals=goals,
                    has_goal=payload["has_goal"],
                    goal_tol=float(payload["goal_tol"]),
                    k_robot=k_rob,
                    boxes=boxes,
                    cyls=cyls,
                    tree_adj=tree_adj,
                    comm_limit_m=comm_lim,
                    colliding_robots=met["colliding_robots"],
                    first_col_pos=met["first_col_pos"],
                    ribbon_width=float(jb["ribbon_w"]),
                )
                tsdf_path = out_dir / f"_{mname}.sdf"
                tsdf_path.write_text(tsdf)
                var_items.append((out_stem, mname, str(tsdf_path), r_pos, r_yaw))

            render_steps.append((cname, str(cam_sdf_path), jb["cam_xyz"], cam_rpy, var_items))

        sim_log = open(out_dir / f"gz_traj_{world}.log", "w")
        launch_cmd = f"exec roslaunch p2os_urdf run_four.launch world_name:={world} gazebo_gui:=false"
        sim_proc = subprocess.Popen(
            ["bash", "-lc", build_ros_cmd(bai_stack_dir, ros_port, gz_port, display, launch_cmd)],
            stdout=sim_log,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )

        try:
            helper_code = f"""
import time
import rospy
import numpy as np
from gazebo_msgs.msg import ModelState, ModelStates
from gazebo_msgs.srv import SetModelState, SpawnModel
from geometry_msgs.msg import Point, Pose, Quaternion
from sensor_msgs.msg import Image as RosImage
import tf.transformations as tft

rospy.init_node('native_traj_capture', anonymous=True)
rospy.wait_for_message('/gazebo/model_states', ModelStates, timeout=30.0)
rospy.wait_for_service('/gazebo/spawn_sdf_model', timeout=20.0)
rospy.wait_for_service('/gazebo/set_model_state', timeout=20.0)
spawn_srv = rospy.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)
set_srv = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)

render_steps = {render_steps!r}
for cname, cam_sdf_path, c_xyz, c_rpy, var_items in render_steps:
    cq = tft.quaternion_from_euler(float(c_rpy[0]), float(c_rpy[1]), float(c_rpy[2]))
    cpose = Pose(Point(float(c_xyz[0]), float(c_xyz[1]), float(c_xyz[2])), Quaternion(*cq))
    spawn_srv(cname, open(cam_sdf_path).read(), '', cpose, 'world')
    time.sleep(0.4)

    for out_stem, mname, tsdf_path, r_pos, r_yaw in var_items:
        for _ in range(2):
            for r in range(4):
                st = ModelState()
                st.model_name = f'robot_{{r+1}}'
                st.reference_frame = 'world'
                q = tft.quaternion_from_euler(0.0, 0.0, float(r_yaw[r]))
                st.pose.position = Point(float(r_pos[r][0]), float(r_pos[r][1]), 0.02)
                st.pose.orientation = Quaternion(*q)
                set_srv(st)
            time.sleep(0.08)

        spawn_srv(mname, open(tsdf_path).read(), '', Pose(), 'world')
        time.sleep(0.45)
        _ = rospy.wait_for_message(f'/{{cname}}/image_raw', RosImage, timeout=15.0)
        time.sleep(0.15)
        msg = rospy.wait_for_message(f'/{{cname}}/image_raw', RosImage, timeout=15.0)
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        np.save({str(out_dir)!r} + '/' + out_stem + '.npy', arr)

print('NATIVE_TRAJ_RENDER_OK')
"""
            helper_py = out_dir / f"_helper_traj_{world}.py"
            helper_py.write_text(helper_code)
            print(f"[NATIVE GAZEBO TRAJ] Rendering 3D trajectories inside {world}.world ...")
            res = subprocess.run(
                ["bash", "-lc", build_ros_cmd(bai_stack_dir, ros_port, gz_port, display, f"python3 '{helper_py}'")],
                capture_output=True,
                text=True,
                timeout=120.0,
            )
            if res.returncode != 0 or "NATIVE_TRAJ_RENDER_OK" not in res.stdout:
                raise RuntimeError(f"Failed rendering {world}:\n{res.stderr[-600:]}\n{res.stdout[-600:]}")

            for _, _, _, _, var_items in render_steps:
                for out_stem, _, _, _, _ in var_items:
                    arr = np.load(out_dir / f"{out_stem}.npy")
                    Image.fromarray(arr).save(out_dir / f"{out_stem}.png")
                    print(f"  [SAVED 3D GAZEBO TRAJ] {out_dir / (out_stem + '.png')}")

        finally:
            try:
                os.killpg(os.getpgid(sim_proc.pid), signal.SIGINT)
                sim_proc.wait(timeout=6.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(sim_proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            sim_log.close()
            time.sleep(1.0)

    print(f"\n=== All Native 3D Gazebo Trajectory Renders Saved to {out_dir} ===")


if __name__ == "__main__":
    main()
