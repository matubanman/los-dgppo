#!/usr/bin/env python3
"""Capture 100% raw, untouched 3D Gazebo scene screenshots directly from Gazebo's OGRE renderer.

No matplotlib or PIL drawing overlays are added — every output PNG is a direct sensor_msgs/Image
frame rendered natively by Gazebo (gzserver + libgazebo_ros_camera.so) showing the real 3D worlds
and the 4 Pioneer3AT robots inside Gazebo.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent


def make_camera_sdf(name: str, topic: str, width: int = 1920, height: int = 1200, hfov: float = 1.05) -> str:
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
    traj_dir = REPO_ROOT / "results" / "ros_gazebo_full_stack" / "trajectories"
    out_dir = REPO_ROOT / "results" / "ros_gazebo_full_stack" / "gazebo_raw_screenshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    display = detect_x_display()
    print(f"[RAW GAZEBO CAPTURE] Using DISPLAY={display}")

    # 5 pure upstream open-source Gazebo worlds from Bai et al.'s repository
    world_jobs = [
        dict(
            world="clutter",
            traj_file="clutter_belt__los_dgppo__second_order.json",
            frame_frac=0.45,
            views=[
                ("gazebo_raw_clutter_perspective", (-6.5, -9.5, 13.5), (-0.8, 7.0, 0.5)),
                ("gazebo_raw_clutter_overhead", (-1.0, 7.5, 29.0), (-0.9, 8.0, 0.0)),
            ],
        ),
        dict(
            world="corner",
            traj_file="corner_90deg__los_dgppo__second_order.json",
            frame_frac=0.50,
            views=[
                ("gazebo_raw_corner_perspective", (11.5, -5.5, 12.5), (4.5, 6.0, 0.5)),
            ],
        ),
        dict(
            world="larger_garage",
            traj_file="larger_garage_bay__los_dgppo__second_order.json",
            frame_frac=0.48,
            views=[
                ("gazebo_raw_larger_garage_overview", (-2.0, -52.0, 68.0), (-2.0, 0.0, 0.0)),
                ("gazebo_raw_larger_garage_robots", (-12.5, 5.0, 11.5), (-4.8, 14.5, 0.5)),
            ],
        ),
        dict(
            world="map4",
            traj_file="map4_baffle__los_dgppo__second_order.json",
            frame_frac=0.48,
            views=[
                ("gazebo_raw_map4_overview", (0.0, -36.0, 56.0), (0.0, 0.0, 0.0)),
                ("gazebo_raw_map4_robots", (7.5, -7.5, 11.5), (1.2, 4.2, 0.5)),
            ],
        ),
        dict(
            world="clutter_larger",
            traj_file="clutter_larger_vpocket__los_dgppo__second_order.json",
            frame_frac=0.45,
            views=[
                ("gazebo_raw_clutter_larger_overview", (-1.0, -14.0, 46.0), (-1.0, 14.0, 0.0)),
            ],
        ),
    ]

    for idx, job in enumerate(world_jobs):
        ros_port = 11721 + idx * 10
        gz_port = 11765 + idx * 10
        world = job["world"]
        tpath = traj_dir / job["traj_file"]
        if tpath.exists():
            payload = json.loads(tpath.read_text())
            pos_all = np.asarray(payload["positions"], dtype=np.float64)
            vel_all = np.asarray(payload["velocities"], dtype=np.float64)
            k = max(0, min(len(pos_all) - 1, int(job["frame_frac"] * len(pos_all))))
            r_pos = pos_all[k].tolist()
            r_yaw = [
                math.atan2(vel_all[k, r, 1], vel_all[k, r, 0])
                if math.hypot(vel_all[k, r, 0], vel_all[k, r, 1]) > 0.08
                else 1.57
                for r in range(4)
            ]
        else:
            r_pos = [[-2.0, 0.0], [-0.7, 0.0], [0.7, 0.0], [2.0, 0.0]]
            r_yaw = [1.57, 1.57, 1.57, 1.57]

        cam_specs = []
        for v_idx, (out_stem, c_xyz, t_xyz) in enumerate(job["views"]):
            cname = f"raw_cam_{v_idx}"
            sdf_file = out_dir / f"_{world}_{cname}.sdf"
            sdf_file.write_text(make_camera_sdf(cname, cname, width=1920, height=1200, hfov=1.05))
            rpy = calc_lookat_rpy(c_xyz, t_xyz)
            cam_specs.append((out_stem, cname, str(sdf_file), c_xyz, rpy))

        sim_log = open(out_dir / f"gz_raw_{world}.log", "w")
        launch_cmd = f"exec roslaunch p2os_urdf run_four.launch world_name:={world} gazebo_gui:=false"
        sim_proc = subprocess.Popen(
            ["bash", "-lc", build_ros_cmd(bai_stack_dir, ros_port, gz_port, display, launch_cmd)],
            stdout=sim_log,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )

        try:
            helper_code = f"""
import rospy
import numpy as np
from gazebo_msgs.msg import ModelState, ModelStates
from gazebo_msgs.srv import SetModelState, SpawnModel
from geometry_msgs.msg import Point, Pose, Quaternion
from sensor_msgs.msg import Image as RosImage
import tf.transformations as tft

rospy.init_node('raw_capture_node', anonymous=True)
ms = rospy.wait_for_message('/gazebo/model_states', ModelStates, timeout=30.0)
rospy.wait_for_service('/gazebo/spawn_sdf_model', timeout=20.0)
rospy.wait_for_service('/gazebo/set_model_state', timeout=20.0)
spawn_srv = rospy.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)
set_srv = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)

# Place the 4 Pioneer3AT robots synchronously
r_pos = {r_pos!r}
r_yaw = {r_yaw!r}
for _ in range(3):
    for r in range(4):
        st = ModelState()
        st.model_name = f'robot_{{r+1}}'
        st.reference_frame = 'world'
        q = tft.quaternion_from_euler(0.0, 0.0, float(r_yaw[r]))
        st.pose.position = Point(float(r_pos[r][0]), float(r_pos[r][1]), 0.02)
        st.pose.orientation = Quaternion(*q)
        set_srv(st)
    rospy.sleep(0.15)

cam_specs = {cam_specs!r}
for out_stem, cname, sdf_path, c_xyz, rpy in cam_specs:
    cq = tft.quaternion_from_euler(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    cpose = Pose(Point(float(c_xyz[0]), float(c_xyz[1]), float(c_xyz[2])), Quaternion(*cq))
    spawn_srv(cname, open(sdf_path).read(), '', cpose, 'world')

rospy.sleep(0.9)
for out_stem, cname, _, _, _ in cam_specs:
    msg = rospy.wait_for_message(f'/{{cname}}/image_raw', RosImage, timeout=15.0)
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
    np.save({str(out_dir)!r} + '/' + out_stem + '.npy', arr)
print('RAW_CAPTURE_DONE')
"""
            helper_py = out_dir / f"_raw_helper_{world}.py"
            helper_py.write_text(helper_code)
            print(f"[RAW GAZEBO CAPTURE] Capturing {world}.world ({len(cam_specs)} views) ...")
            res = subprocess.run(
                ["bash", "-lc", build_ros_cmd(bai_stack_dir, ros_port, gz_port, display, f"python3 '{helper_py}'")],
                capture_output=True,
                text=True,
                timeout=90.0,
            )
            if res.returncode != 0 or "RAW_CAPTURE_DONE" not in res.stdout:
                raise RuntimeError(f"Capture failed on {world}:\n{res.stderr[-600:]}\n{res.stdout[-600:]}")

            for out_stem, _, _, _, _ in cam_specs:
                arr = np.load(out_dir / f"{out_stem}.npy")
                # Save 100% UNTOUCHED raw Gazebo image!
                Image.fromarray(arr).save(out_dir / f"{out_stem}.png")
                print(f"  [SAVED RAW] {out_dir / (out_stem + '.png')}")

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

    print(f"\n=== All Untouched Raw Gazebo Screenshots Saved to {out_dir} ===")


if __name__ == "__main__":
    main()
