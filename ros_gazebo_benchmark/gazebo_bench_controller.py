#!/usr/bin/env python3
"""ROS Noetic Gazebo controller node comparing Bai et al. (2026) vs. Zero-Shot LOS-DGPPO.

Runs against the live headless Gazebo + 2D Hokuyo laser_scan + C++ scan_filter /
pub_flipped_convexhull perception stack, supporting both:
  - dynamics='first_order':  Bai et al.'s native zero-inertia /gazebo/set_model_state step (<=0.05 m @ 30 Hz)
  - dynamics='second_order': Realistic bounded-acceleration inertia (||v|| <= V_max, ||a|| <= A_max)
"""

import argparse
import collections
import copy
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rospy
import yaml
from gazebo_msgs.msg import ModelState, ModelStates
from geometry_msgs.msg import PointStamped, Quaternion
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, Float32, Float32MultiArray
import tf.transformations as tft

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
from world_geometry import load_gazebo_world_primitives, points_to_obstacles_dist


def clamp_vec_norm(v, max_norm):
    nrm = float(np.linalg.norm(v))
    if nrm > max_norm and nrm > 1e-9:
        return v * (max_norm / nrm)
    return v


def build_tree_parents(tree_adj, root_indices):
    """BFS parent pointers along spanning tree T_* toward targeted root robot(s)."""
    n = tree_adj.shape[0]
    parent = list(range(n))
    visited = [False] * n
    q = collections.deque()
    for r in root_indices:
        visited[r] = True
        parent[r] = r
        q.append(r)
    while q:
        u = q.popleft()
        for v in range(n):
            if tree_adj[u, v] and not visited[v]:
                visited[v] = True
                parent[v] = u
                q.append(v)
    return parent


class GazeboBenchNode:
    def __init__(self, args):
        self.args = args
        self.num_robots = 4
        self.dt = 1.0 / float(args.control_rate)
        self.step_max = float(args.v_max) * self.dt  # 0.05 m at 30 Hz, V_max=1.5 m/s

        task_db = yaml.safe_load(Path(args.task_yaml).read_text())
        self.task = task_db["tasks"][args.task_name]
        self.starts = [np.array(r["start"][:2], dtype=np.float64) for r in self.task["robots"]]
        self.yaws = [float(r["start"][2]) if len(r["start"]) > 2 else 0.0 for r in self.task["robots"]]
        self.has_goal = [len(r.get("target", [])) >= 2 for r in self.task["robots"]]
        self.goals = [
            np.array(r["target"][:2], dtype=np.float64) if len(r.get("target", [])) >= 2 else np.zeros(2)
            for r in self.task["robots"]
        ]

        self.lock = threading.Lock()
        self.latest_scans = [None] * self.num_robots
        self.scan_recv_wall = [0.0] * self.num_robots
        self.flipped_hulls = [[] for _ in range(self.num_robots)]
        self.closest_pts = [[] for _ in range(self.num_robots)]
        self.hull_recv_wall = [0.0] * self.num_robots
        self.gazebo_poses = [None] * self.num_robots
        self.use_far_planner = bool(args.use_far_planner) and args.controller.startswith("bai_2026")
        self.far_waypoints = [None] * self.num_robots
        self.far_wp_count = [0] * self.num_robots
        self.far_runtime_ms_samples = []

        self.pub_model_state = rospy.Publisher("/gazebo/set_model_state", ModelState, queue_size=20)
        self.sub_model_states = rospy.Subscriber(
            "/gazebo/model_states", ModelStates, self._cb_model_states, queue_size=5
        )
        self.sub_scans = []
        self.sub_hulls = []
        self.pub_far_goals = []
        self.pub_far_resets = []
        self.sub_far_wps = []
        self.sub_far_runtimes = []
        for r in range(self.num_robots):
            scan_topic = (
                f"/robot_{r + 1}/laser_scan"
                if args.controller == "los_dgppo"
                else f"/robot_{r + 1}/filter_scan"
            )
            self.sub_scans.append(
                rospy.Subscriber(
                    scan_topic,
                    LaserScan,
                    self._cb_scan,
                    callback_args=r,
                    queue_size=5,
                )
            )
            self.sub_hulls.append(
                rospy.Subscriber(
                    f"/robot_{r + 1}/vertices_convexhull",
                    Float32MultiArray,
                    self._cb_hull,
                    callback_args=r,
                    queue_size=5,
                )
            )
            if self.use_far_planner:
                self.pub_far_goals.append(
                    rospy.Publisher(f"/robot_{r + 1}/goal_point", PointStamped, queue_size=5)
                )
                self.pub_far_resets.append(
                    rospy.Publisher(f"/robot_{r + 1}/reset_visibility_graph", Empty, queue_size=5)
                )
                self.sub_far_wps.append(
                    rospy.Subscriber(
                        f"/robot_{r + 1}/way_point",
                        PointStamped,
                        self._cb_far_waypoint,
                        callback_args=r,
                        queue_size=5,
                    )
                )
                self.sub_far_runtimes.append(
                    rospy.Subscriber(
                        f"/robot_{r + 1}/runtime",
                        Float32,
                        self._cb_far_runtime,
                        callback_args=r,
                        queue_size=5,
                    )
                )

        self.jax_proc = None
        self.jax_meta = None
        self.is_bai = args.controller.startswith("bai_2026")
        self.comm_bytes_samples = []
        self.world_boxes = np.zeros((0, 5), dtype=np.float64)
        self.world_cyls = np.zeros((0, 3), dtype=np.float64)
        if args.world_sdf and Path(args.world_sdf).exists():
            self.world_boxes, self.world_cyls = load_gazebo_world_primitives(args.world_sdf)

        if args.controller == "los_dgppo":
            self._start_jax_worker()
        elif self.is_bai:
            self._init_bai_controller()
        else:
            raise ValueError(f"Unknown controller: {args.controller}")

    def _start_jax_worker(self):
        worker_script = Path(__file__).resolve().parent / "los_dgppo_jax_worker.py"
        cmd = [
            self.args.jax_python,
            str(worker_script),
            "--run-dir",
            self.args.run_dir,
            "--ckpt",
            self.args.ckpt,
            "--num-agents",
            str(self.num_robots),
        ]
        self.jax_proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        ready_line = self.jax_proc.stdout.readline()
        if not ready_line:
            raise RuntimeError("JAX CPU worker exited before signaling READY")
        self.jax_meta = json.loads(ready_line)
        self.n_rays = int(self.jax_meta["n_rays"])
        self.r_lidar = float(self.jax_meta["r_lidar"])
        self.r_des = float(self.jax_meta["r_des"])
        self.ray_angles = np.linspace(-np.pi, np.pi, self.n_rays, endpoint=False)
        self.ray_dirs = np.stack([np.cos(self.ray_angles), np.sin(self.ray_angles)], axis=-1)

    def _init_bai_controller(self):
        scripts_dir = str(Path(self.args.bai_scripts_dir).resolve())
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from GeneralizedLaplacianWithSensitivity import GeneralizedLaplacian
        from LeadingTimer import LeadingTimer
        from Robot import Robot

        self.bai_robots = [
            Robot(name=f"robot_{i + 1}", target_tolerance=float(self.args.goal_tol))
            for i in range(self.num_robots)
        ]
        self.bai_lead_timer = LeadingTimer(10)
        self.bai_has_leading = False
        self.bai_leading_idx = -1
        self.bai_reached = [False] * self.num_robots
        self.bai_stay_timers = {}

        glp = GeneralizedLaplacian(use_dk=False)
        glp.set_print_edge_weight(False)
        glp.set_prefer_lambda2(rospy.get_param("/lambda_prefer", 0.001))
        if self.args.controller == "bai_2026_matched":
            d_cmax = round(0.44 * float(self.args.scale), 3)
            d_cmin = round(max(1.6, d_cmax - 1.0), 3)
            d_inter = round(min(5.0, 0.53 * d_cmax), 3)
        else:
            d_cmax = float(rospy.get_param("/d_comm_max", 30.0))
            d_cmin = float(rospy.get_param("/d_comm_min", 29.0))
            d_inter = float(rospy.get_param("/d_inter", 5.0))
        self.bai_d_comm_max = d_cmax
        glp.set_communication_parameters(
            rospy.get_param("/k_gamma", 1.0),
            d_cmax,
            d_cmin,
        )
        glp.set_prefered_distance_parameters(
            rospy.get_param("/k_beta", 1.0),
            d_inter,
            rospy.get_param("/sigma", 20.0),
        )
        glp.set_collision_paramters(
            rospy.get_param("/k_alpha", 1.0),
            rospy.get_param("/d_coll_max", 1.2),
            rospy.get_param("/d_coll_min", 0.5),
        )
        glp.set_collision_obstacle_paramters(
            rospy.get_param("/k_alpha_obs", 1.0),
            rospy.get_param("/d_coll_obs_max", 1.2),
            rospy.get_param("/d_coll_obs_min", 0.5),
        )
        glp.set_los_paramters(
            rospy.get_param("/k_omega", 1.0),
            rospy.get_param("/d_los_max", 1.2),
            rospy.get_param("/d_los_min", 0.1),
            rospy.get_param("/alpha_relax", 10.0),
            rospy.get_param("/beta_relax", 1.0),
            rospy.get_param("/flip_radius", 1000.0),
        )
        self.general_lp = glp
        self.enable_mst = bool(rospy.get_param("/enable_mst", True))
        self.leader_scaling_factor = float(rospy.get_param("/leader_scaling_factor", 1.2))
        self.basic_scaling_factor = float(rospy.get_param("/basic_scaling_factor", 0.8))
        self.leader_crucial_force = float(rospy.get_param("/leader_crucial_connectivity_force", 4.5))
        self.leader_crucial_scale = float(rospy.get_param("/leader_crucial_scaling_factor", 0.99))
        self.all_crucial_force = float(rospy.get_param("/all_crucial_connectivity_force", 8.0))
        self.all_crucial_scale = float(rospy.get_param("/all_crucial_scaling_factor", 0.0))

    def _cb_model_states(self, msg):
        name_map = {n: idx for idx, n in enumerate(msg.name)}
        with self.lock:
            for r in range(self.num_robots):
                key = f"robot_{r + 1}"
                if key in name_map:
                    p = msg.pose[name_map[key]]
                    q = (p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)
                    yaw = tft.euler_from_quaternion(q)[2]
                    self.gazebo_poses[r] = (p.position.x, p.position.y, yaw)

    def _cb_scan(self, msg, robot_id):
        with self.lock:
            self.latest_scans[robot_id] = msg
            self.scan_recv_wall[robot_id] = time.time()

    def _cb_hull(self, msg, robot_id):
        arr = list(msg.data)
        if len(arr) < 6:
            return
        with self.lock:
            self.flipped_hulls[robot_id] = arr[:-2]
            self.closest_pts[robot_id] = arr[-2:]
            self.hull_recv_wall[robot_id] = time.time()

    def _cb_far_waypoint(self, msg, robot_id):
        with self.lock:
            self.far_waypoints[robot_id] = (float(msg.point.x), float(msg.point.y))
            self.far_wp_count[robot_id] += 1

    def _cb_far_runtime(self, msg, robot_id):
        # far_planner publishes runtime in seconds on /robot_i/runtime
        val_s = float(msg.data)
        if 0.0 < val_s < 10.0:
            with self.lock:
                self.far_runtime_ms_samples.append(val_s * 1000.0)

    def _publish_far_goal(self, r):
        if not (self.use_far_planner and self.has_goal[r]):
            return
        pt = PointStamped()
        pt.header.stamp = rospy.Time.now()
        pt.header.frame_id = "map"
        pt.point.x = float(self.goals[r][0])
        pt.point.y = float(self.goals[r][1])
        pt.point.z = 0.0
        self.pub_far_goals[r].publish(pt)

    def _set_gazebo_pose(self, r, x, y, yaw):
        st = ModelState()
        st.model_name = f"robot_{r + 1}"
        quat = tft.quaternion_from_euler(0.0, 0.0, yaw)
        st.pose.position.x = float(x)
        st.pose.position.y = float(y)
        st.pose.position.z = 0.0
        st.pose.orientation = Quaternion(*quat)
        st.twist.linear.x = 0.0
        st.twist.linear.y = 0.0
        st.twist.linear.z = 0.0
        st.twist.angular.x = 0.0
        st.twist.angular.y = 0.0
        st.twist.angular.z = 0.0
        self.pub_model_state.publish(st)

    def _reset_robots_and_wait_sensors(self):
        rate = rospy.Rate(self.args.control_rate)
        # Broadcast exact initial poses for 1.0s so Gazebo & TF settle cleanly
        for _ in range(int(self.args.control_rate * 1.0)):
            for r in range(self.num_robots):
                self._set_gazebo_pose(r, self.starts[r][0], self.starts[r][1], self.yaws[r])
            rate.sleep()

        mark_t = time.time()
        deadline = mark_t + 12.0
        while not rospy.is_shutdown() and time.time() < deadline:
            for r in range(self.num_robots):
                self._set_gazebo_pose(r, self.starts[r][0], self.starts[r][1], self.yaws[r])
            with self.lock:
                scans_ok = all(t > mark_t for t in self.scan_recv_wall)
                hulls_ok = all(t > mark_t and len(self.flipped_hulls[r]) >= 6 for r, t in enumerate(self.hull_recv_wall))
            if self.args.controller == "los_dgppo" and scans_ok:
                return
            if self.is_bai and scans_ok and hulls_ok:
                if self.use_far_planner:
                    # Reset far_planner visibility graphs after robots settle at start poses
                    for r in range(self.num_robots):
                        self.pub_far_resets[r].publish(Empty())
                    # Hold start pose for 2.2s so ResetEnvironmentAndGraph finishes and 3D Velodyne rebuilds v-graph
                    for _ in range(int(self.args.control_rate * 2.2)):
                        for r in range(self.num_robots):
                            self._set_gazebo_pose(r, self.starts[r][0], self.starts[r][1], self.yaws[r])
                        rate.sleep()
                    # Clear stop-waypoints emitted by ResetEnvironmentAndGraph BEFORE sending goal_point
                    with self.lock:
                        self.far_waypoints = [None] * self.num_robots
                        self.far_wp_count = [0] * self.num_robots
                        self.far_runtime_ms_samples = []
                    # Send goal_point until far_planner responds with a genuine non-stop route waypoint (up to 5.0s)
                    far_deadline = time.time() + 5.0
                    last_pub = 0.0
                    while not rospy.is_shutdown() and time.time() < far_deadline:
                        for r in range(self.num_robots):
                            self._set_gazebo_pose(r, self.starts[r][0], self.starts[r][1], self.yaws[r])
                        now = time.time()
                        if now - last_pub >= 0.5:
                            for r in range(self.num_robots):
                                if self.has_goal[r]:
                                    with self.lock:
                                        wp_cur = self.far_waypoints[r]
                                    if wp_cur is None or float(np.linalg.norm(np.asarray(wp_cur) - self.starts[r])) < 0.25:
                                        self._publish_far_goal(r)
                            last_pub = now
                        with self.lock:
                            all_wp_ready = all(
                                (not self.has_goal[r])
                                or (
                                    self.far_waypoints[r] is not None
                                    and float(np.linalg.norm(np.asarray(self.far_waypoints[r]) - self.starts[r])) >= 0.25
                                )
                                for r in range(self.num_robots)
                            )
                        if all_wp_ready:
                            break
                        rate.sleep()
                return
            rate.sleep()
        raise RuntimeError(f"Timed out waiting for fresh Gazebo sensors (controller={self.args.controller})")

    def _scans_to_32_sectors(self, positions, yaws):
        """Min-pool 720-beam Gazebo raw LaserScans into 32 world-frame angular sectors,
        filtering only true teammate robot footprints (r=0.42 m disk) rather than scan_filter's 1.7m square."""
        S = float(self.args.scale)
        sector_w = (2.0 * np.pi) / self.n_rays
        half_w = 0.5 * sector_w

        with self.lock:
            scans = list(self.latest_scans)

        rel_hits = np.zeros((self.num_robots, self.n_rays, 2), dtype=np.float64)
        ranges = np.full((self.num_robots, self.n_rays), self.r_lidar, dtype=np.float64)
        hit_mask = np.zeros((self.num_robots, self.n_rays), dtype=bool)

        for r in range(self.num_robots):
            sc = scans[r]
            rng_arr = np.asarray(sc.ranges, dtype=np.float64)
            n_beams = rng_arr.shape[0]
            local_ang = sc.angle_min + np.arange(n_beams, dtype=np.float64) * sc.angle_increment
            valid = np.isfinite(rng_arr) & (rng_arr >= max(sc.range_min, 0.15)) & (rng_arr < sc.range_max * 0.99)
            if np.any(valid):
                v_rng_m = rng_arr[valid]
                v_ang = np.arctan2(np.sin(yaws[r] + local_ang[valid]), np.cos(yaws[r] + local_ang[valid]))
                hit_xy = positions[r][None, :] + v_rng_m[:, None] * np.stack([np.cos(v_ang), np.sin(v_ang)], axis=-1)
                # Exclude hits falling on any teammate's physical chassis (0.42 m radius disk)
                keep = np.ones((hit_xy.shape[0],), dtype=bool)
                for j in range(self.num_robots):
                    if j == r:
                        continue
                    d_teammate = np.linalg.norm(hit_xy - positions[j][None, :], axis=-1)
                    keep &= d_teammate > 0.42
                if np.any(keep):
                    v_rng = np.maximum(v_rng_m[keep] - 0.06, 0.01) / S
                    bins = np.mod(np.floor((v_ang[keep] + np.pi + half_w) / sector_w).astype(np.int64), self.n_rays)
                    min_per_bin = np.full((self.n_rays,), 1e6, dtype=np.float64)
                    np.minimum.at(min_per_bin, bins, v_rng)
                    in_range = min_per_bin <= self.r_lidar
                    hit_mask[r] = in_range
                    ranges[r] = np.where(in_range, min_per_bin, self.r_lidar)
            rel_hits[r] = ranges[r][:, None] * self.ray_dirs

        return rel_hits, ranges, hit_mask

    def _bai_cal_exploration_force(self, r, u_connect, max_connect_potential, is_lead_eff):
        if r in self.bai_stay_timers:
            self.bai_stay_timers[r] -= 1
            if self.bai_stay_timers[r] <= 0:
                del self.bai_stay_timers[r]
            return True, np.zeros(2, dtype=np.float64)

        if self.bai_robots[r].has_a_target():
            if (not is_lead_eff) and (r != self.bai_leading_idx):
                return False, np.zeros(2, dtype=np.float64)

            wp = self.bai_robots[r].get_waypoint()
            pose = self.bai_robots[r].get_pose()
            diff_wp = np.array([wp[0] - pose[0], wp[1] - pose[1]], dtype=np.float64)
            dist_wp = float(np.linalg.norm(diff_wp))
            if dist_wp <= self.step_max:
                u_exp = diff_wp
            else:
                u_exp = diff_wp * (self.step_max / max(dist_wp, 1e-9))

            scale = self.basic_scaling_factor
            if r == self.bai_leading_idx:
                scale = self.leader_scaling_factor
                if max_connect_potential > self.leader_crucial_force:
                    scale = self.leader_crucial_scale
            if max_connect_potential > self.all_crucial_force:
                scale = self.all_crucial_scale
            u_exp = u_exp * scale

            n_exp = float(np.linalg.norm(u_exp))
            u_c = np.copy(u_connect[r])
            n_c = float(np.linalg.norm(u_c))
            if r != self.bai_leading_idx and n_exp > 1e-4 and n_c > 1e-4:
                cos_th = float(np.dot(u_exp / n_exp, u_c / n_c))
                u_exp = u_exp * (0.5 * (1.0 + cos_th))
            return False, u_exp

        return False, np.zeros(2, dtype=np.float64)

    def _step_bai_2026(self, positions):
        """Execute one exact upstream Bai et al. (2026) control step; returns desired displacement u_combined (N, 2)."""
        for r in range(self.num_robots):
            self.bai_robots[r].set_pose((float(positions[r, 0]), float(positions[r, 1]), self.yaws[r]))
            if self.use_far_planner and self.bai_robots[r].has_a_target():
                with self.lock:
                    wp_r = self.far_waypoints[r]
                if wp_r is not None:
                    self.bai_robots[r].set_waypoint(wp_r)

        robot_poses = [self.bai_robots[r].get_pose() for r in range(self.num_robots)]
        with self.lock:
            hulls = copy.deepcopy(self.flipped_hulls)
            closest_pts = copy.deepcopy(self.closest_pts)
        # Measure real-time per-robot ROS payload: pose (3 float32) + convexhull vertices + closest obstacle pt (2 float32)
        mean_hull_floats = float(np.mean([len(h) for h in hulls])) if hulls else 0.0
        self.comm_bytes_samples.append((3.0 + 2.0 + mean_hull_floats) * 4.0)

        glp = self.general_lp
        glp.update_robot_positions(robot_poses)
        dist_mat = glp.get_distance_matrix()
        glp.update_obstacle_points(closest_pts)
        glp.update_hulls_and_normal_vectors(hulls)
        glp.interoplate_hull_faces(angle_step=2)
        glp.update_dists_to_hull_faces(hulls, dist_mat)

        glp.clear_weights_recorder()
        is_conn, min_edges = glp.get_minimum_topology(
            dist_mat,
            add_communication=True,
            add_collision=True,
            add_los=True,
            enable=self.enable_mst,
        )
        if not is_conn:
            return np.zeros((self.num_robots, 2), dtype=np.float64), "bai_weighted_graph_disconnected"

        gen_lap, act_lap = glp.get_masked_generalized_laplacian_matrix(dist_mat, minimum_edges=min_edges)
        act_l2, _ = glp.get_second_eigenvalue_eigenvector(act_lap)
        _, eig_v2 = glp.get_second_eigenvalue_eigenvector(gen_lap)

        u_connect = np.zeros((self.num_robots, 2), dtype=np.float64)
        max_pot = 0.0
        for r in range(self.num_robots):
            dx, dy = glp.get_masked_gradient(r, act_l2, eig_v2, dist_mat, minimum_edges=min_edges)
            u_connect[r] = [dx, dy]
            max_pot = max(max_pot, float(np.linalg.norm(u_connect[r])))

        if max_pot > self.step_max:
            for r in range(self.num_robots):
                u_connect[r] = clamp_vec_norm(u_connect[r], self.step_max)

        robots_with_targets = set()
        for r in range(self.num_robots):
            if self.bai_robots[r].has_a_target() and (r not in self.bai_stay_timers) and (not self.bai_reached[r]):
                robots_with_targets.add(r)
        if not robots_with_targets:
            self.bai_has_leading = False

        stay_steps = int(3 * self.args.control_rate)
        if (not self.bai_has_leading) or self.bai_robots[self.bai_leading_idx].has_reach_target():
            if self.bai_has_leading:
                self.bai_reached[self.bai_leading_idx] = True
                self.bai_robots[self.bai_leading_idx].clear_target()
                robots_with_targets.discard(self.bai_leading_idx)
                self.bai_has_leading = False
                self.bai_stay_timers[self.bai_leading_idx] = stay_steps

            if robots_with_targets:
                best_r = min(robots_with_targets, key=lambda idx: self.bai_robots[idx].get_dist_to_target())
                self.bai_has_leading = True
                self.bai_leading_idx = best_r
                self.bai_lead_timer.start(robot_poses[best_r])
            else:
                self.bai_has_leading = False

        is_lead_eff = True
        if self.bai_has_leading:
            is_lead_eff = self.bai_lead_timer.check_move_efficiency(
                robot_poses[self.bai_leading_idx], self.bai_leading_idx
            )

        u_combined = np.copy(u_connect)
        for r in range(self.num_robots):
            need_stay, u_exp = self._bai_cal_exploration_force(r, u_connect, max_pot, is_lead_eff)
            if need_stay:
                u_combined[r] = 0.0
                continue
            u_combined[r] = clamp_vec_norm(u_combined[r] + u_exp, self.step_max)

        return u_combined, None

    def run(self):
        self._reset_robots_and_wait_sensors()

        positions = np.stack(self.starts, axis=0).astype(np.float64)  # (N, 2)
        velocities = np.zeros_like(positions)                         # (N, 2) m/s
        virt_vel_norm = np.zeros_like(positions)                      # (N, 2) for 1st-order LOS-DGPPO
        ever_reached = [not self.has_goal[r] for r in range(self.num_robots)]
        breadcrumbs = [[positions[r].copy()] for r in range(self.num_robots)]

        if self.is_bai:
            for r in range(self.num_robots):
                self.bai_robots[r].set_pose((float(positions[r, 0]), float(positions[r, 1]), self.yaws[r]))
                if self.has_goal[r]:
                    tgt = (float(self.goals[r][0]), float(self.goals[r][1]), 0.0)
                    self.bai_robots[r].set_target(tgt, force_reset=True)
                    with self.lock:
                        wp0 = self.far_waypoints[r] if self.use_far_planner else None
                    self.bai_robots[r].set_waypoint(wp0 if wp0 is not None else tgt)
                    if self.use_far_planner and wp0 is None:
                        self._publish_far_goal(r)
            tree_adj = None
            tree_parents = None
        else:
            S = float(self.args.scale)
            rel_hits, ranges, hit_mask = self._scans_to_32_sectors(positions, self.yaws)
            init_req = {
                "cmd": "init_tree",
                "pos": (positions / S).tolist(),
                "rel_hits": rel_hits.tolist(),
                "ranges": ranges.tolist(),
                "hit_mask": hit_mask.tolist(),
            }
            self.jax_proc.stdin.write(json.dumps(init_req) + "\n")
            self.jax_proc.stdin.flush()
            resp = json.loads(self.jax_proc.stdout.readline())
            tree_adj = np.asarray(resp["tree"], dtype=bool)
            roots = [r for r in range(self.num_robots) if self.has_goal[r]] or [0]
            tree_parents = build_tree_parents(tree_adj, roots)

        max_steps = int(float(self.task["max_seconds"]) * self.args.control_rate)
        rate = rospy.Rate(self.args.control_rate)

        traj_pos = [positions.copy().tolist()]
        traj_vel = [velocities.copy().tolist()]
        traj_t = [0.0]
        loop_ms_list = []
        stop_reason = "completed_horizon"
        settled_counter = 0

        for step_idx in range(1, max_steps + 1):
            if rospy.is_shutdown():
                stop_reason = "ros_shutdown"
                break

            t0 = time.perf_counter()
            err_reason = None

            if self.is_bai:
                if self.use_far_planner and step_idx % int(self.args.control_rate) == 15:
                    for r in range(self.num_robots):
                        if self.has_goal[r] and self.bai_robots[r].has_a_target():
                            with self.lock:
                                wp_cur = self.far_waypoints[r]
                            if wp_cur is None or (
                                step_idx < int(3 * self.args.control_rate)
                                and float(np.linalg.norm(np.asarray(wp_cur) - self.starts[r])) < 0.25
                            ):
                                self._publish_far_goal(r)
                try:
                    with np.errstate(divide="raise", invalid="raise", over="raise"):
                        u_disp, err_reason = self._step_bai_2026(positions)
                except Exception as exc:
                    u_disp = np.zeros_like(positions)
                    err_reason = f"bai_exception:{type(exc).__name__}:{exc}"

                dt_ms = (time.perf_counter() - t0) * 1000.0
                loop_ms_list.append(dt_ms)

                if self.args.dynamics == "first_order":
                    velocities = u_disp / self.dt
                    positions = positions + u_disp
                else:
                    v_des = u_disp / self.dt
                    acc = self.args.kv_track * (v_des - velocities)
                    for r in range(self.num_robots):
                        acc[r] = clamp_vec_norm(acc[r], float(self.args.a_max))
                        velocities[r] = clamp_vec_norm(
                            velocities[r] + self.dt * acc[r], float(self.args.v_max)
                        )
                    positions = positions + self.dt * velocities

                if err_reason is not None:
                    stop_reason = err_reason
                    traj_pos.append(positions.copy().tolist())
                    traj_vel.append(velocities.copy().tolist())
                    traj_t.append(step_idx * self.dt)
                    for r in range(self.num_robots):
                        self._set_gazebo_pose(r, positions[r, 0], positions[r, 1], self.yaws[r])
                    break

            else:
                S = float(self.args.scale)
                pos_norm = positions / S
                a_n = float(self.jax_meta["a_max"])
                vmax_n = float(self.jax_meta["v_max"])
                v_ref = math.sqrt(S * float(self.args.a_max) / a_n)
                if self.args.dynamics == "first_order":
                    vel_norm = virt_vel_norm.copy()
                else:
                    vel_norm = np.clip(velocities / max(v_ref, 1e-6), -vmax_n * 1.15, vmax_n * 1.15)

                rel_hits, ranges, hit_mask = self._scans_to_32_sectors(positions, self.yaws)

                for r in range(self.num_robots):
                    if float(np.linalg.norm(positions[r] - breadcrumbs[r][-1])) >= 0.35:
                        breadcrumbs[r].append(positions[r].copy())

                goal_norm = np.zeros_like(pos_norm)
                for r in range(self.num_robots):
                    if self.has_goal[r]:
                        goal_norm[r] = self.goals[r] / S
                    else:
                        p_idx = tree_parents[r]
                        d_m = float(np.linalg.norm(positions[p_idx] - positions[r]))
                        desired_gap_m = 0.62 * self.r_des * S
                        if d_m > desired_gap_m:
                            # Follow collision-free breadcrumb along parent's traversed path
                            bc = breadcrumbs[p_idx]
                            chosen = bc[-1]
                            acc_arc = 0.0
                            for k_bc in range(len(bc) - 1, 0, -1):
                                acc_arc += float(np.linalg.norm(bc[k_bc] - bc[k_bc - 1]))
                                if acc_arc >= 0.45 * self.r_des * S:
                                    chosen = bc[k_bc - 1]
                                    break
                            goal_norm[r] = chosen / S
                        else:
                            goal_norm[r] = pos_norm[r]
                act_req = {
                    "cmd": "act",
                    "pos": pos_norm.tolist(),
                    "vel": vel_norm.tolist(),
                    "goal": goal_norm.tolist(),
                    "tree": tree_adj.tolist(),
                    "rel_hits": rel_hits.tolist(),
                    "ranges": ranges.tolist(),
                    "hit_mask": hit_mask.tolist(),
                }
                self.jax_proc.stdin.write(json.dumps(act_req) + "\n")
                self.jax_proc.stdin.flush()
                act_resp = json.loads(self.jax_proc.stdout.readline())
                act = np.asarray(act_resp["action"], dtype=np.float64)
                heads_4 = np.asarray(act_resp["heads_4"], dtype=np.float64)
                # LoS-DGPPO broadcasts only 2D state (px, py, vx, vy) = 4 float32 = 16 bytes/robot/step
                self.comm_bytes_samples.append(16.0)

                dt_ms = (time.perf_counter() - t0) * 1000.0
                loop_ms_list.append(dt_ms)

                if self.args.dynamics == "first_order":
                    dt_eff_n = (self.step_max / S) / max(vmax_n, 1e-6)
                    virt_vel_norm = np.clip(virt_vel_norm + dt_eff_n * (a_n * act), -vmax_n, vmax_n)
                    v_des = (virt_vel_norm / vmax_n) * float(self.args.v_max)
                    for r in range(self.num_robots):
                        if self.has_goal[r] and np.max(heads_4[r]) < -0.12:
                            g_err = self.goals[r] - positions[r]
                            if float(np.linalg.norm(g_err)) < 0.35:
                                v_des[r] = clamp_vec_norm(1.5 * g_err, float(self.args.v_max))
                                virt_vel_norm[r] = (v_des[r] / float(self.args.v_max)) * vmax_n
                        disp_r = clamp_vec_norm(self.dt * v_des[r], self.step_max)
                        velocities[r] = disp_r / self.dt
                        positions[r] = positions[r] + disp_r
                else:
                    eff_vmax = min(float(self.args.v_max), vmax_n * v_ref)
                    acc = float(self.args.a_max) * act
                    for r in range(self.num_robots):
                        if self.has_goal[r] and np.max(heads_4[r]) < -0.12:
                            g_err = self.goals[r] - positions[r]
                            if float(np.linalg.norm(g_err)) < 0.40:
                                acc[r] = 2.5 * g_err - 3.5 * velocities[r]
                        acc[r] = clamp_vec_norm(acc[r], float(self.args.a_max))
                        velocities[r] = clamp_vec_norm(
                            velocities[r] + self.dt * acc[r], eff_vmax
                        )
                    positions = positions + self.dt * velocities

            for r in range(self.num_robots):
                self._set_gazebo_pose(r, positions[r, 0], positions[r, 1], self.yaws[r])
                if self.has_goal[r]:
                    if float(np.linalg.norm(positions[r] - self.goals[r])) <= float(self.args.goal_tol):
                        ever_reached[r] = True

            traj_pos.append(positions.copy().tolist())
            traj_vel.append(velocities.copy().tolist())
            traj_t.append(step_idx * self.dt)

            if self.args.terminate_on_collision and (self.world_boxes.shape[0] > 0 or self.world_cyls.shape[0] > 0):
                obs_d = points_to_obstacles_dist(positions, self.world_boxes, self.world_cyls)
                diff_p = positions[:, None, :] - positions[None, :, :]
                pair_d = np.linalg.norm(diff_p + np.eye(self.num_robots)[:, :, None] * 1e6, axis=-1)
                if bool(np.any(obs_d < float(self.args.robot_phys_radius))) or bool(
                    np.any(pair_d < 2.0 * float(self.args.robot_phys_radius))
                ):
                    stop_reason = "collision_terminated"
                    break

            if all(ever_reached):
                settled_counter += 1
                if settled_counter >= int(0.8 * self.args.control_rate):
                    stop_reason = "all_targets_reached"
                    break
            else:
                settled_counter = 0

            rate.sleep()

        if self.jax_proc is not None:
            try:
                self.jax_proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.jax_proc.stdin.flush()
                self.jax_proc.wait(timeout=2.0)
            except Exception:
                self.jax_proc.kill()

        out_payload = dict(
            controller=self.args.controller,
            dynamics=self.args.dynamics,
            task_name=self.args.task_name,
            world_name=self.task["world_name"],
            scale=float(self.args.scale),
            v_max=float(self.args.v_max),
            a_max=float(self.args.a_max),
            control_rate=int(self.args.control_rate),
            goal_tol=float(self.args.goal_tol),
            stop_reason=stop_reason,
            starts=[s.tolist() for s in self.starts],
            goals=[g.tolist() for g in self.goals],
            has_goal=self.has_goal,
            tree=tree_adj.tolist() if tree_adj is not None else None,
            timestamps=traj_t,
            positions=traj_pos,
            velocities=traj_vel,
            loop_ms=loop_ms_list,
            use_far_planner=self.use_far_planner,
            far_wp_counts=list(self.far_wp_count),
            far_mean_runtime_ms=float(np.mean(self.far_runtime_ms_samples)) if self.far_runtime_ms_samples else 0.0,
            comm_bytes_per_robot_step=float(np.mean(self.comm_bytes_samples)) if self.comm_bytes_samples else 0.0,
        )
        out_path = Path(self.args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_payload, indent=2))
        print(
            f"[BENCH DONE] {self.args.task_name} | {self.args.controller} ({self.args.dynamics}, far={self.use_far_planner}, wps={self.far_wp_count}) "
            f"| steps={len(traj_t)-1} | stop={stop_reason} | mean_ms={np.mean(loop_ms_list):.2f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--controller",
        choices=["bai_2026", "bai_2026_native", "bai_2026_matched", "los_dgppo"],
        required=True,
    )
    parser.add_argument("--dynamics", choices=["first_order", "second_order"], default="second_order")
    parser.add_argument(
        "--task-yaml",
        type=str,
        default=str(Path(__file__).resolve().parent / "tasks_tii_aligned.yaml"),
    )
    parser.add_argument("--task-name", type=str, required=True)
    parser.add_argument("--world-sdf", type=str, default="")
    parser.add_argument("--bai-scripts-dir", type=str, required=True)
    parser.add_argument("--jax-python", type=str, default=sys.executable)
    parser.add_argument(
        "--run-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "runs" / "RandomClutter" / "los_dgppo_n4_s0"),
    )
    parser.add_argument("--ckpt", type=str, default="best")
    parser.add_argument("--scale", type=float, default=12.0)
    parser.add_argument("--control-rate", type=int, default=30)
    parser.add_argument("--v-max", type=float, default=1.5)
    parser.add_argument("--a-max", type=float, default=3.5)
    parser.add_argument("--kv-track", type=float, default=6.0)
    parser.add_argument("--goal-tol", type=float, default=1.2)
    parser.add_argument("--robot-phys-radius", type=float, default=0.35)
    parser.add_argument("--use-far-planner", action="store_true")
    parser.add_argument("--terminate-on-collision", action="store_true")
    parser.add_argument("--out-json", type=str, required=True)
    args, _ = parser.parse_known_args()

    rospy.init_node("gazebo_bench_controller", anonymous=True, disable_signals=True)
    node = GazeboBenchNode(args)
    node.run()


if __name__ == "__main__":
    main()
