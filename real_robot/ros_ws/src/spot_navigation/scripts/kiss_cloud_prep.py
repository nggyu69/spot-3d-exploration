#!/usr/bin/env python3
"""
kiss_cloud_prep.py — prepare /velodyne_points for leg-odom-assisted KISS-ICP.

Raw KISS-ICP fails on Spot indoors during in-place rotation: a VLP-16 puts most
points into floor/ceiling rings that are rotationally symmetric about the
sensor, so ICP's strongest minimum during a spin is "no rotation" (the spiral-
of-rooms failure). Fix: use leg odometry as the motion prior. This node
  1. range-filters each cloud IN THE SENSOR FRAME (KISS's own min/max_range
     can't be used downstream — after the reframe, ranges would be measured
     from the odom origin, not the sensor),
  2. KILLS THE RING PATTERN: VLP-16 floor/ceiling rings are sensor-locked
     geometry — in the odom frame they travel WITH the robot while walls stay
     put, and being the indoor point majority they drag ICP along (forward
     walking smeared the map even after the spin fix). Points in the floor /
     ceiling z-bands (body frame) are voxel-decimated to a sparse carpet:
     still defines the planes for z/pitch/roll, no longer exerts in-plane pull.
     Wall-band points pass at full density,
  3. transforms the cloud into spot/odom at the scan stamp (leg odom TF),
  4. republishes as XYZ32 on /kiss_input (same stamp, frame spot/odom).
KISS then sees a near-static world and only tracks the slow leg-odom drift;
its pose output IS the map->spot/odom correction.
"""
import time
from collections import deque

import numpy as np
import rclpy
import tf2_ros
from rclpy.node import Node
from rclpy.qos import (HistoryPolicy, QoSProfile, ReliabilityPolicy)
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import Header


def voxel_decimate(pts: np.ndarray, voxel: float) -> np.ndarray:
    """One point per voxel cell — destroys the ring pattern, keeps the plane."""
    if pts.shape[0] == 0 or voxel <= 0:
        return pts
    keys = np.floor(pts / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx]


def transform_to_matrix(tf) -> np.ndarray:
    t = tf.transform.translation
    q = tf.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    M = np.eye(4)
    M[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    M[:3, 3] = [t.x, t.y, t.z]
    return M


class KissCloudPrep(Node):
    def __init__(self):
        super().__init__("kiss_cloud_prep")
        self.declare_parameter("input_topic", "/velodyne_points")
        self.declare_parameter("output_topic", "/kiss_input")
        self.declare_parameter("target_frame", "spot/odom")
        self.declare_parameter("min_range", 0.9)    # cull Spot's own body/legs
        self.declare_parameter("max_range", 30.0)   # far walls = better rotation constraint
        self.declare_parameter("tf_timeout_sec", 0.45)
        # z-bands in the BODY frame (z_body = z_velodyne + 0.1914, yaw-only
        # mount). Standing body center ~0.52 m above floor; bands have margin
        # for gait pitch/roll.
        self.declare_parameter("floor_z_max", -0.35)   # below this = floor band
        self.declare_parameter("ceiling_z_min", 1.6)   # above this = ceiling band
        self.declare_parameter("plane_voxel", 0.0)     # decimation cell for the bands
        # twist-based deskew: undo intra-scan rotation using leg-odom angular
        # velocity (the time field is dropped after reframe, so we must do it
        # here in the sensor frame). Targets the rotation slips (a 0.1 s scan
        # sweeps several deg during a spin). yaw mount keeps z aligned, so
        # omega_z is the same axis in body & sensor.
        self.declare_parameter("deskew_twist", True)
        self.declare_parameter("odom_topic", "/spot/odometry")
        # deskew angular-velocity source: "twist" = leg-odom omega_z (default,
        # original behavior); "imu" = BNO055 gyro omega_z (higher-rate, truer
        # during fast turns; uses the IMU's GOOD half — gyro — while the linear
        # term still comes from leg-odom velocity, since the BNO055 accel is too
        # noisy to integrate, see bno055/HANDOFF.md). omega_z about z only, and
        # the BNO055 is taped roughly flat on the velodyne so its z ~ sensor z;
        # imu_gyro_sign flips it if the mount inverts the axis (verify per §10
        # GYRO sign check before trusting).
        self.declare_parameter("deskew_source", "twist")
        self.declare_parameter("imu_topic", "/bno055/imu")
        self.declare_parameter("imu_gyro_sign", 1.0)

        self.input_topic = self.get_parameter("input_topic").value
        self.output_topic = self.get_parameter("output_topic").value
        self.target_frame = self.get_parameter("target_frame").value
        self.min_range = float(self.get_parameter("min_range").value)
        self.max_range = float(self.get_parameter("max_range").value)
        self.tf_timeout = float(self.get_parameter("tf_timeout_sec").value)
        self.floor_z_max = float(self.get_parameter("floor_z_max").value)
        self.ceiling_z_min = float(self.get_parameter("ceiling_z_min").value)
        self.plane_voxel = float(self.get_parameter("plane_voxel").value)
        self.deskew_twist = bool(self.get_parameter("deskew_twist").value)
        self.odom_topic = self.get_parameter("odom_topic").value
        self.deskew_source = str(self.get_parameter("deskew_source").value).lower()
        self.imu_topic = self.get_parameter("imu_topic").value
        self.imu_gyro_sign = float(self.get_parameter("imu_gyro_sign").value)
        # master deskew enable (back-compat: deskew_twist=False disables it)
        self.deskew_on = self.deskew_twist
        if self.deskew_source not in ("twist", "imu"):
            self.get_logger().warn(
                f"unknown deskew_source '{self.deskew_source}', falling back to 'twist'")
            self.deskew_source = "twist"

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=5)
        self.sub = self.create_subscription(PointCloud2, self.input_topic, self._on_cloud, qos)
        self.pub = self.create_publisher(PointCloud2, self.output_topic, qos)

        # latest body twist for deskew (omega_z; vx,vy in body frame). The
        # linear term (vx,vy) ALWAYS comes from leg odom; omega_z comes from
        # leg odom (deskew_source=twist) or the BNO055 gyro (deskew_source=imu).
        self._omega_z = 0.0
        self._vx = 0.0
        self._vy = 0.0
        if self.deskew_on:
            from nav_msgs.msg import Odometry
            self.create_subscription(Odometry, self.odom_topic, self._on_odom, 20)
            if self.deskew_source == "imu":
                from sensor_msgs.msg import Imu
                imu_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                     history=HistoryPolicy.KEEP_LAST, depth=20)
                self.create_subscription(Imu, self.imu_topic, self._on_imu, imu_qos)
                self.get_logger().info(
                    f"deskew omega_z from IMU gyro {self.imu_topic} "
                    f"(sign {self.imu_gyro_sign:+.0f}); linear term from {self.odom_topic}")

        # NON-BLOCKING design: the cloud callback only queues. A fast timer
        # retries the at-stamp TF (zero-timeout check) until it arrives or the
        # cloud ages out. Blocking waits inside a callback would starve this
        # node's own TF subscription (single-threaded executor) so the
        # transform could never arrive during the wait.
        self._pending: deque = deque(maxlen=4)
        self.create_timer(0.02, self._drain)

        self._n_out = 0
        self._n_tf_fallback = 0
        self.create_timer(5.0, self._stats)
        self.get_logger().info(
            f"{self.input_topic} -> range [{self.min_range}, {self.max_range}] m "
            f"-> {self.target_frame} -> {self.output_topic}")

    def _stats(self):
        bands = getattr(self, "_band_counts", None)
        extra = (f", last bands wall/floor/ceil={bands[0]}/{bands[1]}/{bands[2]} (pre-decimation)"
                 if bands else "")
        proc = getattr(self, "_proc_ms", None)
        ptxt = f", last process={proc:.0f}ms" if proc is not None else ""
        dups = getattr(self, "_n_dup", 0)
        self.get_logger().info(
            f"published {self._n_out} clouds (dropped, no TF at stamp: {self._n_tf_fallback}, "
            f"dups skipped: {dups}){extra}{ptxt}")

    def _on_cloud(self, msg: PointCloud2):
        # dedup: the stream has carried duplicate publishers before — a
        # repeated stamp is the same scan again, skip it
        s = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if s == getattr(self, "_last_stamp", None):
            self._n_dup = getattr(self, "_n_dup", 0) + 1
            return
        self._last_stamp = s
        self._pending.append((msg, time.monotonic()))

    def _drain(self):
        while self._pending:
            msg, t_arrival = self._pending[0]
            try:
                ok = self.tf_buffer.can_transform(
                    self.target_frame, msg.header.frame_id,
                    rclpy.time.Time.from_msg(msg.header.stamp))
            except Exception as e:
                self.get_logger().error(f"can_transform raised: {e}")
                ok = False
            if ok:
                self._pending.popleft()
                t0 = time.monotonic()
                self._process(msg)
                self._proc_ms = (time.monotonic() - t0) * 1000.0
                continue
            # TF not there yet — retry next tick unless we've waited too long.
            # Age by ARRIVAL (wall) time, NOT header stamp: stamps lie far in
            # the past during bag replay.
            age = time.monotonic() - t_arrival
            if age > self.tf_timeout:
                self._pending.popleft()
                self._n_tf_fallback += 1
                try:
                    self.tf_buffer.lookup_transform(
                        self.target_frame, msg.header.frame_id,
                        rclpy.time.Time.from_msg(msg.header.stamp))
                    reason = "can_transform false but lookup OK?!"
                except Exception as e:
                    reason = str(e)
                self.get_logger().warn(f"dropping cloud after {age:.2f}s wait: {reason}",
                                       throttle_duration_sec=5.0)
                continue
            break

    def _on_odom(self, msg) -> None:
        # linear term always from leg odom; omega_z only if the source is twist
        self._vx = msg.twist.twist.linear.x
        self._vy = msg.twist.twist.linear.y
        if self.deskew_source == "twist":
            self._omega_z = msg.twist.twist.angular.z

    def _on_imu(self, msg) -> None:
        # BNO055 gyro z (rad/s) as the deskew angular velocity. Sign-flippable
        # for the tape mount; z aligned with the sensor spin axis.
        self._omega_z = self.imu_gyro_sign * msg.angular_velocity.z

    def _process(self, msg: PointCloud2):
        # mixed-dtype velodyne fields (u16 ring) break read_points_numpy
        fields = ("x", "y", "z", "time") if self.deskew_on else ("x", "y", "z")
        try:
            arr = pc2.read_points(msg, field_names=fields, skip_nans=True)
            pts = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64)
        except Exception as e:
            self.get_logger().warn(f"read_points failed: {e}", throttle_duration_sec=5.0)
            return
        if pts.shape[0] == 0:
            return

        # twist-based deskew: rotate each point by omega_z * tau about z (and a
        # small linear correction) to undo intra-scan motion. tau<=0 (sec rel
        # to scan end). omega_z shared body/sensor (yaw mount). Only meaningful
        # while turning; cheap no-op when still.
        if self.deskew_on and abs(self._omega_z) > 0.05:
            tau = np.asarray(arr["time"], dtype=np.float64)
            theta = self._omega_z * tau
            c, s = np.cos(theta), np.sin(theta)
            x0, y0 = pts[:, 0].copy(), pts[:, 1].copy()
            pts[:, 0] = c * x0 - s * y0
            pts[:, 1] = s * x0 + c * y0
            # linear term (body v -> sensor frame via -36 deg yaw mount), small
            vsx = 0.809017 * self._vx + 0.587785 * self._vy
            vsy = -0.587785 * self._vx + 0.809017 * self._vy
            pts[:, 0] += vsx * tau
            pts[:, 1] += vsy * tau

        # range filter in the SENSOR frame
        r = np.linalg.norm(pts, axis=1)
        pts = pts[(r >= self.min_range) & (r <= self.max_range)]
        if pts.shape[0] == 0:
            return

        # ring-killer: decimate the sensor-locked floor/ceiling ring bands,
        # keep the wall band at full density (z_body = z_velodyne + 0.1914)
        z_body = pts[:, 2] + 0.1914
        floor_m = z_body <= self.floor_z_max
        ceil_m = z_body >= self.ceiling_z_min
        wall_m = ~(floor_m | ceil_m)
        self._band_counts = (int(wall_m.sum()), int(floor_m.sum()), int(ceil_m.sum()))
        pts = np.vstack([
            pts[wall_m],
            voxel_decimate(pts[floor_m], self.plane_voxel),
            voxel_decimate(pts[ceil_m], self.plane_voxel),
        ])
        if pts.shape[0] == 0:
            return

        # reframe into leg-odom at the scan stamp (availability already
        # checked in _drain; NO latest-fallback — a stale pose during rotation
        # mis-frames the scan and poisons KISS's local map)
        try:
            tf = self.tf_buffer.lookup_transform(
                self.target_frame, msg.header.frame_id, msg.header.stamp)
        except Exception as e:
            self._n_tf_fallback += 1
            self.get_logger().warn(f"dropping cloud, TF raced away: {e}",
                                   throttle_duration_sec=5.0)
            return

        M = transform_to_matrix(tf)
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1))])
        out = (M @ pts_h.T).T[:, :3].astype(np.float32)

        header = Header(stamp=msg.header.stamp, frame_id=self.target_frame)
        self.pub.publish(pc2.create_cloud_xyz32(header, out))
        self._n_out += 1


def main():
    rclpy.init()
    node = KissCloudPrep()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
