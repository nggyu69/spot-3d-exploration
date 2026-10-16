#!/usr/bin/env python3
"""
Accumulates point clouds into a single 3D map by transforming each
incoming cloud into a stable accumulation frame (default: `spot/odom`)
and voxel-deduping into a running buffer. On publish, the entire buffer
is re-projected into the map frame using the LATEST `map ← spot/odom`
from slam_toolbox.

Two design decisions worth knowing about:

1. Accumulate in spot/odom (not map). The spot driver publishes
   `spot/odom → spot/body` at ~24 Hz; the relationship is internally
   consistent at any given moment (it just drifts vs. ground truth over
   time). slam_toolbox publishes `map → spot/odom` only when it processes
   a Velodyne-derived scan (~3 Hz). If we accumulate directly into map
   using the cloud's stamp, every point captured between two slam_toolbox
   keyframes inherits the accumulated odom drift since the last keyframe,
   and the points stay frozen there. Accumulating in spot/odom and
   re-projecting with the LATEST `map ← spot/odom` lets slam_toolbox's
   subsequent corrections flow through to the whole buffer.

2. Skip accumulation during fast rotation. The above doesn't fix per-scan
   yaw drift between keyframes — it only fixes inter-keyframe coherence.
   For a rotating quadruped with kinematic-odom yaw error, that per-scan
   drift becomes visible as duplicated walls at depth-cam range. We
   subscribe to /spot/odometry, watch twist.angular.z, and just drop
   clouds when the body is spinning faster than `max_angular_velocity`.
   Set the threshold to 0 to disable.
"""

import time
from collections import deque
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Header

import tf2_ros


def transform_to_matrix(t: TransformStamped) -> np.ndarray:
    q = t.transform.rotation
    p = t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def voxel_downsample(pts: np.ndarray, leaf: float) -> np.ndarray:
    if leaf <= 0 or pts.size == 0:
        return pts
    ix = np.floor(pts[:, :3] / leaf).astype(np.int64)
    keys = (
        ix[:, 0].astype(np.uint64) * np.uint64(73856093)
        ^ ix[:, 1].astype(np.uint64) * np.uint64(19349663)
        ^ ix[:, 2].astype(np.uint64) * np.uint64(83492791)
    )
    _, idx = np.unique(keys, return_index=True)
    return pts[idx]


class CloudAssembler(Node):
    def __init__(self):
        super().__init__("cloud_assembler")

        self.declare_parameter("input_topic", "/spot/merged_cloud")
        self.declare_parameter("output_topic", "/spot/assembled_cloud_3d")
        self.declare_parameter("map_frame", "map")
        # Stable frame to accumulate into. spot/odom drifts vs. ground
        # truth but is internally consistent between slam_toolbox
        # corrections — see file docstring.
        self.declare_parameter("accumulation_frame", "spot/odom")
        self.declare_parameter("publish_rate", 1.0)
        self.declare_parameter("voxel_size", 0.05)
        self.declare_parameter("max_points", 5_000_000)
        self.declare_parameter("tf_timeout_sec", 0.5)
        # Dedup the running buffer every N inputs (1 = every input, costly
        # for very fast inputs; 5 = lighter)
        self.declare_parameter("dedup_every_n_inputs", 5)
        # Fast-rotation guard. When |angular.z| from /spot/odometry
        # exceeds this (rad/s), skip cloud accumulation. 0 disables.
        self.declare_parameter("max_angular_velocity", 0.5)
        self.declare_parameter("odom_topic", "/spot/odometry")

        self.input_topic: str = self.get_parameter("input_topic").value
        self.output_topic: str = self.get_parameter("output_topic").value
        self.map_frame: str = self.get_parameter("map_frame").value
        self.accumulation_frame: str = self.get_parameter("accumulation_frame").value
        self.publish_rate = float(self.get_parameter("publish_rate").value)
        self.voxel_size = float(self.get_parameter("voxel_size").value)
        self.max_points = int(self.get_parameter("max_points").value)
        self.tf_timeout = float(self.get_parameter("tf_timeout_sec").value)
        self.dedup_every = max(1, int(self.get_parameter("dedup_every_n_inputs").value))
        self.max_angular_velocity = float(self.get_parameter("max_angular_velocity").value)
        self.odom_topic: str = self.get_parameter("odom_topic").value

        self._latest_angular_speed = 0.0
        self._skipped_for_rotation = 0

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self._buffer: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._inputs_since_dedup = 0

        qos_in = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        # TRANSIENT_LOCAL so RViz subscribers get the latest assembled cloud
        # on connect — useful since publish rate is low (1 Hz default).
        qos_out = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.sub = self.create_subscription(
            PointCloud2, self.input_topic, self._on_cloud, qos_profile=qos_in,
        )
        # Odometry subscription for fast-rotation guard. Spot driver
        # publishes /spot/odometry as RELIABLE; default QoS works.
        if self.max_angular_velocity > 0:
            self.sub_odom = self.create_subscription(
                Odometry, self.odom_topic, self._on_odom, 10,
            )

        self.pub = self.create_publisher(PointCloud2, self.output_topic, qos_profile=qos_out)

        # NON-BLOCKING at-stamp accumulation: the cloud callback only queues;
        # a fast timer retries the at-stamp TF until available or aged out.
        # A blocking lookup_transform(timeout) inside a callback self-deadlocks
        # the single-threaded executor (the TF sub can't run during the wait),
        # so it always burned the timeout and fell back to the LATEST
        # transform — baking scans with corrections from the wrong moment
        # (the source of the smeared 6DOF maps and the old rotation "fan").
        self._pending: deque = deque(maxlen=6)
        self._n_aged_out = 0
        self._last_in_stamp = None
        self.create_timer(0.02, self._drain)

        period = 1.0 / max(self.publish_rate, 0.1)
        self.create_timer(period, self._publish)

        self.get_logger().info(
            f"assembling {self.input_topic} → {self.output_topic} "
            f"(accumulate in {self.accumulation_frame}, publish in {self.map_frame}, "
            f"voxel={self.voxel_size} m, publish={self.publish_rate} Hz, "
            f"max_omega={self.max_angular_velocity} rad/s)"
        )

    def _lookup_tf(self, target: str, source: str, stamp) -> Optional[np.ndarray]:
        try:
            tf = self.tf_buffer.lookup_transform(
                target, source, stamp,
                timeout=rclpy.duration.Duration(seconds=self.tf_timeout),
            )
        except (tf2_ros.LookupException, tf2_ros.ExtrapolationException, tf2_ros.ConnectivityException):
            try:
                tf = self.tf_buffer.lookup_transform(
                    target, source, rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=self.tf_timeout),
                )
            except Exception as e:
                self.get_logger().warn(
                    f"TF lookup {target}←{source} failed: {e}",
                    throttle_duration_sec=5.0,
                )
                return None
        return transform_to_matrix(tf)

    def _on_odom(self, msg: Odometry) -> None:
        self._latest_angular_speed = abs(msg.twist.twist.angular.z)

    def _on_cloud(self, msg: PointCloud2) -> None:
        # Skip during fast rotation — TF cadence can't keep up and points
        # would land at duplicated yaws ("fan" artifact at depth-cam range).
        if (
            self.max_angular_velocity > 0
            and self._latest_angular_speed > self.max_angular_velocity
        ):
            self._skipped_for_rotation += 1
            if self._skipped_for_rotation % 30 == 1:
                self.get_logger().info(
                    f"skipping cloud (|omega|={self._latest_angular_speed:.2f} > "
                    f"{self.max_angular_velocity:.2f} rad/s); total skipped: "
                    f"{self._skipped_for_rotation}"
                )
            return
        # dedup repeated stamps (duplicate upstream publishers have happened)
        s = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if s == self._last_in_stamp:
            return
        self._last_in_stamp = s
        self._pending.append((msg, time.monotonic()))

    def _drain(self) -> None:
        while self._pending:
            msg, t_arrival = self._pending[0]
            try:
                ok = self.tf_buffer.can_transform(
                    self.accumulation_frame, msg.header.frame_id,
                    rclpy.time.Time.from_msg(msg.header.stamp))
            except Exception:
                ok = False
            if ok:
                self._pending.popleft()
                self._accumulate(msg)
                continue
            # age by ARRIVAL time (header stamps lie during bag replay)
            if time.monotonic() - t_arrival > self.tf_timeout:
                self._pending.popleft()
                self._n_aged_out += 1
                self.get_logger().warn(
                    f"dropping cloud, no at-stamp TF (total {self._n_aged_out})"
                    " — NOT falling back to latest, that bakes wrong poses",
                    throttle_duration_sec=5.0)
                continue
            break

    def _accumulate(self, msg: PointCloud2) -> None:
        # Transform cloud into the accumulation frame at the cloud's own
        # stamp (availability guaranteed by _drain).
        try:
            tf = self.tf_buffer.lookup_transform(
                self.accumulation_frame, msg.header.frame_id,
                rclpy.time.Time.from_msg(msg.header.stamp))
            M = transform_to_matrix(tf)
        except Exception as e:
            self.get_logger().warn(f"TF raced away: {e}", throttle_duration_sec=5.0)
            return

        try:
            pts = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        except Exception as e:
            self.get_logger().warn(f"read_points failed: {e}", throttle_duration_sec=5.0)
            return

        if pts.size == 0:
            return

        pts = pts.reshape(-1, 3).astype(np.float64)
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        xformed = (M @ pts_h.T).T[:, :3].astype(np.float32)

        self._buffer = np.vstack([self._buffer, xformed]) if self._buffer.size else xformed
        self._inputs_since_dedup += 1

        if self._inputs_since_dedup >= self.dedup_every:
            self._inputs_since_dedup = 0
            if self.voxel_size > 0:
                self._buffer = voxel_downsample(self._buffer, self.voxel_size)
            if self._buffer.shape[0] > self.max_points:
                idx = np.random.choice(self._buffer.shape[0], self.max_points, replace=False)
                self._buffer = self._buffer[idx]

    def _publish(self) -> None:
        if self._buffer.size == 0:
            return

        # Re-project the entire buffer into map frame using the LATEST
        # slam_toolbox correction. Loop closures and ongoing pose updates
        # flow through automatically.
        M = self._lookup_tf(self.map_frame, self.accumulation_frame, rclpy.time.Time())
        if M is None:
            return

        pts_h = np.hstack([
            self._buffer,
            np.ones((self._buffer.shape[0], 1), dtype=np.float32),
        ]).astype(np.float64)
        pts_map = (M @ pts_h.T).T[:, :3].astype(np.float32)

        header = Header()
        header.frame_id = self.map_frame
        header.stamp = self.get_clock().now().to_msg()
        out = pc2.create_cloud_xyz32(header, pts_map.tolist())
        self.pub.publish(out)


def main():
    rclpy.init()
    node = CloudAssembler()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
