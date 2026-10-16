#!/usr/bin/env python3
"""
Bridge FAST-LIO2 odometry into the spot TF tree as the map -> spot/odom correction.

FAST-LIO publishes /Odometry with pose T(camera_init -> body), where its `body`
is the IMU frame. Spot's IMU data is expressed in body axes (the hardware
interface's "mounting link"), so FAST-LIO's body ≈ spot/body and camera_init is
a gravity-aligned world frame fixed at init. We treat camera_init as `map` and
publish the same correction slam_toolbox would — but 6DOF and at scan rate:

    T(map -> spot/odom) = T(map -> spot/body) . T(spot/odom -> spot/body)^-1

The spot_driver keeps owning spot/odom -> spot/body (single-parent TF respected),
and the existing pointcloud_merger / cloud_assembler inherit full 6DOF correction
with zero changes. Same pattern as cuvslam_odometry.py.

A keepalive timer re-broadcasts the last correction with a fresh stamp if
FAST-LIO output stalls, so downstream TF lookups don't go stale.
"""

from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from geometry_msgs.msg import TransformStamped
import tf2_ros


def level_rotation(g: np.ndarray) -> np.ndarray:
    """3x3 rotation sending unit vector g (gravity 'up' in the source frame) to +Z,
    leaving yaw about Z free (minimal Rodrigues rotation)."""
    g = g / np.linalg.norm(g)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(g, z)
    s = float(np.linalg.norm(v))
    c = float(np.dot(g, z))
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))


def pose_to_matrix(p) -> np.ndarray:
    q = p.orientation
    t = p.position
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = [t.x, t.y, t.z]
    return T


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


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> quaternion (x, y, z, w)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


class FastlioToTf(Node):
    def __init__(self):
        super().__init__("fastlio_to_tf")

        self.declare_parameter("odom_topic", "/Odometry")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("odom_frame", "spot/odom")
        self.declare_parameter("body_frame", "spot/body")
        self.declare_parameter("tf_timeout_sec", 0.2)
        # re-broadcast last correction if FAST-LIO stalls longer than this
        self.declare_parameter("keepalive_sec", 0.5)
        # Gravity-leveling (opt-in; FAST-LIO only). FAST-LIO's world frame is the
        # tilted INITIAL IMU frame, so horizontal motion leaks into Z. When on, we
        # average the accel at startup (robot still) to find the mount's gravity-up
        # and left-multiply map->odom by the rotation sending it to +Z. OFF by
        # default so leg/kissicp/genz (already leg-leveled) are untouched.
        self.declare_parameter("level_from_imu", False)
        self.declare_parameter("imu_topic", "/bno055/imu")
        self.declare_parameter("level_min_samples", 150)

        self.odom_topic: str = self.get_parameter("odom_topic").value
        self.map_frame: str = self.get_parameter("map_frame").value
        self.odom_frame: str = self.get_parameter("odom_frame").value
        self.body_frame: str = self.get_parameter("body_frame").value
        self.tf_timeout = float(self.get_parameter("tf_timeout_sec").value)
        self.keepalive = float(self.get_parameter("keepalive_sec").value)
        self.level_from_imu = bool(self.get_parameter("level_from_imu").value)
        self.imu_topic = self.get_parameter("imu_topic").value
        self.level_min_samples = int(self.get_parameter("level_min_samples").value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # leveling state: self.L left-multiplies every map->odom; identity until armed
        self.L = np.eye(4)
        self._g_sum = np.zeros(3)
        self._g_n = 0
        self._leveled = not self.level_from_imu
        if self.level_from_imu:
            self.imu_sub = self.create_subscription(Imu, self.imu_topic, self._on_imu, 50)
            self.get_logger().info(
                f"gravity-leveling ON: averaging {self.level_min_samples} samples of "
                f"{self.imu_topic} (keep robot still at startup)")

        # Start from an IDENTITY correction so the map frame exists (and RViz
        # renders the robot model) before the first odometry arrives. The
        # keepalive timer broadcasts it until real corrections take over.
        self._last_map_from_odom: Optional[np.ndarray] = np.eye(4)
        self._last_msg_time = None
        self._count = 0

        self.sub = self.create_subscription(Odometry, self.odom_topic, self._on_odom, 20)
        # keepalive stamps with WALL time — correct live, but poisons TF
        # buffers during bag replay (everything bag-stamped becomes
        # TF_OLD_DATA). keepalive_sec:=0 disables it for offline runs.
        if self.keepalive > 0:
            self.create_timer(self.keepalive, self._keepalive)
        self.create_timer(5.0, self._stats)

        self.get_logger().info(
            f"bridging {self.odom_topic} -> TF {self.map_frame}->{self.odom_frame} "
            f"(body={self.body_frame})")

    def _on_odom(self, msg: Odometry) -> None:
        map_from_body = pose_to_matrix(msg.pose.pose)
        stamp = msg.header.stamp
        # NON-BLOCKING lookups: a blocking timeout inside the callback would
        # self-deadlock the single-threaded executor (TF sub can't run during
        # the wait). The odometry stamp is ~100 ms old by the time it arrives,
        # so the at-stamp odom->body TF is virtually always already buffered.
        try:
            tf_ob = self.tf_buffer.lookup_transform(
                self.odom_frame, self.body_frame, stamp)
        except Exception:
            try:
                tf_ob = self.tf_buffer.lookup_transform(
                    self.odom_frame, self.body_frame, rclpy.time.Time())
            except Exception as e:
                self.get_logger().warn(
                    f"TF {self.odom_frame}<-{self.body_frame} lookup failed: {e}",
                    throttle_duration_sec=5.0)
                return
        odom_from_body = transform_to_matrix(tf_ob)
        map_from_odom = self.L @ (map_from_body @ np.linalg.inv(odom_from_body))
        self._last_map_from_odom = map_from_odom
        self._last_msg_time = self.get_clock().now()
        self._count += 1
        self._broadcast(map_from_odom, stamp)

    def _on_imu(self, msg: Imu) -> None:
        if self._leveled:
            return
        a = msg.linear_acceleration
        self._g_sum += np.array([a.x, a.y, a.z])
        self._g_n += 1
        if self._g_n >= self.level_min_samples:
            g = self._g_sum / self._g_n
            n = float(np.linalg.norm(g))
            if 8.0 < n < 12.0:  # sane gravity -> arm leveling
                self.L[:3, :3] = level_rotation(g)
                self._leveled = True
                tilt = np.degrees(np.arccos(min(1.0, abs(g[2]) / n)))
                self.get_logger().info(
                    f"gravity-leveling armed from {self._g_n} samples: "
                    f"up=[{g[0]/n:.3f},{g[1]/n:.3f},{g[2]/n:.3f}] mount tilt ~{tilt:.1f} deg")
            else:  # robot was moving / bad window -> reset and retry
                self._g_sum[:] = 0.0
                self._g_n = 0

    def _broadcast(self, M: np.ndarray, stamp) -> None:
        q = matrix_to_quat(M[:3, :3])
        t = M[:3, 3]
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.map_frame
        tf.child_frame_id = self.odom_frame
        tf.transform.translation.x = float(t[0])
        tf.transform.translation.y = float(t[1])
        tf.transform.translation.z = float(t[2])
        tf.transform.rotation.x = float(q[0])
        tf.transform.rotation.y = float(q[1])
        tf.transform.rotation.z = float(q[2])
        tf.transform.rotation.w = float(q[3])
        self.tf_broadcaster.sendTransform(tf)

    def _keepalive(self) -> None:
        if self._last_map_from_odom is None:
            return
        if self._last_msg_time is None:
            # no odometry yet: keep the identity correction alive
            self._broadcast(self._last_map_from_odom, self.get_clock().now().to_msg())
            return
        age = (self.get_clock().now() - self._last_msg_time).nanoseconds * 1e-9
        if age > self.keepalive:
            self._broadcast(self._last_map_from_odom, self.get_clock().now().to_msg())

    def _stats(self) -> None:
        if self._last_map_from_odom is not None:
            t = self._last_map_from_odom[:3, 3]
            self.get_logger().info(
                f"fastlio_to_tf: {self._count} odom msgs, map->odom t=[{t[0]:.2f},{t[1]:.2f},{t[2]:.2f}]")
        else:
            self.get_logger().info("fastlio_to_tf: waiting for FAST-LIO /Odometry ...",
                                   throttle_duration_sec=10.0)


def main():
    rclpy.init()
    node = FastlioToTf()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
