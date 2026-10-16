#!/usr/bin/env python3
"""
Bridge Boston Dynamics GraphNav localization into the spot TF tree as the
map -> spot/odom correction. Mirrors fastlio_to_tf.py exactly, but consumes
spot_driver's /graph_nav/body_pose (PoseStamped = seed_tform_body) instead of
a nav_msgs/Odometry.

spot_driver is launched with publish_graph_nav_pose:=true, which publishes
/graph_nav/body_pose + TF graph_nav_map -> spot/body from
GraphNavClient.get_localization_state(). We add a static identity
map -> graph_nav_map and compose:

    T(map -> spot/odom) = T(seed -> body) . T(spot/odom -> spot/body)^-1

so map == graph_nav seed frame. The existing pointcloud_merger /
cloud_assembler / nvblox then inherit BD's full 6DOF localization with
zero changes. Same pattern as every other odom_source.

If the robot is not yet localized, the pose callback no-ops (logs throttled)
until GraphNav publishes a valid seed_tform_body.

A keepalive timer re-broadcasts the last correction with a fresh stamp so
downstream TF lookups do not go stale; set keepalive_sec:=0 to disable
(useful for bag replay).
"""

from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, TransformStamped
import tf2_ros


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


class GraphnavOdometry(Node):
    def __init__(self):
        super().__init__("graphnav_odometry")

        self.declare_parameter("pose_topic", "/graph_nav/body_pose")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("odom_frame", "spot/odom")
        self.declare_parameter("body_frame", "spot/body")
        self.declare_parameter("tf_timeout_sec", 0.2)
        self.declare_parameter("keepalive_sec", 0.5)

        self.pose_topic: str = self.get_parameter("pose_topic").value
        self.map_frame: str = self.get_parameter("map_frame").value
        self.odom_frame: str = self.get_parameter("odom_frame").value
        self.body_frame: str = self.get_parameter("body_frame").value
        self.tf_timeout = float(self.get_parameter("tf_timeout_sec").value)
        self.keepalive = float(self.get_parameter("keepalive_sec").value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        self._last_map_from_odom: Optional[np.ndarray] = np.eye(4)
        self._last_msg_time = None
        self._count = 0
        self._not_localized_warned = False

        self.sub = self.create_subscription(PoseStamped, self.pose_topic, self._on_pose, 20)
        if self.keepalive > 0:
            self.create_timer(self.keepalive, self._keepalive)
        self.create_timer(5.0, self._stats)

        self.get_logger().info(
            f"bridging {self.pose_topic} -> TF {self.map_frame}->{self.odom_frame} "
            f"(body={self.body_frame})")

    def _on_pose(self, msg: PoseStamped) -> None:
        # GraphNav publishes a zero pose when not localized; skip until a real
        # seed_tform_body arrives.
        if (msg.pose.position.x == 0.0 and msg.pose.position.y == 0.0
                and msg.pose.position.z == 0.0
                and msg.pose.orientation.x == 0.0 and msg.pose.orientation.y == 0.0
                and msg.pose.orientation.z == 0.0 and msg.pose.orientation.w == 0.0):
            if not self._not_localized_warned:
                self.get_logger().warn(
                    "GraphNav not localized yet (zero pose); waiting for seed_tform_body...",
                    throttle_duration_sec=10.0)
                self._not_localized_warned = True
            return
        self._not_localized_warned = False

        map_from_body = pose_to_matrix(msg.pose)
        stamp = msg.header.stamp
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
        map_from_odom = map_from_body @ np.linalg.inv(odom_from_body)
        self._last_map_from_odom = map_from_odom
        self._last_msg_time = self.get_clock().now()
        self._count += 1
        self._broadcast(map_from_odom, stamp)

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
            self._broadcast(self._last_map_from_odom, self.get_clock().now().to_msg())
            return
        age = (self.get_clock().now() - self._last_msg_time).nanoseconds * 1e-9
        if age > self.keepalive:
            self._broadcast(self._last_map_from_odom, self.get_clock().now().to_msg())

    def _stats(self) -> None:
        if self._last_map_from_odom is not None and self._count > 0:
            t = self._last_map_from_odom[:3, 3]
            self.get_logger().info(
                f"graphnav_odometry: {self._count} poses, map->odom t=[{t[0]:.2f},{t[1]:.2f},{t[2]:.2f}]")
        else:
            self.get_logger().info("graphnav_odometry: waiting for GraphNav localization...",
                                   throttle_duration_sec=10.0)


def main():
    rclpy.init()
    node = GraphnavOdometry()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
