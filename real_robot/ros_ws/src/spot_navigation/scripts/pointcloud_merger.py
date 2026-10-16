#!/usr/bin/env python3
"""
Subscribes to N PointCloud2 topics, fuses them into one cloud expressed
in `target_frame` at a single common merge time, and republishes.

Why the two-stage transform via `intermediate_frame` (default spot/odom):
Each input arrives at its own timestamp t_i, and the robot body has
moved between t_i values. If we just transform every input into spot/body
@ t_i and stamp the merged output with one time T, every input describes
the scene as it appeared from a slightly different body pose — RTAB-Map
then looks up odom→body @ T and sees a mismatch on every match, which
manifests as steady ICP drift (orientation rolling, walls duplicating).

The fix is to route each cloud through a stable frame (spot/odom doesn't
move when the robot does) and then back into the target frame at one
chosen merge time, so all input points end up describing the scene from
one consistent pose. The output is stamped with that merge time.

Implementation note: transforms are applied via a precomputed 4x4 matrix
(numpy matmul) rather than tf2_sensor_msgs.do_transform_cloud, because
do_transform_cloud iterates the full PC2 binary at Python speed — too
slow for 5 depth clouds at ~15 Hz.
"""

from typing import Dict, List

import numpy as np
from scipy.spatial import cKDTree
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import Header

import tf2_ros


# Substring used to detect depth-cam sources by topic name.
# Spot driver publishes them as /spot/depth_registered/<cam>/points.
DEPTH_TOPIC_MARKER = "depth_registered"


def radius_outlier_removal(pts: np.ndarray, radius: float, min_neighbors: int) -> np.ndarray:
    """Drop points whose neighborhood within `radius` has fewer than
    `min_neighbors` points (self-inclusive). Kills isolated speckle noise.
    Returns the filtered points (may be empty)."""
    if radius <= 0 or min_neighbors <= 1 or pts.shape[0] < min_neighbors:
        return pts
    tree = cKDTree(pts[:, :3])
    counts = tree.query_ball_point(pts[:, :3], r=radius, return_length=True)
    return pts[counts >= min_neighbors]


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
    # Pack three int coords into one int key (Cantor-like hash; collisions
    # only matter for downsampling, not correctness)
    keys = (
        ix[:, 0].astype(np.uint64) * np.uint64(73856093)
        ^ ix[:, 1].astype(np.uint64) * np.uint64(19349663)
        ^ ix[:, 2].astype(np.uint64) * np.uint64(83492791)
    )
    _, idx = np.unique(keys, return_index=True)
    return pts[idx]


class PointCloudMerger(Node):
    def __init__(self):
        super().__init__("pointcloud_merger")

        self.declare_parameter("input_topics", [
            "/spot/velodyne/points",
            "/spot/depth_registered/frontleft/points",
            "/spot/depth_registered/frontright/points",
            "/spot/depth_registered/left/points",
            "/spot/depth_registered/right/points",
            "/spot/depth_registered/back/points",
        ])
        self.declare_parameter("output_topic", "/spot/merged_cloud")
        self.declare_parameter("target_frame", "spot/body")
        # Stable intermediate frame for two-stage transform — must NOT move
        # with the robot. spot/odom drifts slowly but is stationary between
        # consecutive scans, which is what matters here.
        self.declare_parameter("intermediate_frame", "spot/odom")
        self.declare_parameter("publish_rate", 10.0)
        self.declare_parameter("source_voxel_size", 0.05)
        self.declare_parameter("output_voxel_size", 0.05)
        self.declare_parameter("max_range", 8.0)
        self.declare_parameter("min_range", 0.3)
        self.declare_parameter("min_z", -1.0)
        self.declare_parameter("max_z", 2.0)
        self.declare_parameter("tf_timeout_sec", 0.2)
        self.declare_parameter("stale_threshold_sec", 1.0)
        # Per-sensor 3D range caps applied in the SOURCE (sensor) frame
        # before transform. Depth cams produce through-wall / multipath
        # rogues at long ranges; capping at ~4 m kills most of them.
        # 0 = use the post-transform max_range only.
        self.declare_parameter("depth_max_range", 4.0)
        self.declare_parameter("velodyne_max_range", 0.0)  # 0 = unrestricted in source frame
        # Radius Outlier Removal on depth-cam clouds only (Velodyne is
        # already clean; ROR is wasted CPU there).
        self.declare_parameter("ror_enabled", True)
        self.declare_parameter("ror_radius", 0.15)
        self.declare_parameter("ror_min_neighbors", 4)

        self.input_topics: List[str] = list(self.get_parameter("input_topics").value)
        self.output_topic: str = self.get_parameter("output_topic").value
        self.target_frame: str = self.get_parameter("target_frame").value
        self.intermediate_frame: str = self.get_parameter("intermediate_frame").value
        self.publish_rate = float(self.get_parameter("publish_rate").value)
        self.source_voxel = float(self.get_parameter("source_voxel_size").value)
        self.output_voxel = float(self.get_parameter("output_voxel_size").value)
        self.max_range = float(self.get_parameter("max_range").value)
        self.min_range = float(self.get_parameter("min_range").value)
        self.min_z = float(self.get_parameter("min_z").value)
        self.max_z = float(self.get_parameter("max_z").value)
        self.tf_timeout = float(self.get_parameter("tf_timeout_sec").value)
        self.stale_threshold = float(self.get_parameter("stale_threshold_sec").value)
        self.depth_max_range = float(self.get_parameter("depth_max_range").value)
        self.velodyne_max_range = float(self.get_parameter("velodyne_max_range").value)
        self.ror_enabled = bool(self.get_parameter("ror_enabled").value)
        self.ror_radius = float(self.get_parameter("ror_radius").value)
        self.ror_min_neighbors = int(self.get_parameter("ror_min_neighbors").value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self._latest: Dict[str, PointCloud2] = {}

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        for topic in self.input_topics:
            self.create_subscription(
                PointCloud2,
                topic,
                lambda msg, t=topic: self._on_cloud(t, msg),
                qos_profile=qos,
            )

        self.pub = self.create_publisher(PointCloud2, self.output_topic, qos)

        period = 1.0 / max(self.publish_rate, 0.1)
        self.create_timer(period, self._tick)

        self.get_logger().info(
            f"merging {len(self.input_topics)} clouds → {self.output_topic} "
            f"(frame={self.target_frame}, rate={self.publish_rate} Hz, "
            f"voxel={self.source_voxel}/{self.output_voxel} m)"
        )

    def _on_cloud(self, topic: str, msg: PointCloud2) -> None:
        self._latest[topic] = msg

    def _lookup_tf(self, target: str, source: str, stamp) -> np.ndarray:
        """Lookup transform target←source at `stamp`, fall back to latest
        if extrapolation/lookup fails. NON-BLOCKING (zero timeout): a
        blocking wait inside a callback self-deadlocks the single-threaded
        executor — the TF sub can't run during the wait, so it always burned
        the timeout. _tick pre-checks availability and skips instead."""
        try:
            tf = self.tf_buffer.lookup_transform(target, source, stamp)
        except (tf2_ros.LookupException, tf2_ros.ExtrapolationException, tf2_ros.ConnectivityException):
            tf = self.tf_buffer.lookup_transform(target, source, rclpy.time.Time())
        return transform_to_matrix(tf)

    def _tick(self) -> None:
        if not self._latest:
            return

        now = self.get_clock().now()
        now_sec = now.nanoseconds * 1e-9

        # Decide the merge time: latest valid input stamp. All points will
        # be re-expressed as if observed from the body pose at this moment.
        stamps = []
        for msg in self._latest.values():
            s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if s > 0 and now_sec - s <= self.stale_threshold:
                stamps.append((s, msg.header.stamp))
        if not stamps:
            return
        merge_time_sec, merge_time_stamp = max(stamps, key=lambda t: t[0])

        # If the newest cloud is fresh, wait for its at-stamp TF by SKIPPING
        # this tick (retry at the next one); stale clouds fall through to the
        # legacy latest-fallback inside _lookup_tf.
        if now_sec - merge_time_sec < 0.5:
            ready = self.tf_buffer.can_transform(
                self.target_frame, self.intermediate_frame, merge_time_stamp)
            if ready:
                for _m in list(self._latest.values()):
                    _s = _m.header.stamp.sec + _m.header.stamp.nanosec * 1e-9
                    if _s > 0 and now_sec - _s <= self.stale_threshold:
                        if not self.tf_buffer.can_transform(
                                self.intermediate_frame, _m.header.frame_id,
                                _m.header.stamp):
                            ready = False
                            break
            if not ready:
                return

        # target_frame ← intermediate_frame @ merge_time (done once)
        try:
            M_target_from_inter = self._lookup_tf(
                self.target_frame, self.intermediate_frame, merge_time_stamp,
            )
        except Exception as e:
            self.get_logger().warn(
                f"TF lookup {self.target_frame}←{self.intermediate_frame} failed: {e}",
                throttle_duration_sec=5.0,
            )
            return

        all_points: List[np.ndarray] = []

        for topic, msg in list(self._latest.items()):
            msg_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if msg_sec > 0 and now_sec - msg_sec > self.stale_threshold:
                continue

            # intermediate_frame ← cam_frame @ input.stamp
            try:
                M_inter_from_cam = self._lookup_tf(
                    self.intermediate_frame, msg.header.frame_id, msg.header.stamp,
                )
            except Exception as e:
                self.get_logger().warn(
                    f"TF lookup {self.intermediate_frame}←{msg.header.frame_id} "
                    f"failed for {topic}: {e}",
                    throttle_duration_sec=5.0,
                )
                continue

            try:
                # read_points (structured) instead of read_points_numpy: the latter
                # rejects clouds whose fields have mixed datatypes (e.g. velodyne_pointcloud
                # adds uint16 'ring' alongside float32 x/y/z). We only need x/y/z.
                arr = pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
                pts = np.column_stack((arr["x"], arr["y"], arr["z"]))
            except Exception as e:
                self.get_logger().warn(f"read_points failed for {topic}: {e}", throttle_duration_sec=5.0)
                continue

            if pts.size == 0:
                continue

            pts = pts.reshape(-1, 3).astype(np.float64)

            # Per-sensor cleaning in the source (sensor) frame.
            is_depth = DEPTH_TOPIC_MARKER in topic
            cap = self.depth_max_range if is_depth else self.velodyne_max_range
            if cap > 0:
                r2 = np.sum(pts ** 2, axis=1)
                pts = pts[r2 <= cap * cap]
                if pts.size == 0:
                    continue

            pts = voxel_downsample(pts, self.source_voxel)
            if pts.size == 0:
                continue

            # ROR only on depth cams — Velodyne is clean and dense enough
            # that ROR would just burn CPU without removing anything useful.
            if is_depth and self.ror_enabled:
                pts = radius_outlier_removal(pts, self.ror_radius, self.ror_min_neighbors)
                if pts.size == 0:
                    continue

            # Fold the two transforms into one matmul.
            M = M_target_from_inter @ M_inter_from_cam
            pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
            xformed = (M @ pts_h.T).T[:, :3]

            r2 = xformed[:, 0] ** 2 + xformed[:, 1] ** 2
            mask = (r2 >= self.min_range ** 2) & (r2 <= self.max_range ** 2)
            mask &= (xformed[:, 2] >= self.min_z) & (xformed[:, 2] <= self.max_z)
            xformed = xformed[mask]

            if xformed.size == 0:
                continue

            all_points.append(xformed)

        if not all_points:
            return

        merged = np.vstack(all_points)
        merged = voxel_downsample(merged, self.output_voxel)
        merged = merged.astype(np.float32)

        header = Header()
        header.frame_id = self.target_frame
        # Stamp with the merge time, NOT now() — RTAB-Map will look up
        # odom→body @ this stamp, which is the pose all points correspond to.
        header.stamp = merge_time_stamp
        out = pc2.create_cloud_xyz32(header, merged.tolist())
        self.pub.publish(out)


def main():
    rclpy.init()
    node = PointCloudMerger()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
