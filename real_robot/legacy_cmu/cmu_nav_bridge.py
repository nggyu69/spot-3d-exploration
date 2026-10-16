#!/usr/bin/env python3
"""Capture-stamped Webots inputs and command adapter for the CMU navigator.

External interface:
  /Spot/odometry -> /state_estimation
  /Spot/Velodyne_Puck/point_cloud -> /registered_scan (XYZ in odom)
  /terrain_map (odom coordinates, mislabeled map) -> /cmu_terrain_map (odom)
  /way_point (map) -> /cmu_far_goal (odom)
  /cmu_far_way_point (FAR local goal) -> /cmu_way_point (localPlanner)
  /cmu_cmd_vel_stamped -> /cmu_cmd_vel

The bridge deliberately does not publish /cmd_vel. nav_safety is the sole final
publisher and applies the established caps and scan gate.
"""

import copy
from collections import deque
import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker
from tf2_ros import Buffer, ConnectivityException, ExtrapolationException
from tf2_ros import LookupException as TfLookupException
from tf2_ros import TransformException, TransformListener


TARGET_FRAME = os.environ.get("CMU_TARGET_FRAME", "odom")
CLOUD_TOPIC = os.environ.get(
    "CMU_CLOUD_TOPIC", "/Spot/Velodyne_Puck/point_cloud")
ODOM_TOPIC = os.environ.get("CMU_ODOM_TOPIC", "/Spot/odometry")
WAYPOINT_TOPIC = os.environ.get("CMU_WAYPOINT_TOPIC", "/way_point")
TERRAIN_TOPIC = os.environ.get("CMU_TERRAIN_TOPIC", "/terrain_map")
FAR_GOAL_TOPIC = os.environ.get("CMU_FAR_GOAL_TOPIC", "/cmu_far_goal")
FAR_WAYPOINT_TOPIC = os.environ.get(
    "CMU_FAR_WAYPOINT_TOPIC", "/cmu_far_way_point")
LOCAL_GOAL_TOPIC = os.environ.get(
    "CMU_LOCAL_GOAL_TOPIC", "/cmu_way_point")
FAR_TERRAIN_TOPIC = os.environ.get(
    "CMU_FAR_TERRAIN_TOPIC", "/cmu_terrain_map")
CMD_STAMPED_TOPIC = os.environ.get(
    "CMU_CMD_STAMPED_TOPIC", "/cmu_cmd_vel_stamped")
CMD_TOPIC = os.environ.get("CMU_CMD_TOPIC", "/cmu_cmd_vel")
ESCAPE_CMD_TOPIC = os.environ.get(
    "CMU_ESCAPE_CMD_TOPIC", "/cmu_escape_cmd_vel")
SAFETY_OUTPUT_TOPIC = os.environ.get("CMU_SAFETY_OUTPUT_TOPIC", "/cmd_vel")
USE_SIM_TIME = os.environ.get("CMU_USE_SIM_TIME", "true").lower() not in {
    "0", "false", "no"
}
YAW_BOUT_MAX = min(18.0, max(1.0, float(
    os.environ.get("CMU_YAW_BOUT_MAX", "18.0"))))
YAW_COOLDOWN = float(os.environ.get("CMU_YAW_COOLDOWN", "2.0"))
CMD_TIMEOUT = float(os.environ.get("CMU_CMD_TIMEOUT", "0.6"))
# Downstream yaw command shaping (all default OFF == current behavior exactly).
# Applied to angular.z of pathFollower commands before the yaw-bout limiter.
YAW_DEADBAND = max(0.0, float(os.environ.get("YAW_DEADBAND", "0.0")))
YAW_LPF_TAU = max(0.0, float(os.environ.get("YAW_LPF_TAU", "0.0")))
YAW_SLEW = max(0.0, float(os.environ.get("YAW_SLEW", "0.0")))
# Real-Spot command floor: BD silently ignores forward commands below its
# walk threshold (measured 2026-07-21: 0.10 no-op, 0.15 walks). 0.0 = off.
LIN_FLOOR = max(0.0, float(os.environ.get("LIN_FLOOR", "0.0")))
# Suppress ALL motion until the first real /way_point: with no goal the CMU
# localPlanner free-runs toward its (0,0) default goal. 0 = off (sim behavior).
NOGOAL_GATE = os.environ.get("NOGOAL_GATE", "0").strip().lower() in (
    "1", "true", "yes")
STALL_DISPLACEMENT_WINDOW = max(30.0, float(
    os.environ.get("CMU_STALL_DISPLACEMENT_WINDOW", "30.0")))
STALL_DISPLACEMENT_THRESHOLD = min(0.15, max(0.0, float(
    os.environ.get("CMU_STALL_DISPLACEMENT_THRESHOLD", "0.15"))))
STALL_GOAL_AGE = min(5.0, max(0.0, float(
    os.environ.get("CMU_STALL_GOAL_AGE", "5.0"))))
STALL_COOLDOWN = max(30.0, float(
    os.environ.get("CMU_STALL_COOLDOWN", "30.0")))
STALL_MAX_ESCAPES = min(4, max(0, int(
    os.environ.get("CMU_STALL_MAX_ESCAPES", "4"))))
STALL_WINDOW = max(600.0, float(
    os.environ.get("CMU_STALL_WINDOW", "600.0")))
STALL_REVERSE_SPEED = min(0.1, max(0.01, float(
    os.environ.get("CMU_STALL_REVERSE_SPEED", "0.1"))))
STALL_REVERSE_DISTANCE = min(0.5, max(0.0, float(
    os.environ.get("CMU_STALL_REVERSE_DISTANCE", "0.3"))))
STALL_ESCAPE_MAX_DURATION = min(10.0, max(0.1, float(
    os.environ.get("CMU_STALL_ESCAPE_MAX_DURATION", "10.0"))))
STALL_REVERSE_TIME = min(
    STALL_ESCAPE_MAX_DURATION,
    STALL_REVERSE_DISTANCE / max(STALL_REVERSE_SPEED, 1e-6))
STALL_YAW_SPEED = min(0.2, max(0.01, float(
    os.environ.get("CMU_STALL_YAW_SPEED", "0.2"))))
STALL_YAW_MAX = min(
    18.0, YAW_BOUT_MAX, max(0.0, float(
        os.environ.get("CMU_STALL_YAW_MAX", "18.0"))))
FAR_HANDOFF_TIMEOUT = max(10.0, float(
    os.environ.get("CMU_FAR_HANDOFF_TIMEOUT", "10.0")))
FAR_HANDOFF_MAX_REASSERTS = max(1, int(
    os.environ.get("CMU_FAR_HANDOFF_MAX_REASSERTS", "3")))
FAR_HANDOFF_MIN_GOAL_DISTANCE = max(0.5, float(
    os.environ.get("CMU_FAR_HANDOFF_MIN_GOAL_DISTANCE", "0.5")))
FAR_GOAL_CHANGE_DISTANCE = max(0.05, float(
    os.environ.get("CMU_FAR_GOAL_CHANGE_DISTANCE", "0.20")))
FAR_FALLBACK_PERIOD = max(0.2, float(
    os.environ.get("CMU_FAR_FALLBACK_PERIOD", "1.0")))
# Fallback-first handoff: on a NEW explorer goal, feed the TF-converted goal
# straight to localPlanner immediately (robot starts moving at once) and let
# FAR's stepped waypoints take over if/when they arrive; if FAR stays silent
# the direct goal simply stands, re-published at FAR_FALLBACK_PERIOD. Default
# 0 == the current FAR-first watchdog behavior EXACTLY (sim lineage untouched).
FALLBACK_FIRST = os.environ.get("CMU_FALLBACK_FIRST", "0").strip().lower() in (
    "1", "true", "yes")

SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
)


def angle_delta(target, current):
    """Return the signed shortest angular difference target-current."""
    return math.atan2(math.sin(target - current), math.cos(target - current))


class StallEscapeController:
    """Dependency-free stall escape state machine used by the ROS adapter.

    The controller deliberately has no ROS message dependencies so its safety
    limits can be exercised with a plain Python test.  Commands are tuples of
    (linear_x, angular_z), or None when pathFollower should regain control.
    """

    def __init__(self):
        self.phase = None
        self.phase_started = None
        self.motion_samples = deque()
        self.last_window_displacement = None
        self.last_escape_started = None
        self.escape_times = deque()
        self.escape_count = 0
        self.yaw_sign = 0.0
        self.yaw_duration = 0.0

    @property
    def active(self):
        return self.phase is not None

    def _prune(self, now):
        cutoff = now - STALL_WINDOW
        while self.escape_times and self.escape_times[0] < cutoff:
            self.escape_times.popleft()

    def _window_displacement(self, now, pose_xy):
        if pose_xy is None or len(pose_xy) != 2:
            self.motion_samples.clear()
            return None
        x, y = (float(value) for value in pose_xy)
        if not math.isfinite(x) or not math.isfinite(y):
            self.motion_samples.clear()
            return None
        self.motion_samples.append((now, x, y))
        cutoff = now - STALL_DISPLACEMENT_WINDOW
        while (len(self.motion_samples) > 1 and
               self.motion_samples[1][0] <= cutoff):
            self.motion_samples.popleft()
        oldest = self.motion_samples[0]
        if now - oldest[0] < STALL_DISPLACEMENT_WINDOW:
            return None
        return math.hypot(x - oldest[1], y - oldest[2])

    def observe(self, now, odom_speed, goal_active, safety_stopped,
                goal_bearing=None, pose_xy=None):
        """Advance trigger state and return ``started``/``cancelled``/None."""
        now = float(now)
        self._prune(now)
        if self.active and safety_stopped:
            self.cancel()
            self.motion_samples.clear()
            return "cancelled"
        if self.active:
            return None
        if not goal_active or safety_stopped:
            self.motion_samples.clear()
            self.last_window_displacement = None
            return None

        displacement = self._window_displacement(now, pose_xy)
        self.last_window_displacement = displacement
        if (displacement is None or
                displacement >= STALL_DISPLACEMENT_THRESHOLD):
            return None
        if len(self.escape_times) >= STALL_MAX_ESCAPES:
            return None
        if (self.last_escape_started is not None and
                now - self.last_escape_started < STALL_COOLDOWN):
            return None

        self.phase = "reverse"
        self.phase_started = now
        self.last_escape_started = now
        self.escape_times.append(now)
        self.escape_count += 1
        self.motion_samples.clear()
        bearing = 0.0 if goal_bearing is None else angle_delta(goal_bearing, 0.0)
        self.yaw_sign = math.copysign(1.0, bearing) if abs(bearing) > 1e-6 else 0.0
        self.yaw_duration = min(
            STALL_YAW_MAX,
            max(0.0, STALL_ESCAPE_MAX_DURATION - STALL_REVERSE_TIME),
            abs(bearing) / max(STALL_YAW_SPEED, 1e-6))
        return "started"

    def command(self, now):
        """Return the bounded escape command for monotonic time ``now``."""
        if self.phase is None:
            return None
        if (self.last_escape_started is not None and
                float(now) - self.last_escape_started >= STALL_ESCAPE_MAX_DURATION):
            self.cancel()
            return None
        elapsed = float(now) - self.phase_started
        if self.phase == "reverse":
            if elapsed < STALL_REVERSE_TIME:
                return (-STALL_REVERSE_SPEED, 0.0)
            self.phase = "yaw" if self.yaw_duration > 0.0 else None
            self.phase_started = float(now)
            if self.phase is None:
                return None
            elapsed = 0.0
        if self.phase == "yaw":
            if elapsed < self.yaw_duration:
                return (0.0, self.yaw_sign * STALL_YAW_SPEED)
            self.phase = None
            self.phase_started = None
        return None

    def cancel(self):
        self.phase = None
        self.phase_started = None
        self.yaw_sign = 0.0
        self.yaw_duration = 0.0


def quat_to_matrix(q):
    """Return a rotation matrix for an (x, y, z, w) quaternion."""
    x, y, z, w = (float(v) for v in q)
    norm = x * x + y * y + z * z + w * w
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("invalid transform quaternion")
    scale = 2.0 / norm
    return np.array([
        [1.0 - scale * (y * y + z * z),
         scale * (x * y - z * w), scale * (x * z + y * w)],
        [scale * (x * y + z * w),
         1.0 - scale * (x * x + z * z), scale * (y * z - x * w)],
        [scale * (x * z - y * w), scale * (y * z + x * w),
         1.0 - scale * (x * x + y * y)],
    ], dtype=np.float64)


def transform_xyz(xyz, transform):
    q = transform.rotation
    rotation = quat_to_matrix((q.x, q.y, q.z, q.w))
    t = transform.translation
    translation = np.array([t.x, t.y, t.z], dtype=np.float64)
    return (rotation @ xyz.astype(np.float64).T).T + translation


class CmuInputBridge(Node):
    def __init__(self, tf_buffer):
        super().__init__("cmu_input_bridge")
        self.tf_buffer = tf_buffer
        group = ReentrantCallbackGroup()
        self.scan_pub = self.create_publisher(PointCloud2, "/registered_scan", 5)
        self.odom_pub = self.create_publisher(Odometry, "/state_estimation", 10)
        self.far_goal_pub = self.create_publisher(PointStamped, FAR_GOAL_TOPIC, 5)
        self.local_goal_pub = self.create_publisher(
            PointStamped, LOCAL_GOAL_TOPIC, 5)
        self.terrain_pub = self.create_publisher(
            PointCloud2, FAR_TERRAIN_TOPIC, 2)
        # Persistent red marker at a goal the far-handoff watchdog gave up on (viz only).
        self.rejected_goal_pub = self.create_publisher(
            Marker, "/cmu_nav_bridge/rejected_goal_marker", 5)
        self._rejected_marker_id = 0
        self.create_subscription(
            PointCloud2, CLOUD_TOPIC, self.on_cloud, SENSOR_QOS,
            callback_group=group)
        self.create_subscription(
            Odometry, ODOM_TOPIC, self.on_odom, 10, callback_group=group)
        self.create_subscription(
            PointStamped, WAYPOINT_TOPIC, self.on_waypoint, 10,
            callback_group=group)
        self.create_subscription(
            PointStamped, FAR_WAYPOINT_TOPIC, self.on_far_waypoint, 10,
            callback_group=group)
        self.create_subscription(
            PointCloud2, TERRAIN_TOPIC, self.on_terrain, 2,
            callback_group=group)
        self.scan_ok = 0
        self.scan_tf_drop = 0
        self.scan_invalid_drop = 0
        self.goal_ok = 0
        self.goal_tf_drop = 0
        self.terrain_ok = 0
        self.last_tf_error = "none"
        self.pending_scans = deque()
        self.pending_goals = deque()
        self.tf_waits = 0
        self.pose_xy = None
        self.current_far_goal = None
        self.last_explorer_goal_time = None
        self.last_far_waypoint_time = None
        self.last_fallback_publish_time = None
        self.handoff_reasserts = 0
        self.handoff_reasserts_total = 0
        self.handoff_fallback = False
        self.handoff_fallbacks_total = 0
        self.far_goal_publishes = 0
        self.far_waypoints = 0
        self.command_adapter = None
        self.create_timer(0.02, self.retry_pending)
        self.create_timer(0.2, self.handoff_tick)
        self.create_timer(10.0, self.report)

    def lookup(self, source_frame, stamp):
        if source_frame == TARGET_FRAME:
            return None
        return self.tf_buffer.lookup_transform(TARGET_FRAME, source_frame, stamp)

    def on_odom(self, msg):
        if msg.header.frame_id != TARGET_FRAME:
            self.get_logger().error(
                f"rejecting odometry in {msg.header.frame_id!r}; expected "
                f"{TARGET_FRAME!r}")
            return
        out = copy.deepcopy(msg)
        out.header.frame_id = TARGET_FRAME
        self.odom_pub.publish(out)
        p = msg.pose.pose.position
        self.pose_xy = (float(p.x), float(p.y))

    def on_cloud(self, msg):
        # Webots publishes the cloud a few milliseconds before spot_driver
        # publishes the matching capture-time TF. Queue briefly and retry the
        # exact stamp; never substitute a latest transform.
        if len(self.pending_scans) >= 40:
            self.pending_scans.popleft()
            self.scan_tf_drop += 1
        self.pending_scans.append((time.monotonic(), msg))

    def on_terrain(self, msg):
        # terrainAnalysis constructs every point from odom-framed scan and pose
        # coordinates but hardcodes the output label to "map". FAR honors frame
        # labels, so correct the label without applying a second transform.
        out = copy.deepcopy(msg)
        out.header.frame_id = TARGET_FRAME
        self.terrain_pub.publish(out)
        self.terrain_ok += 1

    def _try_cloud(self, msg):
        try:
            stamped_tf = self.lookup(msg.header.frame_id, msg.header.stamp)
        except (TfLookupException, ExtrapolationException, ConnectivityException,
                TransformException) as exc:
            self.last_tf_error = f"{type(exc).__name__}: {exc}"
            return False

        try:
            records = pc2.read_points(
                msg, field_names=("x", "y", "z"), skip_nans=True)
            if records.shape[0] == 0:
                raise ValueError("empty point cloud")
            xyz = np.column_stack(
                [records["x"], records["y"], records["z"]]).astype(np.float32)
            xyz = xyz[np.isfinite(xyz).all(axis=1)]
            if xyz.shape[0] == 0:
                raise ValueError("point cloud has no finite XYZ rows")
            if stamped_tf is not None:
                xyz = transform_xyz(xyz, stamped_tf.transform).astype(np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            self.scan_invalid_drop += 1
            self.last_tf_error = f"{type(exc).__name__}: {exc}"
            return None

        header = Header()
        header.stamp = msg.header.stamp
        header.frame_id = TARGET_FRAME
        # CMU consumes pcl::PointXYZI. Webots' raw cloud is XYZ-only, so add a
        # neutral intensity channel while preserving all capture-stamped XYZ.
        data = np.column_stack((xyz, np.ones((xyz.shape[0], 1), dtype=np.float32)))
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        self.scan_pub.publish(pc2.create_cloud(header, fields, data))
        self.scan_ok += 1
        return True

    def retry_pending(self):
        now = time.monotonic()
        scans = len(self.pending_scans)
        for _ in range(scans):
            queued_at, msg = self.pending_scans.popleft()
            result = self._try_cloud(msg)
            if result is False:
                self.tf_waits += 1
                if now - queued_at < 1.0:
                    self.pending_scans.append((queued_at, msg))
                else:
                    self.scan_tf_drop += 1
            elif result is None:
                continue

        goals = len(self.pending_goals)
        for _ in range(goals):
            queued_at, msg = self.pending_goals.popleft()
            if not self._try_waypoint(msg):
                if now - queued_at < 1.0:
                    self.pending_goals.append((queued_at, msg))
                else:
                    self.goal_tf_drop += 1

    def on_waypoint(self, msg):
        self.last_explorer_goal_time = time.monotonic()
        if len(self.pending_goals) >= 20:
            self.pending_goals.popleft()
            self.goal_tf_drop += 1
        self.pending_goals.append((time.monotonic(), msg))

    def _try_waypoint(self, msg):
        source = msg.header.frame_id or "map"
        try:
            stamped_tf = self.lookup(source, msg.header.stamp)
            point = np.array([[msg.point.x, msg.point.y, msg.point.z]], dtype=np.float64)
            if stamped_tf is not None:
                point = transform_xyz(point, stamped_tf.transform)
        except (TfLookupException, ExtrapolationException, ConnectivityException,
                TransformException, ValueError) as exc:
            self.last_tf_error = f"goal {type(exc).__name__}: {exc}"
            return False
        out = PointStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = TARGET_FRAME
        out.point.x, out.point.y, out.point.z = (float(v) for v in point[0])
        now = time.monotonic()
        changed = self._goal_changed(out)
        self.current_far_goal = copy.deepcopy(out)
        if changed:
            self.handoff_reasserts = 0
            self.handoff_fallback = False
            self.last_far_waypoint_time = now
            self.last_fallback_publish_time = None
            self._publish_far_goal(now)
            if FALLBACK_FIRST:
                # STALE SUPERSESSION: overwrite whatever /cmu_way_point the robot
                # is still chasing (a previous, possibly rejected goal) with the
                # new goal RIGHT NOW so it can never keep walking to a dead target.
                # last_far_waypoint_time = None marks "FAR has produced no stepped
                # waypoint for THIS goal yet", so the direct goal drives until it does.
                self.last_far_waypoint_time = None
                self._publish_fallback_goal(now)
                self._note_direct_handoff(now)
        elif self.handoff_fallback:
            self._publish_fallback_goal(now)
        self.goal_ok += 1
        return True

    def _goal_changed(self, goal):
        if self.current_far_goal is None:
            return True
        dx = float(goal.point.x) - float(self.current_far_goal.point.x)
        dy = float(goal.point.y) - float(self.current_far_goal.point.y)
        return math.hypot(dx, dy) > FAR_GOAL_CHANGE_DISTANCE

    def _fresh_goal(self):
        goal = copy.deepcopy(self.current_far_goal)
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.header.frame_id = TARGET_FRAME
        return goal

    def _publish_far_goal(self, now):
        if self.current_far_goal is None:
            return
        self.far_goal_pub.publish(self._fresh_goal())
        self.far_goal_publishes += 1

    def _publish_fallback_goal(self, now):
        if self.current_far_goal is None:
            return
        self.local_goal_pub.publish(self._fresh_goal())
        self.last_fallback_publish_time = now

    def _publish_rejected_goal_marker(self):
        """Persistent red cube at a goal whose far-handoff re-asserts were EXHAUSTED
        (fades after ~60 s). Viz only -- off the command/safety path."""
        if self.current_far_goal is None:
            return
        self._rejected_marker_id += 1
        m = Marker()
        m.header.frame_id = TARGET_FRAME
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "rejected_goal"
        m.id = self._rejected_marker_id
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.pose.position.x = float(self.current_far_goal.point.x)
        m.pose.position.y = float(self.current_far_goal.point.y)
        m.pose.position.z = float(self.current_far_goal.point.z)
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.4
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.0, 0.0, 0.9
        m.lifetime.sec = 60
        self.rejected_goal_pub.publish(m)

    def on_far_waypoint(self, msg):
        now = time.monotonic()
        # In fallback-first, last_far_waypoint_time is None until FAR delivers
        # the first stepped waypoint for the active goal -> log the takeover once.
        far_takeover = FALLBACK_FIRST and self.last_far_waypoint_time is None
        self.last_far_waypoint_time = now
        self.handoff_reasserts = 0
        self.far_waypoints += 1
        if FALLBACK_FIRST or not self.handoff_fallback:
            out = copy.deepcopy(msg)
            out.header.frame_id = TARGET_FRAME
            self.local_goal_pub.publish(out)
            if far_takeover:
                self.get_logger().info(
                    "FALLBACK-FIRST: FAR produced a stepped waypoint; it now "
                    "drives localPlanner (direct-goal handoff superseded)")

    def _explorer_goal_active(self, now):
        return (self.last_explorer_goal_time is not None and
                now - self.last_explorer_goal_time <= STALL_GOAL_AGE)

    def _goal_distance(self):
        if self.pose_xy is None or self.current_far_goal is None:
            return None
        dx = float(self.current_far_goal.point.x) - self.pose_xy[0]
        dy = float(self.current_far_goal.point.y) - self.pose_xy[1]
        return math.hypot(dx, dy)

    def _note_direct_handoff(self, now):
        """Throttled diagnostic: direct-goal handoff engaged for a new goal.

        Reuses handoff_fallbacks_total (shown in report()) as the count of goals
        fed straight to localPlanner so the fallback-first mode stays visible in
        the health line. Diagnostics only -- never gates motion."""
        self.handoff_fallbacks_total += 1
        if (self.handoff_fallbacks_total <= 3 or
                self.handoff_fallbacks_total % 20 == 0):
            distance = self._goal_distance()
            dtxt = f"{distance:.2f}m" if distance is not None else "n/a"
            self.get_logger().info(
                "FALLBACK-FIRST direct handoff engaged: new goal published "
                f"straight to localPlanner (distance={dtxt}); FAR will take over "
                "if it produces stepped waypoints "
                f"[direct_goals={self.handoff_fallbacks_total}]")

    def _supersede_current_waypoint_with_pose(self, now):
        """Stop-in-place: publish the robot's own current position as the
        localPlanner waypoint ONCE so it stops advancing toward a goal that was
        cleared with no replacement. Pose comes from the bridge's odom state."""
        if self.pose_xy is None:
            return
        out = PointStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = TARGET_FRAME
        out.point.x = float(self.pose_xy[0])
        out.point.y = float(self.pose_xy[1])
        out.point.z = 0.0
        self.local_goal_pub.publish(out)
        self.get_logger().info(
            "FALLBACK-FIRST: explorer goal cleared with no replacement; "
            "publishing current pose as localPlanner waypoint (stop-in-place)")

    def _handoff_tick_fallback_first(self, now):
        """Fallback-first tick: keep localPlanner fed with the direct goal while
        FAR is silent, yield to FAR's stepped waypoints when they arrive, and
        stop the robot in place the instant the goal is cleared. The FAR-first
        re-assert watchdog is deliberately bypassed here (it must not gate
        motion in this mode)."""
        if not self._explorer_goal_active(now):
            # Goal cleared, no replacement: supersede the stale waypoint once so
            # the robot never keeps walking to a dead goal, then wait quietly.
            if self.current_far_goal is not None:
                self._supersede_current_waypoint_with_pose(now)
                self.current_far_goal = None
                self.last_far_waypoint_time = None
                self.last_fallback_publish_time = None
            return

        distance = self._goal_distance()
        if distance is None or distance <= FAR_HANDOFF_MIN_GOAL_DISTANCE:
            return

        # FAR is driving as long as it produced a stepped waypoint recently; do
        # not fight it with the raw goal. If FAR falls silent (never sends a next
        # step -> robot parks halfway), resume feeding the direct goal so the
        # robot keeps moving and localPlanner never times out.
        far_recent = (self.last_far_waypoint_time is not None and
                      now - self.last_far_waypoint_time < FAR_HANDOFF_TIMEOUT)
        if far_recent:
            return
        if (self.last_fallback_publish_time is None or
                now - self.last_fallback_publish_time >= FAR_FALLBACK_PERIOD):
            self._publish_fallback_goal(now)

    def handoff_tick(self):
        now = time.monotonic()
        if FALLBACK_FIRST:
            self._handoff_tick_fallback_first(now)
            return
        distance = self._goal_distance()
        if (not self._explorer_goal_active(now) or distance is None or
                distance <= FAR_HANDOFF_MIN_GOAL_DISTANCE):
            return

        if self.handoff_fallback:
            if (self.last_fallback_publish_time is None or
                    now - self.last_fallback_publish_time >= FAR_FALLBACK_PERIOD):
                self._publish_fallback_goal(now)
            return

        if (self.last_far_waypoint_time is None or
                now - self.last_far_waypoint_time < FAR_HANDOFF_TIMEOUT):
            return

        if self.handoff_reasserts >= FAR_HANDOFF_MAX_REASSERTS:
            self.handoff_fallback = True
            self.handoff_fallbacks_total += 1
            self._publish_fallback_goal(now)
            self._publish_rejected_goal_marker()
            self.get_logger().warn(
                "FAR HANDOFF FALLBACK: "
                f"{self.handoff_reasserts} re-asserts produced no stepped "
                f"waypoint; feeding raw goal directly to localPlanner "
                f"(distance={distance:.2f}m)")
            return

        self.handoff_reasserts += 1
        self.handoff_reasserts_total += 1
        self._publish_far_goal(now)
        self.last_far_waypoint_time = now
        self.get_logger().warn(
            f"FAR HANDOFF WATCHDOG re-assert #{self.handoff_reasserts}/"
            f"{FAR_HANDOFF_MAX_REASSERTS}: no stepped waypoint for "
            f"{FAR_HANDOFF_TIMEOUT:.1f}s with active explorer goal "
            f"{distance:.2f}m away")

    def report(self):
        yaw_db = ""
        if self.command_adapter is not None:
            yaw_db = (
                f"yaw_deadband_zeroed={self.command_adapter.yaw_deadband_zeroed} ")
        self.get_logger().info(
            "bridge health: "
            f"registered_scan={self.scan_ok} scan_tf_drop={self.scan_tf_drop} "
            f"scan_invalid_drop={self.scan_invalid_drop} goals={self.goal_ok} "
            f"terrain={self.terrain_ok} "
            f"goal_tf_drop={self.goal_tf_drop} tf_waits={self.tf_waits} "
            f"pending_scans={len(self.pending_scans)} "
            f"far_goal_pubs={self.far_goal_publishes} "
            f"far_waypoints={self.far_waypoints} "
            f"handoff_reasserts={self.handoff_reasserts_total} "
            f"handoff_fallbacks={self.handoff_fallbacks_total} "
            f"{yaw_db}"
            f"last_error={self.last_tf_error}")


class CmuCommandAdapter(Node):
    def __init__(self):
        super().__init__("cmu_command_adapter")
        self.pub = self.create_publisher(Twist, CMD_TOPIC, 10)
        self.escape_pub = self.create_publisher(Twist, ESCAPE_CMD_TOPIC, 10)
        self.create_subscription(TwistStamped, CMD_STAMPED_TOPIC, self.on_cmd, 10)
        self.create_subscription(Odometry, ODOM_TOPIC, self.on_odom, 10)
        self.create_subscription(
            PointStamped, WAYPOINT_TOPIC, self.on_explorer_waypoint, 10)
        self.create_subscription(
            PointStamped, FAR_GOAL_TOPIC, self.on_transformed_goal, 10)
        self.create_subscription(Twist, SAFETY_OUTPUT_TOPIC, self.on_safety_cmd, 10)
        self.last_cmd_time = None
        self.last_adapter_cmd = Twist()
        self.last_path_cmd = Twist()
        self.last_safety_cmd = Twist()
        self.last_safety_time = None
        self.pose_xy = None
        self.pose_yaw = None
        self.odom_speed = None
        self.explorer_goal_xy = None
        self.last_explorer_goal_time = None
        self.escape = StallEscapeController()
        self.yaw_started = None
        self.yaw_blocked_until = 0.0
        self.yaw_bouts_limited = 0
        # Yaw command-shaping state (LPF -> slew -> deadband).
        self.yaw_filt = 0.0
        self.yaw_slew_last = 0.0
        self.yaw_shaper_last_t = None
        self.yaw_shaper_goal_xy = None
        self.yaw_deadband_zeroed = 0
        self.lin_floor_lifted = 0
        self.nogoal_suppressed = 0
        self.create_timer(0.05, self.control_tick)
        active = []
        if YAW_LPF_TAU > 0.0:
            active.append(f"LPF tau={YAW_LPF_TAU:.3f}s")
        if YAW_SLEW > 0.0:
            active.append(f"slew={YAW_SLEW:.3f}rad/s/s")
        if YAW_DEADBAND > 0.0:
            active.append(f"deadband={YAW_DEADBAND:.3f}rad/s")
        if LIN_FLOOR > 0.0:
            active.append(f"lin_floor={LIN_FLOOR:.3f}m/s")
        if NOGOAL_GATE:
            active.append("nogoal_gate=on")
        self.get_logger().info(
            "yaw command shaping: " +
            (", ".join(active) if active else "OFF (all defaults)"))

    @staticmethod
    def _yaw_from_quaternion(q):
        return math.atan2(
            2.0 * (float(q.w) * float(q.z) + float(q.x) * float(q.y)),
            1.0 - 2.0 * (float(q.y) ** 2 + float(q.z) ** 2))

    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        self.pose_xy = (float(p.x), float(p.y))
        self.pose_yaw = self._yaw_from_quaternion(q)
        self.odom_speed = math.hypot(float(v.x), float(v.y))

    def on_explorer_waypoint(self, msg):
        self.last_explorer_goal_time = time.monotonic()
        if (msg.header.frame_id or "map") == TARGET_FRAME:
            new_goal = (float(msg.point.x), float(msg.point.y))
            self._note_goal_change(new_goal)
            self.explorer_goal_xy = new_goal

    def on_transformed_goal(self, msg):
        new_goal = (float(msg.point.x), float(msg.point.y))
        self._note_goal_change(new_goal)
        self.explorer_goal_xy = new_goal

    def _note_goal_change(self, new_goal):
        prev = self.yaw_shaper_goal_xy
        if (prev is None or
                math.hypot(new_goal[0] - prev[0], new_goal[1] - prev[1]) > 0.25):
            self._reset_yaw_shaper()
        self.yaw_shaper_goal_xy = new_goal

    def _reset_yaw_shaper(self):
        self.yaw_filt = 0.0
        self.yaw_slew_last = 0.0

    def on_safety_cmd(self, msg):
        self.last_safety_cmd = copy.deepcopy(msg)
        self.last_safety_time = time.monotonic()

    def _goal_active(self, now):
        return (self.last_explorer_goal_time is not None and
                now - self.last_explorer_goal_time <= STALL_GOAL_AGE)

    def _goal_bearing(self):
        if (self.pose_xy is None or self.pose_yaw is None or
                self.explorer_goal_xy is None):
            return None
        dx = self.explorer_goal_xy[0] - self.pose_xy[0]
        dy = self.explorer_goal_xy[1] - self.pose_xy[1]
        if math.hypot(dx, dy) < 1e-6:
            return 0.0
        return angle_delta(math.atan2(dy, dx), self.pose_yaw)

    def _safety_stop_active(self, now):
        if self.last_safety_time is None or now - self.last_safety_time > 0.25:
            return False
        if (self.escape.active and self.escape.last_escape_started is not None and
                now - self.escape.last_escape_started < 0.25):
            return False
        # Escape commands have a dedicated safety-bounded channel.  Do not use
        # the final output to infer a stop while an escape is active: at the
        # reverse->yaw phase boundary the previous reverse output is expected to
        # have zero angular velocity for one relay tick.
        if self.escape.active:
            return False
        requested = (self.last_cmd_time is not None and
                     now - self.last_cmd_time <= CMD_TIMEOUT and
                     (math.hypot(float(self.last_adapter_cmd.linear.x),
                                 float(self.last_adapter_cmd.linear.y)) > 0.05 or
                      abs(float(self.last_adapter_cmd.angular.z)) > 0.05))
        output_speed = math.hypot(float(self.last_safety_cmd.linear.x),
                                  float(self.last_safety_cmd.linear.y))
        output_yaw = abs(float(self.last_safety_cmd.angular.z))
        return requested and output_speed < 1e-4 and output_yaw < 1e-4

    def _apply_yaw_limit(self, out, now):
        turning = abs(float(out.angular.z)) > 0.05
        if turning and now >= self.yaw_blocked_until:
            if self.yaw_started is None:
                self.yaw_started = now
            elif now - self.yaw_started >= YAW_BOUT_MAX:
                self.yaw_bouts_limited += 1
                self.yaw_blocked_until = now + YAW_COOLDOWN
                self.yaw_started = None
                out.angular.z = 0.0
                self.get_logger().warn(
                    f"limited continuous yaw bout #{self.yaw_bouts_limited} at "
                    f"{YAW_BOUT_MAX:.1f}s")
        elif now < self.yaw_blocked_until:
            out.angular.z = 0.0
        else:
            self.yaw_started = None
        return out

    def _shape_yaw(self, out, now):
        """Env-gated yaw shaping applied before the yaw-bout limiter.

        Order per tick: LPF -> slew -> deadband.  An all-zero incoming twist
        bypasses the filter and passes through as exact zeros so safety-stop
        flushes are never delayed; shaper state is reset on the flush, on an
        idle input gap (>0.5s), and on a new goal so stale state cannot steer
        the next leg.  Mutates and returns ``out``.
        """
        lin_x = float(out.linear.x)
        lin_y = float(out.linear.y)
        ang = float(out.angular.z)

        # Exact zero-flush passthrough (safety stops must never be delayed).
        if abs(lin_x) < 1e-9 and abs(lin_y) < 1e-9 and abs(ang) < 1e-9:
            self._reset_yaw_shaper()
            self.yaw_shaper_last_t = now
            return out

        # Reset on idle gap so stale filter state can't steer the next leg.
        if self.yaw_shaper_last_t is None or now - self.yaw_shaper_last_t > 0.5:
            self._reset_yaw_shaper()
            dt = 0.05
        else:
            dt = now - self.yaw_shaper_last_t
        dt = min(max(dt, 1e-3), 0.5)
        self.yaw_shaper_last_t = now

        # 1) first-order low-pass toward the raw command.
        if YAW_LPF_TAU > 0.0:
            alpha = dt / (YAW_LPF_TAU + dt)
            self.yaw_filt += alpha * (ang - self.yaw_filt)
            ang = self.yaw_filt
        else:
            self.yaw_filt = ang

        # 2) slew-rate limit (rad/s per second).
        if YAW_SLEW > 0.0:
            max_step = YAW_SLEW * dt
            delta = ang - self.yaw_slew_last
            if delta > max_step:
                ang = self.yaw_slew_last + max_step
            elif delta < -max_step:
                ang = self.yaw_slew_last - max_step
        self.yaw_slew_last = ang

        # 3) forward-drive deadband: only while commanded to drive forward, so
        # in-place alignment rotations (linear.x ~ 0) keep working.
        if YAW_DEADBAND > 0.0 and abs(lin_x) > 0.02 and abs(ang) < YAW_DEADBAND:
            ang = 0.0
            self.yaw_deadband_zeroed += 1

        out.angular.z = ang
        return out

    def _publish(self, twist, now):
        shaped = self._shape_yaw(copy.deepcopy(twist), now)
        out = self._apply_yaw_limit(shaped, now)
        if NOGOAL_GATE and self.last_explorer_goal_time is None:
            # No real goal has ever arrived: suppress motion entirely (the CMU
            # localPlanner otherwise free-runs toward its (0,0) default goal).
            if (abs(out.linear.x) > 1e-9 or abs(out.linear.y) > 1e-9
                    or abs(out.angular.z) > 1e-9):
                self.nogoal_suppressed += 1
                if self.nogoal_suppressed in (1, 200) or \
                        self.nogoal_suppressed % 2000 == 0:
                    self.get_logger().warn(
                        f"no-goal gate: suppressed {self.nogoal_suppressed} "
                        "non-zero commands (no /way_point yet)")
            out = Twist()
        elif LIN_FLOOR > 0.0 and 0.01 < abs(out.linear.x) < LIN_FLOOR:
            # Below Spot's walk threshold the robot accepts-and-ignores the
            # command; lift intended motion (forward OR reverse — CMU two-way
            # drive backs up to goals behind the robot) to the floor,
            # preserving direction.  Exact zeros pass untouched.
            out.linear.x = math.copysign(LIN_FLOOR, out.linear.x)
            self.lin_floor_lifted += 1
        self.pub.publish(out)
        self.last_adapter_cmd = copy.deepcopy(out)
        self.last_cmd_time = now

    def _publish_escape(self, twist):
        """Publish bounded recovery commands on the opt-in escape channel."""
        self.escape_pub.publish(copy.deepcopy(twist))

    def on_cmd(self, msg):
        now = time.monotonic()
        self.last_path_cmd = copy.deepcopy(msg.twist)
        if not self.escape.active:
            self._publish(self.last_path_cmd, now)

    def control_tick(self):
        now = time.monotonic()
        safety_stopped = self._safety_stop_active(now)
        event = self.escape.observe(
            now, self.odom_speed if self.odom_speed is not None else float("inf"),
            self._goal_active(now), safety_stopped, self._goal_bearing(),
            self.pose_xy)
        if event == "started":
            self.get_logger().warn(
                f"STALL ESCAPE #{self.escape.escape_count} STARTED: "
                f"{self.escape.last_window_displacement:.3f}m net in "
                f"{STALL_DISPLACEMENT_WINDOW:.1f}s; "
                f"reverse {STALL_REVERSE_DISTANCE:.2f}m at "
                f"{STALL_REVERSE_SPEED:.2f}m/s")
        elif event == "cancelled":
            self.get_logger().warn("STALL ESCAPE CANCELLED: nav_safety stop active")
            self._publish_escape(Twist())
            self._publish(Twist(), now)
            return

        if self.escape.active:
            command = self.escape.command(now)
            if command is not None:
                out = Twist()
                out.linear.x, out.angular.z = command
                self._publish_escape(out)
                return
            self._publish_escape(Twist())
            self.get_logger().info(
                f"STALL ESCAPE #{self.escape.escape_count} COMPLETE: "
                "returning control to pathFollower")

        if (self.last_cmd_time is not None and
                now - self.last_cmd_time > CMD_TIMEOUT):
            self._publish(Twist(), now)
            self.last_cmd_time = None


def main():
    rclpy.init()
    tf_buffer = Buffer()
    tf_node = rclpy.create_node("cmu_nav_bridge_tf")
    TransformListener(tf_buffer, tf_node)
    inputs = CmuInputBridge(tf_buffer)
    commands = CmuCommandAdapter()
    inputs.command_adapter = commands
    sim_param = rclpy.parameter.Parameter(
        "use_sim_time", rclpy.Parameter.Type.BOOL, USE_SIM_TIME)
    nodes = (tf_node, inputs, commands)
    for node in nodes:
        node.set_parameters([sim_param])
    executor = MultiThreadedExecutor(num_threads=4)
    for node in nodes:
        executor.add_node(node)
    inputs.get_logger().info(
        f"CMU bridge ready: cloud/odom in {TARGET_FRAME}, "
        f"goal {WAYPOINT_TOPIC}->{FAR_GOAL_TOPIC} in {TARGET_FRAME}, "
        f"handoff {FAR_WAYPOINT_TOPIC}->{LOCAL_GOAL_TOPIC}, "
        f"terrain {TERRAIN_TOPIC}->{FAR_TERRAIN_TOPIC}, "
        f"commands {CMD_STAMPED_TOPIC}->{CMD_TOPIC}, escapes->{ESCAPE_CMD_TOPIC}; "
        "/cmd_vel remains safety-owned")
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
