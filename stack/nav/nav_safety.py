#!/usr/bin/env python3
"""Shared motion safety for the Webots Spot navigation experiments.

The class deliberately owns the final publisher to ``/cmd_vel``.  Planners only
submit bounded candidate twists; this node applies the lidar gate, caps, stale
command timeout, and the odometry stuck watchdog before anything reaches the
driver.  It can also be run as a relay (Method A) by setting ``cmd_input_topic``.
"""
import math
import os
import signal
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from action_msgs.msg import GoalInfo
from action_msgs.srv import CancelGoal


def cap_linear_velocity(vx, vy, speed_cap):
    """Cap a planar velocity by vector norm while preserving direction."""
    vx, vy, speed_cap = float(vx), float(vy), max(0.0, float(speed_cap))
    norm = math.hypot(vx, vy)
    if norm <= speed_cap or norm <= 1e-9:
        return vx, vy
    scale = speed_cap / norm
    return vx * scale, vy * scale


class MotionSafety(Node):
    def __init__(self, node_name='nav_safety'):
        super().__init__(node_name)
        p = self.declare_parameter
        self.cmd_input_topic = str(p('cmd_input_topic', '/nav_cmd_vel').value)
        self.escape_mode_enabled = bool(p('escape_mode_enabled', False).value)
        self.escape_input_topic = str(p('escape_input_topic', '').value)
        self.cmd_output_topic = str(p('cmd_output_topic', '/cmd_vel').value)
        self.scan_topic = str(p('scan_topic', '/scan').value)
        self.odom_topic = str(p('odom_topic', '/Spot/odometry').value)
        self.linear_cap = float(p('linear_cap', 0.15).value)
        # NAV_LIN_CAP env override: when set (non-empty) it takes precedence over the
        # ROS param, so the launch env can raise the ceiling (e.g. 0.30) without editing
        # the -p linear_cap:= line. Unset/empty == exact prior behavior (0.15 floor).
        self._lin_cap_env = os.environ.get('NAV_LIN_CAP')
        if self._lin_cap_env is not None and self._lin_cap_env.strip() != '':
            self.linear_cap = float(self._lin_cap_env)
        self.angular_cap = float(p('angular_cap', 0.4).value)
        self.front_gate = float(p('front_gate', 0.5).value)
        self.scan_timeout = float(p('scan_timeout', 1.0).value)
        self.stuck_timeout = float(p('stuck_timeout', 6.0).value)
        self.command_timeout = float(p('command_timeout', 0.6).value)
        self.escape_linear_cap = min(0.1, max(0.0, float(
            p('escape_linear_cap', 0.1).value)))
        self.escape_distance_cap = min(0.5, max(0.0, float(
            p('escape_distance_cap', 0.5).value)))
        self.escape_duration_cap = min(10.0, max(0.1, float(
            p('escape_duration_cap', 10.0).value)))

        self.pub = self.create_publisher(Twist, self.cmd_output_topic, 10)
        scan_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                              history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(LaserScan, self.scan_topic, self._on_scan, scan_qos)
        self.create_subscription(Odometry, self.odom_topic, self._on_odom, 10)
        self.create_subscription(Twist, self.cmd_input_topic, self._on_cmd, 10)
        if self.escape_mode_enabled and self.escape_input_topic:
            self.create_subscription(Twist, self.escape_input_topic,
                                     self._on_escape_cmd, 10)
        self.cancel_client = self.create_client(CancelGoal, '/navigate_to_pose/_action/cancel_goal')
        self.create_timer(0.05, self._tick)
        self.create_timer(30.0, self._stats)

        self._raw = Twist()
        self._raw_time = 0.0
        self._escape_raw = Twist()
        self._escape_raw_time = 0.0
        self._escape_started = None
        self._escape_last_tick = None
        self._escape_distance = 0.0
        self._scan = None
        self._scan_time = 0.0
        self._odom_speed = 0.0
        self._stuck_since = None
        self._blocked_until = 0.0
        self._last_safety_block = False
        self.safety_stops = 0
        self.stuck_events = 0
        self._stopped = False
        self.on_stuck_event = None
        lin_cap_src = (f"NAV_LIN_CAP={self._lin_cap_env}"
                       if (self._lin_cap_env is not None and self._lin_cap_env.strip() != '')
                       else "param/default")
        self.get_logger().info(
            f"motion safety: {self.cmd_input_topic} -> {self.cmd_output_topic}, "
            f"scan gate {self.front_gate:.2f}m +/-30deg, caps {self.linear_cap:.2f}m/s ({lin_cap_src})/{self.angular_cap:.2f}rad/s, "
            f"escape_mode={'on' if self.escape_mode_enabled and self.escape_input_topic else 'off'}")

    def _on_cmd(self, msg):
        self._raw = msg
        self._raw_time = time.monotonic()

    def _on_escape_cmd(self, msg):
        now = time.monotonic()
        self._escape_raw = msg
        self._escape_raw_time = now
        active = (math.hypot(float(msg.linear.x), float(msg.linear.y)) > 1e-4 or
                  abs(float(msg.angular.z)) > 1e-4)
        if active and self._escape_started is None:
            self._escape_started = now
            self._escape_last_tick = now
            self._escape_distance = 0.0
        elif not active:
            self._escape_started = None
            self._escape_last_tick = None
            self._escape_distance = 0.0

    def _on_scan(self, msg):
        self._scan = msg
        self._scan_time = time.monotonic()

    def _on_odom(self, msg):
        v = msg.twist.twist.linear
        self._odom_speed = math.hypot(float(v.x), float(v.y))

    @staticmethod
    def _angle_delta(a, b):
        return math.atan2(math.sin(a - b), math.cos(a - b))

    def _obstacle_in_direction(self, direction):
        scan = self._scan
        if scan is None or time.monotonic() - self._scan_time > self.scan_timeout:
            return True  # no current range evidence: never drive blind
        best = float('inf')
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r <= 0.0:
                continue
            a = scan.angle_min + i * scan.angle_increment
            if abs(self._angle_delta(a, direction)) <= math.pi / 6.0:
                best = min(best, float(r))
        return best < self.front_gate

    def _map_obstacle_in_direction(self, direction):
        """Optional near-field map gate supplied by a map-aware navigator."""
        return False

    def _cancel_nav_goal(self):
        if not self.cancel_client.service_is_ready():
            return
        req = CancelGoal.Request()
        req.goal_info = GoalInfo()  # all-zero GoalInfo means cancel all goals
        try:
            self.cancel_client.call_async(req)
        except Exception as exc:
            self.get_logger().warn(f"cancel goal request failed: {exc}")

    def _escape_session_active(self, now):
        if not (self.escape_mode_enabled and self.escape_input_topic and
                self._escape_started is not None):
            return False
        if (now - self._escape_started >= self.escape_duration_cap or
                now - self._escape_raw_time > self.command_timeout):
            self._escape_started = None
            self._escape_last_tick = None
            self._escape_distance = 0.0
            self._escape_raw = Twist()
            return False
        return True

    def _tick(self):
        now = time.monotonic()
        escape_active = self._escape_session_active(now)
        raw = self._escape_raw if escape_active else self._raw
        raw_time = self._escape_raw_time if escape_active else self._raw_time
        if now - raw_time > self.command_timeout:
            raw = Twist()
        out = Twist()
        speed_cap = self.escape_linear_cap if escape_active else self.linear_cap
        out.linear.x, out.linear.y = cap_linear_velocity(
            raw.linear.x, raw.linear.y, speed_cap)
        out.angular.z = max(-self.angular_cap, min(self.angular_cap, float(raw.angular.z)))
        lin = math.hypot(out.linear.x, out.linear.y)

        # The escape channel may bypass only the rear blind-sector scan gate,
        # and only for a slow, straight reverse.  Bound commanded translation by
        # the cumulative per-escape distance before applying the directional gate.
        escape_reverse = (escape_active and out.linear.x < -1e-4 and
                          abs(out.linear.y) <= 1e-4)
        if escape_active:
            tick_dt = 0.0 if self._escape_last_tick is None else max(
                0.0, now - self._escape_last_tick)
            self._escape_last_tick = now
            remaining = max(0.0, self.escape_distance_cap - self._escape_distance)
            if lin > 1e-4 and tick_dt > 0.0:
                step_cap = remaining / tick_dt
                if lin > step_cap:
                    out.linear.x *= step_cap / lin
                    out.linear.y *= step_cap / lin
                    lin = step_cap
                self._escape_distance += lin * tick_dt
            if remaining <= 0.0:
                out.linear.x = out.linear.y = 0.0
                lin = 0.0

        blocked = False
        if lin > 1e-4:
            direction = math.atan2(out.linear.y, out.linear.x)
            scan_blocked = self._obstacle_in_direction(direction)
            map_blocked = self._map_obstacle_in_direction(direction)
            blocked = ((not escape_reverse and scan_blocked) or map_blocked)
            if blocked:
                out.linear.x = out.linear.y = 0.0
                if not self._last_safety_block:
                    self.safety_stops += 1
                    self.get_logger().warn(
                        f"SAFETY STOP ENGAGED #{self.safety_stops}: "
                        f"{'map/scan' if map_blocked else 'scan'} obstacle/unknown "
                        f"within {self.front_gate:.2f}m")
        if self._last_safety_block and not blocked:
            self.get_logger().info('SAFETY STOP RELEASED')
        self._last_safety_block = blocked

        # Only translational commands participate in the stuck watchdog: an in-place
        # rotation has near-zero linear odometry by design.  A gate-BLOCKED command is
        # deliberate holding, not stuckness — the planner's replan path handles it.
        active = (lin > 0.05) and not blocked and not escape_active
        if active and self._odom_speed < 0.02:
            if self._stuck_since is None:
                self._stuck_since = now
            elif now - self._stuck_since > self.stuck_timeout:
                self.stuck_events += 1
                self._blocked_until = now + 2.0
                self._stuck_since = None
                out.linear.x = out.linear.y = out.angular.z = 0.0
                self.get_logger().error(
                    f"STUCK event #{self.stuck_events}: cmd={lin:.3f}, odom={self._odom_speed:.3f}; aborting goal")
                self._cancel_nav_goal()
                if self.on_stuck_event is not None:
                    try:
                        self.on_stuck_event()
                    except Exception as exc:
                        self.get_logger().warn(f"stuck callback failed: {exc}")
        else:
            self._stuck_since = None
        if now < self._blocked_until:
            out.linear.x = out.linear.y = out.angular.z = 0.0
        self.pub.publish(out)

    def _stats(self):
        self.get_logger().info(
            f"SAFETY SUMMARY: stops={self.safety_stops} stuck={self.stuck_events} "
            f"odom_v={self._odom_speed:.3f}")

    def stop(self):
        if self._stopped:
            return
        self._stopped = True
        z = Twist()
        for _ in range(5):
            try:
                self.pub.publish(z)
            except Exception:
                # The ROS context may already be invalid during process teardown.
                pass
            time.sleep(0.03)


class SafetyRelay(MotionSafety):
    """Executable relay used by Method A."""
    def __init__(self):
        super().__init__('nav_safety_relay')


def main():
    rclpy.init()
    node = SafetyRelay()
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
