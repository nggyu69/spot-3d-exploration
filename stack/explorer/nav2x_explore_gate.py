#!/usr/bin/env python3
"""nav2x_explore_gate.py -- goal-status adapter between nvblox_explorer and nav2x_goal_relay2.

WHY THIS EXISTS (measured contract mismatch, plan sec 10.10):

  nav2x_goal_relay2.py latches a goal as FAILED after ABORT_MAX_RETRIES (5) FollowPath
  aborts and then refuses to drive until a DIFFERENT -- **or an explicitly re-published
  identical** -- /way_point arrives (relay `same_goal_retry`, added so a human clicking
  the same RViz point twice means "try that again").

  nvblox_explorer.py re-publishes its CURRENT target on EVERY replan cycle (`_send` is
  called unconditionally at the end of `_replan`, replan_period 1.0 s). Wired straight
  to /way_point, the explorer therefore satisfies `same_goal_retry` one second after
  every FAILED: `abort_retries` resets to 0, the relay resends, burns another 5 aborts,
  declares FAILED again, and repeats. The loud, latched failure the relay was given in
  sec 10.4 is erased, and the abort train keeps feeding nav2x_stall_escape's trigger (b).

  The explorer has its own goal-level give-up (stuck_timeout / stuck_progress ->
  blacklist), which is the right owner of "pick another goal". This node exists ONLY to
  stop the explorer's periodic heartbeat from being misread as a human retry, so the
  FAILED latch survives until the explorer genuinely changes target.

BEHAVIOUR
  in_topic  (/nav2x/explorer_way_point)  PointStamped  <- nvblox_explorer.py
  out_topic (/way_point)                 PointStamped  -> nav2x_goal_relay2.py
  status_topic (/nav2x/goal_status)      String        <- nav2x_goal_relay2.py

  * FAILED goal=(x, y) ...   -> latch (x, y)
  * an inbound waypoint within `same_eps` of a latched goal -> DROPPED
  * an inbound waypoint further than `same_eps` away        -> FORWARDED, latch cleared
  * ACCEPTED / ARRIVED from the relay                       -> latch cleared
  * `retry_after` > 0 re-allows one identical republish that many seconds after the
    latch (default 0.0 = never; the explorer's own blacklist owns moving on)

  It NEVER synthesises a goal of its own and never publishes /cmd_vel or
  /cmu_escape_cmd_vel.  It is the sole non-human publisher on out_topic.

  Diagnostics on /nav2x/explore_gate_status (String) + a 15 s log line.
"""

import math
import os
import re

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String

# "FAILED goal=(1.23, -4.56) reason=... retries=5"
_GOAL_RE = re.compile(r"goal=\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


def parse_status(text):
    """-> (kind, (x, y) or None).  kind in FAILED|ACCEPTED|ARRIVED|ABORT|OTHER."""
    t = (text or "").strip()
    kind = 'OTHER'
    for k in ('FAILED', 'ACCEPTED', 'ARRIVED', 'ABORT'):
        if t.startswith(k):
            kind = k
            break
    m = _GOAL_RE.search(t)
    xy = (float(m.group(1)), float(m.group(2))) if m else None
    return kind, xy


class GateLogic(object):
    """Pure decision core -- no ROS types, so it is unit-testable offline."""

    def __init__(self, same_eps=0.15, retry_after=0.0):
        self.same_eps = float(same_eps)
        self.retry_after = float(retry_after)
        self.failed_goal = None     # (x, y) currently latched as FAILED
        self.failed_t = None
        self.n_in = 0
        self.n_fwd = 0
        self.n_dropped = 0
        self.n_latched = 0          # FAILED latches seen
        self.n_latch_cleared = 0    # latches cleared by a genuinely new goal
        self.n_retry_allowed = 0

    # ---- relay -> gate
    def on_status(self, text):
        kind, xy = parse_status(text)
        if kind == 'FAILED':
            if xy is not None and (self.failed_goal is None or
                                   self._far(xy, self.failed_goal)):
                self.n_latched += 1
            self.failed_goal = xy
            self.failed_t = None    # set by caller via note_time()
            return 'latch'
        if kind in ('ACCEPTED', 'ARRIVED'):
            if self.failed_goal is not None:
                self.failed_goal = None
                self.failed_t = None
            return 'clear'
        return 'noop'

    def _far(self, a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1]) > self.same_eps

    # ---- explorer -> gate.  Returns True to forward.
    def on_waypoint(self, xy, now):
        self.n_in += 1
        if self.failed_goal is not None and not self._far(xy, self.failed_goal):
            if self.retry_after > 0.0 and self.failed_t is not None and \
                    (now - self.failed_t) >= self.retry_after:
                self.failed_goal = None
                self.failed_t = None
                self.n_retry_allowed += 1
                self.n_fwd += 1
                return True
            self.n_dropped += 1
            return False
        if self.failed_goal is not None:
            self.failed_goal = None
            self.failed_t = None
            self.n_latch_cleared += 1
        self.n_fwd += 1
        return True

    def note_time(self, now):
        if self.failed_goal is not None and self.failed_t is None:
            self.failed_t = now

    def stats(self):
        return ("in=%d fwd=%d dropped=%d latches=%d cleared=%d retries=%d latched=%s"
                % (self.n_in, self.n_fwd, self.n_dropped, self.n_latched,
                   self.n_latch_cleared, self.n_retry_allowed,
                   ("(%.2f,%.2f)" % self.failed_goal) if self.failed_goal else "no"))


class ExploreGate(Node):
    def __init__(self):
        super().__init__('nav2x_explore_gate')
        gp = self.declare_parameter
        self.in_topic = gp('in_topic', '/nav2x/explorer_way_point').value
        self.out_topic = gp('out_topic', '/way_point').value
        self.status_topic = gp('status_topic', '/nav2x/goal_status').value
        self.gate_status_topic = gp('gate_status_topic', '/nav2x/explore_gate_status').value
        same_eps = float(gp('same_eps', 0.15).value)
        retry_after = float(gp('retry_after', 0.0).value)
        self.stats_period = float(gp('stats_period', 15.0).value)

        self.logic = GateLogic(same_eps, retry_after)

        q = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                       history=HistoryPolicy.KEEP_LAST, depth=5)
        self.pub = self.create_publisher(PointStamped, self.out_topic, 5)
        self.pub_status = self.create_publisher(String, self.gate_status_topic, 5)
        self.create_subscription(PointStamped, self.in_topic, self._on_wp, q)
        self.create_subscription(String, self.status_topic, self._on_status, q)
        self.create_timer(self.stats_period, self._stats)
        self.get_logger().info(
            "explore_gate up: %s -> %s (status %s, same_eps=%.2f retry_after=%.1f)"
            % (self.in_topic, self.out_topic, self.status_topic, same_eps, retry_after))

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_status(self, msg):
        what = self.logic.on_status(msg.data)
        self.logic.note_time(self._now())
        if what == 'latch':
            self.get_logger().warn("relay FAILED -> latched %s; dropping identical "
                                   "explorer republishes until it picks a new target"
                                   % (self.logic.failed_goal,))

    def _on_wp(self, msg):
        xy = (float(msg.point.x), float(msg.point.y))
        if self.logic.on_waypoint(xy, self._now()):
            self.pub.publish(msg)
        else:
            self.get_logger().info("dropped republish of FAILED goal (%.2f, %.2f)" % xy,
                                   throttle_duration_sec=10.0)

    def _stats(self):
        s = self.logic.stats()
        m = String()
        m.data = s
        self.pub_status.publish(m)
        self.get_logger().info("gate: %s" % s)


def main():
    rclpy.init()
    n = ExploreGate()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            n.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
