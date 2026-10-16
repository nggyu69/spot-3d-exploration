#!/usr/bin/env python3
"""nav2x_stall_escape.py -- standalone stall-escape watchdog for the nav2x family.

WHY THIS EXISTS (plan section 9.11 + the 2026-08-06 dune session)
-----------------------------------------------------------------
`nav_safety.py` has an escape channel wired in all three chains (Isaac sim, Webots,
hardware) -- `escape_mode_enabled` + `escape_input_topic:=/cmu_escape_cmd_vel` -- and in all
three it has **zero producers**.  The only code that ever published it is
`cmu_nav_bridge.py` (the old CMU chain), which the nav2x family does not run.  So the
recovery path exists, is tested, preserves nav_safety's single-publisher ownership of
/cmd_vel ... and never fires.

Two measured deadlocks that this node ends:

  1. Corner wedge (9.11).  The robot's own footprint went LETHAL in the local costmap
     (34/119 cells) because p2l `range_min` 0.40 m < footprint half-length 0.48 m.  With
     `CostCritic consider_footprint: true` every MPPI rollout is invalid, the optimizer
     aborts, and the relay never resends -- so NO command flows at all.  Chain state:
     `sent=76 (FROZEN) astar=212 (climbing) stuck=8 odom_v=0.000`.
  2. Dune flank stall (2026-08-06).  On a pitched dune face the stage-1d policy is
     immobile at the commanded cap (vx=0.25) -- `stuck=12 odom_v=0.000` while commands
     kept flowing, relay frozen at `sent=58` while `astar` climbed 866 -> 942.

Both were broken manually by a **yaw burst**, and only by a yaw burst.

THE MANDATORY SIM ADAPTATION: YAW-FIRST, NOT REVERSE-FIRST
----------------------------------------------------------
The lifted-from original (`StallEscapeController` in `cmu_nav_bridge.py`) escapes
reverse-first.  That is inert here, for a reason baked into the protected code:

  * `nav_safety.py` hard-clamps `escape_linear_cap = min(0.1, ...)`.  0.1 m/s.
  * the stage-1d policy's measured walking threshold is ~0.25 m/s (vx=0.18 -> 0.03 m in
    12 s; vx=0.25 + wz=0.04 -> 2.13 m).

So a linear escape command physically cannot move this robot -- it is clamped an order of
magnitude below the gait threshold.  Yaw, by contrast, is (a) capped only by `angular_cap`
(0.4), (b) exempt from nav_safety's scan/map direction gate, which is skipped entirely when
`lin <= 1e-4`, and (c) the one channel the stage-1d policy honours from a standstill.
Measured escape in 9.11: 8 s @ 0.35 rad/s = 162 deg of yaw, 0.309 m of motion, wedge broken.

Preserved from the original: rate limiting (max escapes per window), cooldown, and the
escape duration cap.  Retuned for this policy: yaw speed/time, and the stall detection
window (the original's 30 s displacement window is far too slow to be useful here).

TRIGGERS (either one; both additionally require an outstanding goal)
--------------------------------------------------------------------
  (a) no-odom-progress-while-commanded -- a linear command is flowing on the nav_safety
      input topic but |odom velocity| stays ~0 for `stall_time` seconds.  This is the dune
      flank stall.
  (b) MPPI FollowPath ABORTED with the goal still outstanding, and still no progress
      `abort_grace` seconds later.  This is the corner wedge, where trigger (a) can never
      fire because no command is flowing at all.

The `abort_grace` delay is what makes this compose correctly with the relay's new
resend-on-abort (Fix 2): the relay retries first, and the escape only fires if the retry
did not get the robot moving.  Escape never runs while goal progress is normal -- any odom
motion above `move_eps` both blocks the trigger and cancels a running escape.

OUTPUT CONTRACT (matches nav_safety._on_escape_cmd exactly)
-----------------------------------------------------------
nav_safety starts an escape session on the first NON-ZERO twist and ends it immediately on
a ZERO twist.  So: publish nothing at all while idle, publish at `rate_hz` during a
session, and always terminate with explicit zero twists (the sim latches, and a session
left open would suppress the stuck watchdog).  nav_safety independently caps the session at
`escape_duration_cap` (<=10 s), so this node's own cap is kept below it.

Run:
  python3 /root/nav2x_stall_escape.py --ros-args -p use_sim_time:=true \
      -p cmd_topic:=/cmu_cmd_vel -p odom_topic:=/odom_vel
"""

import math
import os
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Twist, PointStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import String

try:
    from action_msgs.msg import GoalStatusArray, GoalStatus
    _STATUS_ABORTED = GoalStatus.STATUS_ABORTED  # 6
except Exception:  # pragma: no cover - action_msgs is always present on Humble
    GoalStatusArray = None
    _STATUS_ABORTED = 6


SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class StallEscape(Node):

    def __init__(self):
        super().__init__("nav2x_stall_escape")

        def p(name, default):
            self.declare_parameter(name, default)
            return self.get_parameter(name).value

        # ---- topics ----
        self.cmd_topic = str(p("cmd_topic", "/cmu_cmd_vel"))
        self.odom_topic = str(p("odom_topic", "/odom_vel"))
        self.waypoint_topic = str(p("waypoint_topic", "/way_point"))
        self.escape_topic = str(p("escape_topic", "/cmu_escape_cmd_vel"))
        self.status_topic = str(p("status_topic", "/nav2x/escape_status"))
        self.action_status_topic = str(
            p("action_status_topic", "/follow_path/_action/status"))

        # ---- trigger tuning ----
        # A command counts as "active" above this; matches nav_safety's own stuck-watchdog
        # activity threshold (lin > 0.05) so the two agree on what "commanded" means.
        self.cmd_active = float(p("cmd_active_thresh", 0.05))
        # Odom speed below this is "not moving"; nav_safety uses 0.02 for the same purpose.
        # NOTE: speed alone is NOT the progress test -- see progress_window below.
        self.move_eps = float(p("move_eps", 0.03))
        # PROGRESS IS NET DISPLACEMENT OVER A WINDOW, not instantaneous speed.
        # MEASURED 2026-08-15, induced-stall run `navSTALL`: a wedged robot rocking in place
        # reports instantaneous |odom v| spiking to 0.08-0.09 m/s -- well above move_eps --
        # while its net displacement is ~0.00 m. A speed-based progress test therefore reads
        # "moving" on every rock, cleared the abort timer each cycle, and the escape armed 7
        # times without ever firing. This is exactly why the lifted-from original
        # (StallEscapeController) used STALL_DISPLACEMENT_WINDOW / _THRESHOLD; dropping that
        # for a speed test was a regression, and this restores it.
        self.progress_window = float(p("progress_window", 8.0))
        self.progress_dist = float(p("progress_dist", 0.15))
        # Commanded-but-immobile for this long -> trigger (a).  MUST stay above BOTH the
        # policy's gait-initiation time (~6 s from rest at vx=0.25, measured 2026-08-15) and
        # nav_safety's stuck_timeout, or the escape fires during a perfectly normal start
        # and its yaw burst resets the very gait the robot was building.  Escape is the last
        # resort, after the stuck watchdog has already had its say.
        self.stall_time = float(p("stall_time", 18.0))
        # After a FollowPath ABORT, wait this long for the relay's resend to take effect
        # before escaping -> trigger (b).
        self.abort_grace = float(p("abort_grace", 4.0))
        # Goal counts as outstanding while the robot is farther than this from it.
        self.arrive_radius = float(p("arrive_radius", 0.35))

        # ---- escape shape (YAW-FIRST; see module docstring) ----
        # 0.4 is nav_safety's angular_cap -- anything above is clipped there anyway.
        self.yaw_speed = _clamp(float(p("yaw_speed", 0.35)), 0.05, 0.4)
        self.yaw_time = float(p("yaw_time", 8.0))
        # Linear escape is INERT (nav_safety clamps to 0.1 m/s, gait needs ~0.25), so it is
        # off by default.  Kept as a knob only so a future non-deadbanded policy can use it.
        self.allow_reverse = bool(p("allow_reverse", False))
        self.reverse_speed = _clamp(float(p("reverse_speed", 0.1)), 0.0, 0.1)
        self.reverse_time = float(p("reverse_time", 2.0))

        # ---- safety limits (preserved from StallEscapeController) ----
        self.max_escapes = int(p("max_escapes", 4))
        self.escape_window = float(p("escape_window", 600.0))
        self.cooldown = float(p("cooldown", 30.0))
        # Kept strictly under nav_safety's escape_duration_cap (hard-clamped to <=10 s), so
        # this node always terminates its own session before nav_safety force-closes it.
        self.max_duration = _clamp(float(p("max_duration", 9.0)), 0.5, 9.5)
        self.rate_hz = float(p("rate_hz", 10.0))

        # ---- state ----
        self._cmd_lin = 0.0
        self._cmd_time = None
        self._odom_speed = 0.0
        self._odom_xy = None
        self._goal = None
        self._progress = deque()       # (t, x, y) samples for the displacement window
        self._escape_start_xy = None   # pose when the current escape began
        self._commanded_since = None   # first time we saw cmd active + no motion
        self._abort_at = None          # time of the last observed FollowPath ABORT
        self._seen_status = {}         # goal uuid -> last status, to detect transitions

        self._phase = None
        self._phase_started = None
        self._escape_started = None
        self._escape_sign = 1.0
        self._last_escape_end = None
        self._escape_times = deque()
        self._escape_count = 0
        self._escape_reason = ""
        self._zero_bursts = 0

        # ---- io ----
        self.pub = self.create_publisher(Twist, self.escape_topic, 10)
        self.status_pub = self.create_publisher(String, self.status_topic, 10)
        self.create_subscription(Twist, self.cmd_topic, self._on_cmd, 10)
        self.create_subscription(Odometry, self.odom_topic, self._on_odom, SENSOR_QOS)
        self.create_subscription(PointStamped, self.waypoint_topic, self._on_wp, 5)
        if GoalStatusArray is not None:
            self.create_subscription(GoalStatusArray, self.action_status_topic,
                                     self._on_action_status, 10)

        self.create_timer(1.0 / max(self.rate_hz, 1.0), self._tick)
        self.create_timer(10.0, self._heartbeat)

        self.get_logger().info(
            "nav2x_stall_escape: YAW-FIRST escape %.2f rad/s x %.1f s -> %s | "
            "triggers: no-progress %.1f s @cmd>%.2f, or FollowPath ABORT +%.1f s | "
            "limits: %d per %.0f s, cooldown %.0f s, duration %.1f s | reverse=%s"
            % (self.yaw_speed, self.yaw_time, self.escape_topic, self.stall_time,
               self.cmd_active, self.abort_grace, self.max_escapes, self.escape_window,
               self.cooldown, self.max_duration,
               "on" if self.allow_reverse else "OFF (inert: nav_safety clamps to 0.1 m/s)"))

        log_dir = os.environ.get("LOG_DIR", "/root/nav2x_logs")
        prefix = os.environ.get("PREFIX", "nav2x")
        try:
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, prefix + "_escape_pids.txt"), "w") as f:
                f.write("nav2x_stall_escape %d\n" % os.getpid())
        except Exception as exc:
            self.get_logger().warn("pidfile write failed: %s" % exc)

    # ------------------------------------------------------------------ time
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------ callbacks
    def _on_cmd(self, msg):
        self._cmd_lin = math.hypot(float(msg.linear.x), float(msg.linear.y))
        self._cmd_time = self._now()

    def _on_odom(self, msg):
        v = msg.twist.twist.linear
        self._odom_speed = math.hypot(float(v.x), float(v.y))
        p = msg.pose.pose.position
        self._odom_xy = (float(p.x), float(p.y))

    def _on_wp(self, msg):
        g = (float(msg.point.x), float(msg.point.y))
        if self._goal is None or math.hypot(g[0] - self._goal[0], g[1] - self._goal[1]) > 0.15:
            self._goal = g
            # A new goal is a fresh start: drop stale stall/abort evidence and stop any
            # running escape, so the escape can never bleed across goals.
            self._commanded_since = None
            self._abort_at = None
            if self._phase is not None:
                self._end_escape("new-goal")

    def _on_action_status(self, msg):
        """Detect a FollowPath ABORT transition (trigger b)."""
        for st in msg.status_list:
            try:
                uid = bytes(st.goal_info.goal_id.uuid)
            except Exception:
                continue
            prev = self._seen_status.get(uid)
            if st.status != prev:
                self._seen_status[uid] = st.status
                if st.status == _STATUS_ABORTED:
                    # Record the FIRST abort of the episode, never the latest. The relay
                    # resends on abort, so aborts arrive in a train (MEASURED: every
                    # ~3.2 s in run `navSTALL`); overwriting the timestamp each time meant
                    # the 4 s grace never elapsed and the escape armed 7 times without ever
                    # firing. Cleared on real progress, a new goal, or an escape start.
                    if self._abort_at is None:
                        self._abort_at = self._now()
                        self.get_logger().warn(
                            "FollowPath ABORTED; escape armed in %.1f s without progress"
                            % self.abort_grace)
        if len(self._seen_status) > 64:
            self._seen_status.clear()

    # -------------------------------------------------------------- helpers
    def _window_displacement(self, now):
        """Net displacement over the last `progress_window` seconds.

        Returns None until the window is full (not enough history to judge).  Straight out
        of StallEscapeController._window_displacement, which exists precisely so that
        rocking in place does not read as progress.
        """
        if self._odom_xy is None:
            return None
        x, y = self._odom_xy
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        self._progress.append((now, x, y))
        cutoff = now - self.progress_window
        while len(self._progress) > 1 and self._progress[1][0] <= cutoff:
            self._progress.popleft()
        t0, x0, y0 = self._progress[0]
        if now - t0 < self.progress_window:
            return None
        return math.hypot(x - x0, y - y0)

    def _goal_outstanding(self):
        if self._goal is None or self._odom_xy is None:
            return False
        d = math.hypot(self._goal[0] - self._odom_xy[0], self._goal[1] - self._odom_xy[1])
        return d > self.arrive_radius

    def _cmd_active(self):
        if self._cmd_time is None:
            return False
        # A command older than 1 s is not "flowing".
        return (self._now() - self._cmd_time) < 1.0 and self._cmd_lin > self.cmd_active

    def _rate_limited(self, now):
        cutoff = now - self.escape_window
        while self._escape_times and self._escape_times[0] < cutoff:
            self._escape_times.popleft()
        if len(self._escape_times) >= self.max_escapes:
            return "max-escapes(%d/%.0fs)" % (self.max_escapes, self.escape_window)
        if (self._last_escape_end is not None and
                now - self._last_escape_end < self.cooldown):
            return "cooldown(%.0fs)" % self.cooldown
        return None

    def _status(self, text):
        msg = String()
        msg.data = text
        self.status_pub.publish(msg)

    # ---------------------------------------------------------------- state
    def _start_escape(self, now, reason):
        self._phase = "yaw" if not self.allow_reverse else "reverse"
        self._phase_started = now
        self._escape_started = now
        self._escape_times.append(now)
        self._escape_count += 1
        self._escape_reason = reason
        # Alternate the sweep direction between attempts.  In 9.11 three escapes in the
        # same direction moved the robot 0.000 m and the fourth, sweeping the other way,
        # broke it free -- so do not keep retrying an unproductive direction.
        self._escape_sign = 1.0 if (self._escape_count % 2) else -1.0
        self._escape_start_xy = self._odom_xy
        self._commanded_since = None
        self._abort_at = None
        self._progress.clear()
        self.get_logger().warn(
            "ESCAPE #%d STARTED (%s): yaw %.2f rad/s sign %+0.f for up to %.1f s"
            % (self._escape_count, reason, self.yaw_speed, self._escape_sign,
               self.max_duration))
        self._status("ESCAPE_START #%d reason=%s" % (self._escape_count, reason))

    def _end_escape(self, why):
        if self._phase is None:
            return
        self._phase = None
        self._phase_started = None
        self._last_escape_end = self._now()
        self._escape_started = None
        self._escape_start_xy = None
        self._progress.clear()
        # Explicit zeros: nav_safety ends its escape session on the first zero twist, and
        # the sim latches the last command.  Burst several to survive a dropped packet.
        self._zero_bursts = 5
        self.get_logger().warn("ESCAPE #%d ENDED (%s)" % (self._escape_count, why))
        self._status("ESCAPE_END #%d why=%s" % (self._escape_count, why))

    # ----------------------------------------------------------------- tick
    def _tick(self):
        now = self._now()

        # Always flush pending zeros first, even if a new escape would otherwise start.
        if self._zero_bursts > 0:
            self._zero_bursts -= 1
            self.pub.publish(Twist())
            return

        if self._phase is not None:
            self._run_escape(now)
            return

        self._evaluate_triggers(now)

    def _evaluate_triggers(self, now):
        disp = self._window_displacement(now)
        # Real progress = net displacement over the window. A None disp means "not enough
        # history yet"; treat that as no-progress-evidence rather than as progress, so a
        # freshly-started node cannot be talked out of escaping by an empty window.
        made_progress = disp is not None and disp >= self.progress_dist
        outstanding = self._goal_outstanding()

        # Genuine progress clears all stall evidence -- the escape can never fire while the
        # robot is actually getting somewhere.
        if made_progress or not outstanding:
            self._commanded_since = None
            if made_progress:
                self._abort_at = None
            return

        # No displacement history yet (node just started, or the window was just cleared):
        # we cannot assert "no progress" without evidence, so hold off on every trigger
        # until the window fills. Without this a freshly-started node fires once
        # unconditionally whenever stall_time < progress_window.
        if disp is None:
            self._commanded_since = None
            return

        reason = None

        # (a) commanded but immobile
        if self._cmd_active():
            if self._commanded_since is None:
                self._commanded_since = now
            elif now - self._commanded_since >= self.stall_time:
                reason = "no-progress %.1fs @cmd=%.2f disp=%s" % (
                    now - self._commanded_since, self._cmd_lin,
                    "n/a" if disp is None else "%.3f" % disp)
        else:
            self._commanded_since = None

        # (b) MPPI aborted and the relay's resend did not get us moving
        if reason is None and self._abort_at is not None:
            if now - self._abort_at >= self.abort_grace:
                reason = "FollowPath ABORT +%.1fs, no progress" % (now - self._abort_at)

        if reason is None:
            return

        blocked = self._rate_limited(now)
        if blocked:
            self.get_logger().warn(
                "stall detected (%s) but escape suppressed: %s" % (reason, blocked),
                throttle_duration_sec=10.0)
            self._status("SUPPRESSED %s reason=%s" % (blocked, reason))
            # Do not re-arm instantly; make the next evaluation start a fresh window.
            self._commanded_since = None
            self._abort_at = None
            return

        self._start_escape(now, reason)

    def _run_escape(self, now):
        # Success = the robot actually TRANSLATED away from where it was wedged. Using
        # instantaneous speed here would end the escape on the first rock of the gait (or on
        # the yaw burst's own body motion) without the robot having gone anywhere.
        if self._escape_start_xy is not None and self._odom_xy is not None:
            moved = math.hypot(self._odom_xy[0] - self._escape_start_xy[0],
                               self._odom_xy[1] - self._escape_start_xy[1])
            if moved >= self.progress_dist:
                self._end_escape("robot broke free (moved %.2f m)" % moved)
                return
        if now - self._escape_started >= self.max_duration:
            self._end_escape("duration cap %.1fs" % self.max_duration)
            return

        elapsed = now - self._phase_started
        out = Twist()

        if self._phase == "reverse":
            if elapsed < self.reverse_time:
                out.linear.x = -self.reverse_speed
                self.pub.publish(out)
                return
            self._phase = "yaw"
            self._phase_started = now
            elapsed = 0.0

        if self._phase == "yaw":
            if elapsed < self.yaw_time:
                out.angular.z = self._escape_sign * self.yaw_speed
                self.pub.publish(out)
                return
            self._end_escape("yaw phase complete")

    def _heartbeat(self):
        self.get_logger().info(
            "escape: phase=%s escapes=%d cmd=%.2f odom=%.3f goal=%s outstanding=%s"
            % (self._phase, self._escape_count, self._cmd_lin, self._odom_speed,
               self._goal, self._goal_outstanding()))


def main():
    rclpy.init()
    node = StallEscape()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Never leave a session open: nav_safety would keep suppressing its stuck watchdog.
        try:
            for _ in range(5):
                node.pub.publish(Twist())
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
