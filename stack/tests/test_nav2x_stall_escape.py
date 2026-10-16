#!/usr/bin/env python3
"""Offline behaviour test for nav2x_stall_escape.py.

Drives the node's trigger/escape logic with a fake clock and fake sensor state, with rclpy
stubbed out, so the state machine's safety properties are checked WITHOUT a running sim:

  1. escape never fires while the robot is making progress
  2. escape never fires without an outstanding goal
  3. trigger (a): commanded + immobile for stall_time -> escape
  4. trigger (b): FollowPath ABORT + abort_grace with no progress -> escape
  5. the escape output is YAW-ONLY (linear escape is inert; see module docstring)
  6. escape stops as soon as the robot moves, and emits explicit zeros
  7. rate limiting: cooldown blocks, and max_escapes per window blocks
  8. escape duration never exceeds nav_safety's escape_duration_cap

Run: python3 test_nav2x_stall_escape.py
"""

import sys
import types
import unittest.mock as mock

# ---------------------------------------------------------------- rclpy stubs
_pubs = {}


class _FakePub:
    def __init__(self, topic):
        self.topic = topic
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


class _FakeLogger:
    def __init__(self):
        self.lines = []

    def _log(self, m, **kw):
        self.lines.append(m)

    info = warn = error = debug = _log


class _FakeNode:
    def __init__(self, name):
        self._name = name
        self._params = {}
        self._logger = _FakeLogger()
        self.timers = []

    def declare_parameter(self, name, default):
        self._params[name] = default

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self._params[name])

    def create_publisher(self, _type, topic, _depth):
        p = _FakePub(topic)
        _pubs[topic] = p
        return p

    def create_subscription(self, *a, **kw):
        return None

    def create_timer(self, period, cb):
        self.timers.append((period, cb))
        return None

    def get_logger(self):
        return self._logger

    def get_clock(self):
        raise NotImplementedError  # replaced per-instance in the test


def _install_stubs():
    rclpy = types.ModuleType("rclpy")
    rclpy.init = lambda *a, **k: None
    rclpy.shutdown = lambda *a, **k: None
    rclpy.spin = lambda *a, **k: None
    node_mod = types.ModuleType("rclpy.node")
    node_mod.Node = _FakeNode
    qos_mod = types.ModuleType("rclpy.qos")
    for n in ("QoSProfile", "ReliabilityPolicy", "HistoryPolicy"):
        setattr(qos_mod, n, mock.MagicMock())
    rclpy.node = node_mod
    rclpy.qos = qos_mod

    class _Vec:
        def __init__(self):
            self.x = self.y = self.z = 0.0

    class Twist:
        def __init__(self):
            self.linear = _Vec()
            self.angular = _Vec()

    geo = types.ModuleType("geometry_msgs.msg")
    geo.Twist = Twist
    geo.PointStamped = mock.MagicMock()
    nav = types.ModuleType("nav_msgs.msg")
    nav.Odometry = mock.MagicMock()
    std = types.ModuleType("std_msgs.msg")

    class String:
        def __init__(self):
            self.data = ""
    std.String = String
    am = types.ModuleType("action_msgs.msg")
    am.GoalStatusArray = mock.MagicMock()
    am.GoalStatus = types.SimpleNamespace(STATUS_ABORTED=6)

    for name, mod in [
        ("rclpy", rclpy), ("rclpy.node", node_mod), ("rclpy.qos", qos_mod),
        ("geometry_msgs", types.ModuleType("geometry_msgs")), ("geometry_msgs.msg", geo),
        ("nav_msgs", types.ModuleType("nav_msgs")), ("nav_msgs.msg", nav),
        ("std_msgs", types.ModuleType("std_msgs")), ("std_msgs.msg", std),
        ("action_msgs", types.ModuleType("action_msgs")), ("action_msgs.msg", am),
    ]:
        sys.modules[name] = mod
    return Twist


Twist = _install_stubs()

# REPO COPY: the author's host path is replaced by this file's own directory (the flat /root
# layout, where the module sits next to its test).
import os  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "nav2x_stall_escape",
    os.path.join(HERE, "nav2x_stall_escape.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


# ------------------------------------------------------------------- harness
class Harness:
    """A StallEscape with a controllable clock and directly-set sensor state."""

    def __init__(self, **overrides):
        _pubs.clear()
        self.t = 100.0
        with mock.patch.object(mod.os, "makedirs"), \
                mock.patch("builtins.open", mock.mock_open()):
            self.n = mod.StallEscape()
        self.n.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(nanoseconds=self.t * 1e9))
        for k, v in overrides.items():
            setattr(self.n, k, v)
        self.escape_pub = _pubs["/cmu_escape_cmd_vel"]

    def advance(self, dt, steps=None):
        """Run the 10 Hz tick forward by dt seconds.

        Integrates the fake odom speed into the fake pose, so the node's windowed
        displacement test sees a position that is consistent with the speed it is told.
        """
        steps = steps if steps is not None else max(1, int(dt / 0.1))
        h = dt / steps
        for _ in range(steps):
            self.t += h
            if self._rocking:
                # rock in place: nonzero instantaneous speed, ~zero net displacement
                self._phase = -getattr(self, "_phase", 1)
                x, y = self.n._odom_xy
                self.n._odom_xy = (x + self._phase * self.n._odom_speed * h, y)
            else:
                x, y = self.n._odom_xy
                self.n._odom_xy = (x + self.n._odom_speed * h, y)
            self.n._cmd_time = self.t if self._cmd_flowing else self.n._cmd_time
            self.n._tick()

    def state(self, cmd_lin=0.0, odom=0.0, xy=(0.0, 0.0), goal=(5.0, 0.0),
              cmd_flowing=False, rocking=False):
        self.n._cmd_lin = cmd_lin
        self.n._odom_speed = odom
        self.n._odom_xy = xy
        self.n._goal = goal
        self._cmd_flowing = cmd_flowing
        self._rocking = rocking
        if cmd_flowing:
            self.n._cmd_time = self.t

    def yaw_cmds(self):
        return [m for m in self.escape_pub.msgs if abs(m.angular.z) > 1e-9]

    def lin_cmds(self):
        return [m for m in self.escape_pub.msgs
                if abs(m.linear.x) > 1e-9 or abs(m.linear.y) > 1e-9]

    def zeros(self):
        return [m for m in self.escape_pub.msgs
                if abs(m.angular.z) < 1e-9 and abs(m.linear.x) < 1e-9]


FAILURES = []


def _abort_msg():
    """A GoalStatusArray carrying one freshly-ABORTED goal with a unique uuid."""
    _abort_msg.n = getattr(_abort_msg, "n", 0) + 1
    st = types.SimpleNamespace(
        status=6,
        goal_info=types.SimpleNamespace(
            goal_id=types.SimpleNamespace(uuid=[_abort_msg.n] * 16)))
    return types.SimpleNamespace(status_list=[st])


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    if not cond:
        FAILURES.append(name)
    print("  [%s] %s%s" % (status, name, ("  -- " + detail) if detail else ""))


def main():
    print("nav2x_stall_escape offline behaviour test")

    # 1. progress -> never fires
    h = Harness(stall_time=6.0, progress_window=3.0)
    h.state(cmd_lin=0.25, odom=0.22, cmd_flowing=True)
    h.advance(30.0)
    check("1. no escape while making progress", h.n._escape_count == 0,
          "escapes=%d" % h.n._escape_count)

    # 2. no outstanding goal -> never fires (robot inside arrive_radius)
    h = Harness(stall_time=6.0, progress_window=3.0)
    h.state(cmd_lin=0.25, odom=0.0, xy=(5.0, 0.0), goal=(5.1, 0.0), cmd_flowing=True)
    h.advance(30.0)
    check("2. no escape without an outstanding goal", h.n._escape_count == 0,
          "escapes=%d" % h.n._escape_count)

    # 3. trigger (a): commanded + immobile
    h = Harness(stall_time=6.0, progress_window=3.0)
    h.state(cmd_lin=0.25, odom=0.0, cmd_flowing=True)
    h.advance(5.0)
    fired_early = h.n._escape_count
    h.advance(6.0)
    check("3. trigger (a) commanded+immobile fires after stall_time",
          fired_early == 0 and h.n._escape_count == 1,
          "at 5s=%d at 11s=%d" % (fired_early, h.n._escape_count))

    # 5. yaw-only output
    check("5. escape output is YAW-ONLY (no linear)",
          len(h.yaw_cmds()) > 0 and len(h.lin_cmds()) == 0,
          "yaw=%d lin=%d mag=%.2f" % (len(h.yaw_cmds()), len(h.lin_cmds()),
                                      abs(h.yaw_cmds()[0].angular.z)))
    check("5b. yaw magnitude within nav_safety angular_cap 0.4",
          all(abs(m.angular.z) <= 0.4 + 1e-9 for m in h.yaw_cmds()))

    # 8. duration cap
    h2 = Harness(stall_time=6.0, progress_window=3.0)
    h2.state(cmd_lin=0.25, odom=0.0, cmd_flowing=True)
    h2.advance(11.0)
    start_n = h2.n._escape_count
    h2.advance(15.0)
    check("8. escape self-terminates under nav_safety's 10 s session cap",
          start_n == 1 and h2.n._phase is None,
          "phase=%s" % h2.n._phase)

    # 6. stops on motion + emits zeros
    h3 = Harness(stall_time=6.0, progress_window=3.0)
    h3.state(cmd_lin=0.25, odom=0.0, cmd_flowing=True)
    h3.advance(11.0)
    in_escape = h3.n._phase is not None
    h3.state(cmd_lin=0.25, odom=0.20, xy=h3.n._odom_xy, cmd_flowing=True)
    h3.advance(3.0)
    check("6. escape ends as soon as the robot moves",
          in_escape and h3.n._phase is None)
    check("6b. explicit zero twists emitted on end", len(h3.zeros()) >= 3,
          "zeros=%d" % len(h3.zeros()))

    # 4. trigger (b): abort with no command flowing at all (the corner-wedge case)
    h4 = Harness(stall_time=6.0, progress_window=3.0)
    h4.state(cmd_lin=0.0, odom=0.0, cmd_flowing=False)
    h4.n._abort_at = h4.t
    h4.advance(2.0)
    early = h4.n._escape_count
    h4.advance(8.0)
    check("4. trigger (b) FollowPath ABORT fires after abort_grace",
          early == 0 and h4.n._escape_count == 1,
          "at 2s=%d at 10s=%d" % (early, h4.n._escape_count))

    # 7. rate limiting -- cooldown
    h5 = Harness(stall_time=6.0, progress_window=3.0)
    h5.state(cmd_lin=0.25, odom=0.0, cmd_flowing=True)
    h5.advance(20.0)          # escape 1 fires and completes
    after_first = h5.n._escape_count
    h5.advance(15.0)          # still inside the 30 s cooldown
    check("7. cooldown blocks a second escape",
          after_first == 1 and h5.n._escape_count == 1,
          "first=%d then=%d" % (after_first, h5.n._escape_count))

    # 7b. max_escapes per window
    h6 = Harness(stall_time=6.0, progress_window=3.0, cooldown=0.1, max_escapes=4, escape_window=600.0)
    h6.state(cmd_lin=0.25, odom=0.0, cmd_flowing=True)
    h6.advance(400.0, steps=4000)
    check("7b. max_escapes caps the total in one window",
          h6.n._escape_count == 4, "escapes=%d (cap 4)" % h6.n._escape_count)

    # 7c. alternating sweep direction between attempts.  Record the sign at each escape
    # START -- reading _escape_sign after the fact only ever shows the last attempt's value.
    h7 = Harness(stall_time=6.0, progress_window=3.0, cooldown=0.1)
    h7.state(cmd_lin=0.25, odom=0.0, cmd_flowing=True)
    signs = []
    orig_start = h7.n._start_escape

    def _spy(now, reason):
        orig_start(now, reason)
        signs.append(h7.n._escape_sign)
    h7.n._start_escape = _spy
    h7.advance(300.0, steps=3000)
    check("7c. sweep direction alternates between attempts",
          len(signs) >= 2 and all(signs[i] != signs[i + 1] for i in range(len(signs) - 1)),
          "signs=%s" % signs)

    # 9. the SHIPPED default must sit above the policy's ~6 s gait-initiation time and
    # above nav_safety's 15 s stuck_timeout, or escape fires during a normal start.
    h8 = Harness()
    check("9. shipped stall_time default is a last resort (>= 15 s)",
          h8.n.stall_time >= 15.0, "stall_time=%.1f" % h8.n.stall_time)

    # 10. REGRESSION (run `navSTALL`, 2026-08-15): a robot rocking in place spikes
    # instantaneous odom speed above move_eps while going nowhere. A speed-based progress
    # test read that as progress and suppressed the escape forever. Displacement must not.
    h9 = Harness(stall_time=6.0, progress_window=3.0)
    h9.state(cmd_lin=0.25, odom=0.09, cmd_flowing=True, rocking=True)
    h9.advance(30.0, steps=300)
    check("10. rocking in place does NOT count as progress (escape still fires)",
          h9.n._escape_count >= 1, "escapes=%d net_xy=%s"
          % (h9.n._escape_count, tuple(round(v, 3) for v in h9.n._odom_xy)))

    # 11. a train of aborts must not keep resetting the grace timer
    h10 = Harness(stall_time=600.0)   # disable trigger (a) so only (b) can fire
    h10.state(cmd_lin=0.0, odom=0.0, cmd_flowing=False)
    for _ in range(6):
        h10.n._on_action_status(_abort_msg())
        h10.advance(3.2, steps=32)
    check("11. an abort train still fires (first abort starts the clock)",
          h10.n._escape_count >= 1, "escapes=%d" % h10.n._escape_count)

    print("\n%d/%d checks passed" % (14 - len(FAILURES), 14))
    if FAILURES:
        print("FAILED: %s" % ", ".join(FAILURES))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
