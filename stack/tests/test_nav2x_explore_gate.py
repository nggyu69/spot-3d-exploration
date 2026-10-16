#!/usr/bin/env python3
"""Offline behaviour test for nav2x_explore_gate.py (rclpy stubbed, fake clock).

Properties checked -- each one is a way the gate could silently break the chain:

  1. a first goal is forwarded (the gate is not a filter by default)
  2. an ordinary republish (no failure) is forwarded -- the relay's own anti-churn,
     not this node, owns duplicate suppression during normal driving
  3. after FAILED, an identical republish is DROPPED (the bug this node exists for)
  4. after FAILED, a genuinely different goal is FORWARDED and clears the latch
  5. relay ACCEPTED / ARRIVED clear the latch
  6. `same_eps` matches the relay's own 0.15 m identity test at the boundary
  7. retry_after > 0 re-allows exactly one identical republish, then re-latches only
     on a fresh FAILED
  8. status parsing survives every status string nav2x_goal_relay2.py emits
  9. the gate never invents a goal: forwards <= inbound

Run: python3 test_nav2x_explore_gate.py
"""

import os
import sys
import types
import unittest.mock as mock

HERE = os.path.dirname(os.path.abspath(__file__))


def _install_stubs():
    rclpy = types.ModuleType("rclpy")
    rclpy.init = lambda *a, **k: None
    rclpy.shutdown = lambda *a, **k: None
    rclpy.spin = lambda *a, **k: None
    node_mod = types.ModuleType("rclpy.node")

    class _FakeNode(object):
        def __init__(self, name):
            self._name = name

        def declare_parameter(self, n, d):
            return types.SimpleNamespace(value=d)

        def create_publisher(self, *a, **k):
            return mock.MagicMock()

        def create_subscription(self, *a, **k):
            return None

        def create_timer(self, *a, **k):
            return None

        def get_logger(self):
            return mock.MagicMock()

    node_mod.Node = _FakeNode
    qos_mod = types.ModuleType("rclpy.qos")
    for n in ("QoSProfile", "ReliabilityPolicy", "HistoryPolicy"):
        setattr(qos_mod, n, mock.MagicMock())
    rclpy.node = node_mod
    rclpy.qos = qos_mod
    geo = types.ModuleType("geometry_msgs.msg")
    geo.PointStamped = mock.MagicMock()
    std = types.ModuleType("std_msgs.msg")

    class String(object):
        def __init__(self):
            self.data = ""

    std.String = String
    for name, mod in [
        ("rclpy", rclpy), ("rclpy.node", node_mod), ("rclpy.qos", qos_mod),
        ("geometry_msgs", types.ModuleType("geometry_msgs")), ("geometry_msgs.msg", geo),
        ("std_msgs", types.ModuleType("std_msgs")), ("std_msgs.msg", std),
    ]:
        sys.modules[name] = mod


_install_stubs()

import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "nav2x_explore_gate", os.path.join(HERE, "nav2x_explore_gate.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

GateLogic = mod.GateLogic
parse_status = mod.parse_status

RESULTS = []


def check(name, cond):
    RESULTS.append((name, bool(cond)))
    print(("PASS  " if cond else "FAIL  ") + name)


# 1 / 2 -- pass-through is the default
g = GateLogic()
check("1 first goal forwarded", g.on_waypoint((1.0, 2.0), 0.0) is True)
check("2 ordinary republish forwarded (no failure latch)",
      all(g.on_waypoint((1.0, 2.0), t) for t in (1.0, 2.0, 3.0)))
check("2b nothing dropped while healthy", g.n_dropped == 0)

# 3 -- the bug this node exists for
g = GateLogic()
g.on_waypoint((5.0, 3.5), 0.0)
g.on_status("FAILED goal=(5.00, 3.50) reason=abort retries=5")
g.note_time(10.0)
dropped = [g.on_waypoint((5.0, 3.5), 10.0 + i) for i in range(1, 6)]
check("3 identical republishes dropped after FAILED", not any(dropped))
check("3b drop counter advanced", g.n_dropped == 5)
check("3c latch counted once", g.n_latched == 1)

# 4 -- a genuinely new target gets through and clears the latch
check("4 different goal forwarded after FAILED", g.on_waypoint((2.0, -1.0), 20.0) is True)
check("4b latch cleared", g.failed_goal is None and g.n_latch_cleared == 1)
check("4c subsequent republishes of the new goal flow",
      g.on_waypoint((2.0, -1.0), 21.0) is True)

# 5 -- relay-side clears
g = GateLogic()
g.on_status("FAILED goal=(1.00, 1.00) reason=x retries=5")
g.on_status("ACCEPTED goal=(9.00, 9.00)")
check("5 ACCEPTED clears the latch", g.failed_goal is None)
g.on_status("FAILED goal=(1.00, 1.00) reason=x retries=5")
g.on_status("ARRIVED goal=(1.00, 1.00) err=0.20")
check("5b ARRIVED clears the latch", g.failed_goal is None)

# 6 -- boundary matches the relay's own 0.15 m identity test
g = GateLogic(same_eps=0.15)
g.on_status("FAILED goal=(0.00, 0.00) reason=x retries=5")
check("6 0.10 m away is 'identical' -> dropped", g.on_waypoint((0.10, 0.0), 1.0) is False)
check("6b 0.20 m away is 'different' -> forwarded", g.on_waypoint((0.20, 0.0), 2.0) is True)

# 7 -- retry_after
g = GateLogic(same_eps=0.15, retry_after=30.0)
g.on_status("FAILED goal=(4.00, 4.00) reason=x retries=5")
g.note_time(100.0)
check("7 identical dropped before retry_after", g.on_waypoint((4.0, 4.0), 120.0) is False)
check("7b identical allowed once after retry_after",
      g.on_waypoint((4.0, 4.0), 131.0) is True)
check("7c and stays open until the next FAILED",
      g.on_waypoint((4.0, 4.0), 132.0) is True and g.n_retry_allowed == 1)

# 8 -- every status string nav2x_goal_relay2.py emits
cases = [
    ("ACCEPTED goal=(-1.25, 3.00)", 'ACCEPTED', (-1.25, 3.0)),
    ("ABORT retry=2/5 reason=abort", 'ABORT', None),
    ("FAILED goal=(5.00, -3.50) reason=abort retries=5", 'FAILED', (5.0, -3.5)),
    ("ARRIVED goal=(0.00, 0.00) err=0.24", 'ARRIVED', (0.0, 0.0)),
    ("", 'OTHER', None),
]
ok = all(parse_status(t) == (k, xy) for t, k, xy in cases)
check("8 status parsing covers every relay status", ok)

# 9 -- never invents goals
g = GateLogic()
g.on_status("FAILED goal=(1.00, 1.00) reason=x retries=5")
for i in range(20):
    g.on_waypoint((1.0, 1.0), float(i))
g.on_waypoint((8.0, 8.0), 21.0)
check("9 forwards <= inbound", g.n_fwd <= g.n_in and g.n_fwd == 1 and g.n_in == 21)

n_pass = sum(1 for _, ok_ in RESULTS if ok_)
print("\n%d/%d PASS" % (n_pass, len(RESULTS)))
sys.exit(0 if n_pass == len(RESULTS) else 1)
