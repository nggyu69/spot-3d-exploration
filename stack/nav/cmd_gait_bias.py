#!/usr/bin/env python3
"""cmd_gait_bias.py -- guarantee a non-zero yaw command whenever a linear command is active.

WHY (measured on the Isaac stage-1d Spot policy, ramp_world, 2026-07-29):

  vx=0.30 wz=0.00  12 s from standstill -> 0.00 m      (no gait at all)
  vx=0.20 wz=0.00  12 s while walking   -> 0.23 m      (0.02 m/s)
  vx=0.20 wz=0.15  12 s from standstill -> 1.07 m      (walks, but turns hard)
  vx=0.25 wz=0.04  12 s from standstill -> 2.13 m      (0.18 m/s -- 0.04 already suffices)
  vx=0.25 wz=0.08  12 s from standstill -> 2.02 m

The policy will not initiate or sustain a gait on a pure-straight command: it is the ANGULAR
channel, not the linear magnitude, that gates walking. Every commanded vx from 0.06 to 0.30
produced ~zero translation with wz=0. This is a property of the trained policy, not of nav2 --
so nav2 has to be taught to never ask for exactly straight.

Consequence for the nav chain: MPPI drives fine along a curving path (its wz is naturally
non-zero) but stalls on the straight final approach, where wz -> 0 and the robot stops ~1.3 m
short of every goal while nav_safety correctly reports it stuck.

This node passes commands through untouched whenever |wz| is already >= wz_min. Only when a
linear command is active AND |wz| is below wz_min does it inject +/- wz_min, alternating the
sign to keep the INTEGRAL of injected yaw near zero so the robot weaves slightly instead of
spiralling. Sign is held for hold_s (a fast alternation averages to zero and the policy reads
it as straight again).

Params: in_topic, out_topic, wz_min, lin_eps, hold_s.
"""
import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class GaitBias(Node):
    def __init__(self):
        super().__init__('cmd_gait_bias')
        p = self.declare_parameter
        self.in_topic = str(p('in_topic', '/nav2x_capped_cmd').value)
        self.out_topic = str(p('out_topic', '/cmu_cmd_vel').value)
        self.wz_min = float(p('wz_min', 0.06).value)
        self.lin_eps = float(p('lin_eps', 0.02).value)
        self.hold_s = float(p('hold_s', 1.5).value)

        self.pub = self.create_publisher(Twist, self.out_topic, 10)
        self.create_subscription(Twist, self.in_topic, self._on, 10)

        self.sign = 1.0
        self.injected_yaw = 0.0      # running integral of injected yaw (rad)
        self.last_switch = None
        self.last_t = None
        self.n_in = 0
        self.n_injected = 0
        self.create_timer(20.0, self._report)
        self.get_logger().info(
            "cmd_gait_bias: %s -> %s, wz_min=%.3f rad/s, lin_eps=%.3f, hold=%.1fs "
            "(injects yaw ONLY when a linear command is active and |wz| < wz_min)"
            % (self.in_topic, self.out_topic, self.wz_min, self.lin_eps, self.hold_s))

    def _on(self, m):
        self.n_in += 1
        now = self.get_clock().now().nanoseconds * 1e-9
        dt = 0.0 if self.last_t is None else max(0.0, min(0.5, now - self.last_t))
        self.last_t = now

        out = Twist()
        out.linear.x = m.linear.x
        out.linear.y = m.linear.y
        out.linear.z = m.linear.z
        out.angular.x = m.angular.x
        out.angular.y = m.angular.y
        out.angular.z = m.angular.z

        moving = math.hypot(m.linear.x, m.linear.y) > self.lin_eps
        if moving and abs(m.angular.z) < self.wz_min:
            if self.last_switch is None:
                self.last_switch = now
            # Flip when the hold expires, choosing the sign that unwinds the accumulated
            # injected yaw -- so the weave stays centred on the commanded heading.
            if now - self.last_switch >= self.hold_s:
                self.sign = -1.0 if self.injected_yaw > 0 else 1.0
                self.last_switch = now
            out.angular.z = self.sign * self.wz_min
            self.injected_yaw += out.angular.z * dt
            self.n_injected += 1
        else:
            # Real steering commands decay the bookkeeping; no injection needed.
            self.last_switch = None
            self.injected_yaw *= 0.99

        self.pub.publish(out)

    def _report(self):
        pct = 100.0 * self.n_injected / max(self.n_in, 1)
        self.get_logger().info("cmd_gait_bias: %d msgs, injected on %d (%.0f%%), residual injected yaw %.2f rad"
                               % (self.n_in, self.n_injected, pct, self.injected_yaw))


def main():
    rclpy.init()
    rclpy.spin(GaitBias())


if __name__ == '__main__':
    main()
