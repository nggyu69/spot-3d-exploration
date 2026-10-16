#!/usr/bin/env python3
"""odom_vel_shim.py -- republish Isaac's /odom with a real velocity in twist.twist.

WHY: Isaac's odometry publisher fills pose only; twist.twist is identically zero. Two
consumers read that field and both break silently on it:
  * nav_safety.py (PROTECTED) computes odom_speed = hypot(twist.linear.x, y) and fires its
    stuck watchdog whenever it commands motion and reads ~0 back -- so EVERY goal was aborted
    about every stuck_timeout seconds even while the robot was walking normally.
  * MPPI's controller_server takes its current-velocity feedback from odom_topic, so it
    plans every rollout as if starting from rest.
Rather than disabling the watchdog (it is a real safety function), this fills the field in:
finite-difference the ground-truth pose and rotate the world-frame delta into the body frame,
which is what a real odometry source reports.

Params: in_topic (/odom), out_topic (/odom_vel), alpha (EMA smoothing, 0 = none).
"""
import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import Odometry


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Shim(Node):
    def __init__(self):
        super().__init__('odom_vel_shim')
        p = self.declare_parameter
        self.in_topic = str(p('in_topic', '/odom').value)
        self.out_topic = str(p('out_topic', '/odom_vel').value)
        self.alpha = float(p('alpha', 0.3).value)      # EMA on the differenced velocity
        self.max_dt = float(p('max_dt', 0.5).value)    # ignore gaps longer than this

        qos = QoSProfile(depth=10, reliability=QoSReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST)
        self.pub = self.create_publisher(Odometry, self.out_topic, 10)
        self.create_subscription(Odometry, self.in_topic, self._on, qos)

        self.prev = None            # (t, x, y, z, yaw)
        self.vx = self.vy = self.vz = self.wz = 0.0
        self.n = 0
        self.create_timer(20.0, self._report)
        self.get_logger().info(
            "odom_vel_shim: %s -> %s (pose finite-difference -> body-frame twist, alpha=%.2f)"
            % (self.in_topic, self.out_topic, self.alpha))

    def _on(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p = m.pose.pose.position
        yaw = yaw_of(m.pose.pose.orientation)
        if self.prev is not None:
            t0, x0, y0, z0, yaw0 = self.prev
            dt = t - t0
            if 1e-4 < dt < self.max_dt:
                # world-frame delta -> body frame (rotate by -yaw)
                dxw, dyw = (p.x - x0) / dt, (p.y - y0) / dt
                c, s = math.cos(-yaw), math.sin(-yaw)
                vx, vy = dxw * c - dyw * s, dxw * s + dyw * c
                vz = (p.z - z0) / dt
                dyaw = math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))
                wz = dyaw / dt
                a = self.alpha
                self.vx = a * self.vx + (1 - a) * vx
                self.vy = a * self.vy + (1 - a) * vy
                self.vz = a * self.vz + (1 - a) * vz
                self.wz = a * self.wz + (1 - a) * wz
        self.prev = (t, p.x, p.y, p.z, yaw)

        out = m
        out.twist.twist.linear.x = self.vx
        out.twist.twist.linear.y = self.vy
        out.twist.twist.linear.z = self.vz
        out.twist.twist.angular.z = self.wz
        self.pub.publish(out)
        self.n += 1

    def _report(self):
        self.get_logger().info("odom_vel_shim: %d msgs, v=(%.3f, %.3f) |v|=%.3f wz=%.3f"
                               % (self.n, self.vx, self.vy, math.hypot(self.vx, self.vy), self.wz))


def main():
    rclpy.init()
    rclpy.spin(Shim())


if __name__ == '__main__':
    main()
