#!/usr/bin/env python3
"""stop_forensics.py — live one-line verdicts for every robot stop.

Watches speed (/spot/odometry), the command chain (/cmu_cmd_vel_stamped from
pathFollower, /spot/cmd_vel after safety), the local plan (/path age) and the
goal (/way_point). When the robot transitions moving -> stopped while a goal is
active, prints ONE line naming the most likely culprit:

  GOAL_SWITCHED      goal changed within the last 3 s -> explorer yanked the target
  SAFETY_ZERO        pathFollower still commands motion but /spot/cmd_vel is zero
                     -> nav_safety gate (scan stop) or adapter gate zeroed it
  PLANNER_BLOCKED    pathFollower output is zero AND /path is stale (>2 s)
                     -> localPlanner found no feasible path (terrain obstacle)
  PF_IDLE            pathFollower zero but /path fresh -> follower thinks it
                     arrived (stopDis) or is aligning
  CMD_IGNORED        /spot/cmd_vel commands >= walk threshold but robot doesn't
                     move -> BD-side (lease/threshold/obstacle padding)
  NO_GOAL            no active goal -> normal idle

Run inside spot_container:
  python3 /root/stop_forensics.py
"""
import time

import rclpy
from geometry_msgs.msg import PointStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node

STOP_V = 0.03      # below this = stopped
MOVE_V = 0.08      # above this = moving
DWELL_S = 1.5      # must be stopped this long to count as a stop event


class StopForensics(Node):
    def __init__(self):
        super().__init__('stop_forensics')
        self.v = 0.0
        self.moving = False
        self.stop_since = None
        self.reported = False
        self.pf_cmd = (0.0, 0.0)
        self.pf_t = 0.0
        self.safety_cmd = (0.0, 0.0)
        self.safety_t = 0.0
        self.path_t = 0.0
        self.path_len = 0
        self.goal = None
        self.goal_t = 0.0
        self.create_subscription(Odometry, '/spot/odometry', self.on_odom, 10)
        self.create_subscription(TwistStamped, '/cmu_cmd_vel_stamped', self.on_pf, 10)
        self.create_subscription(Twist, '/spot/cmd_vel', self.on_safety, 10)
        self.create_subscription(Path, '/path', self.on_path, 10)
        self.create_subscription(PointStamped, '/way_point', self.on_goal, 10)
        self.create_timer(0.2, self.tick)
        print("stop_forensics up — one line per stop event", flush=True)

    def on_odom(self, m):
        self.v = (m.twist.twist.linear.x ** 2 + m.twist.twist.linear.y ** 2) ** 0.5

    def on_pf(self, m):
        self.pf_cmd = (m.twist.linear.x, m.twist.angular.z)
        self.pf_t = time.monotonic()

    def on_safety(self, m):
        self.safety_cmd = (m.linear.x, m.angular.z)
        self.safety_t = time.monotonic()

    def on_path(self, m):
        self.path_t = time.monotonic()
        self.path_len = len(m.poses)

    def on_goal(self, m):
        g = (round(m.point.x, 2), round(m.point.y, 2))
        if self.goal is None or abs(g[0] - self.goal[0]) > 0.3 or abs(g[1] - self.goal[1]) > 0.3:
            self.goal = g
            self.goal_t = time.monotonic()
            print(f"{time.strftime('%H:%M:%S')} GOAL -> {g}", flush=True)
        else:
            self.goal = g

    def verdict(self, now):
        pf_lin, _ = self.pf_cmd
        saf_lin, saf_ang = self.safety_cmd
        goal_age = now - self.goal_t if self.goal else None
        path_age = now - self.path_t if self.path_t else 999.0
        if self.goal is None:
            return "NO_GOAL (idle)"
        if goal_age is not None and goal_age < 3.0:
            return f"GOAL_SWITCHED (new goal {self.goal} {goal_age:.1f}s ago -> stop+turn)"
        if abs(saf_lin) >= 0.14 or abs(saf_ang) >= 0.15:
            return (f"CMD_IGNORED (robot told lin={saf_lin:.2f} ang={saf_ang:.2f} "
                    "but not moving -> BD-side: lease/threshold/padding)")
        if abs(pf_lin) > 0.02 and abs(saf_lin) < 0.02:
            return (f"SAFETY_ZERO (pathFollower wants lin={pf_lin:.2f} but safety/adapter "
                    "outputs zero -> scan gate or shaping gate)")
        if abs(pf_lin) <= 0.02 and path_age > 2.0:
            return (f"PLANNER_BLOCKED (pathFollower idle, /path stale {path_age:.1f}s "
                    "-> localPlanner has no feasible path: terrain obstacle ahead)")
        if abs(pf_lin) <= 0.02:
            return f"PF_IDLE (path fresh {path_age:.1f}s, len={self.path_len} -> arrival dwell or aligning)"
        return (f"UNCLASSIFIED (pf={pf_lin:.2f} safety={saf_lin:.2f} "
                f"path_age={path_age:.1f}s goal_age={goal_age:.0f}s)")

    def tick(self):
        now = time.monotonic()
        if self.v > MOVE_V:
            if not self.moving:
                print(f"{time.strftime('%H:%M:%S')} MOVING (v={self.v:.2f})", flush=True)
            self.moving = True
            self.stop_since = None
            self.reported = False
            return
        if self.v < STOP_V and self.moving:
            if self.stop_since is None:
                self.stop_since = now
            elif now - self.stop_since > DWELL_S and not self.reported:
                print(f"{time.strftime('%H:%M:%S')} *** STOPPED: {self.verdict(now)}", flush=True)
                self.reported = True
                self.moving = False


def main():
    rclpy.init()
    n = StopForensics()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
