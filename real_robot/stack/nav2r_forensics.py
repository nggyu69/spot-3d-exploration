#!/usr/bin/env python3
"""nav2r_forensics.py -- REAL-Spot port of nav2x_stop_forensics.py.

Live one-line verdict for every robot stop in the real Nav2/MPPI chain. Passive observer; user
runs it in a terminal (the protected /root/stop_forensics.py stays untouched -- that one watches
the CMU pathFollower chain). This watches the A*-seed -> MPPI -> cap_floor -> nav_safety chain:

  ODOM_TOPIC (/spot/odometry)   robot speed
  /way_point                    explorer/manual goal (PointStamped, map frame) + goal age
  /nav2x/seed_path              A* seed relay output -- fresh = relay actively driving this goal
  MPPI_CMD_TOPIC (/nav2r_ctrl_cmd)  RAW MPPI controller output (before cap_floor/nav_safety)
  FINAL_CMD_TOPIC (/spot/cmd_vel)   final command to the BD driver (after nav_safety)
  SCAN_TOPIC (/scan)            forward clearance (to spot nav_safety's ~0.50 m scan gate)
  + TF map<-spot/body           robot pose in the goal frame (for in-radius / settle)

When the robot transitions moving -> stopped while a goal is active, prints ONE line naming the
most likely culprit:

  SETTLING       within ARRIVE_RADIUS of the goal -> clean arrival, relay stopped resending
  SAFETY_GATE    MPPI still commands motion but /spot/cmd_vel ~zero AND forward scan < gate
                 -> nav_safety's scan gate stopped it (wall/obstacle in front)
  MPPI_NO_TRAJ   goal active, not in radius, RAW MPPI output ~zero
                 -> MPPI found no valid trajectory on its costmap (boxed in / no seed)
  GOAL_EXPIRED   goal stale (no fresh /way_point) and the relay seed went quiet, not at goal
                 -> explorer abandoned/rotated the target (min_hold / blacklist)
  CMD_IGNORED    /spot/cmd_vel commands >= walk threshold but the robot doesn't move
                 -> BD-side (gait not executing, lease stolen by tablet, e-stop, padding)
  NO_GOAL        no active goal -> normal idle

REAL DELTAS vs sim: odom/cmd/scan topics + base frame are env-driven to the real names; MPPI is
read RAW (/nav2r_ctrl_cmd) so MPPI_NO_TRAJ reflects the controller, not the floored output.
USE_SIM_TIME env, default false.

Run inside spot_container:  python3 /root/nav2r_forensics.py
Env: ARRIVE_RADIUS (0.35) SCAN_GATE_M (0.50) SCAN_GATE_DEG (30) MAP_FRAME (map) BASE_FRAME (spot/body)
     ODOM_TOPIC (/spot/odometry) MPPI_CMD_TOPIC (/nav2r_ctrl_cmd) FINAL_CMD_TOPIC (/spot/cmd_vel)
     SCAN_TOPIC (/scan) USE_SIM_TIME (false)
"""
import math
import os
import time

import rclpy
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
import tf2_ros
from rclpy.duration import Duration

STOP_V = 0.03
MOVE_V = 0.08
DWELL_S = 1.5
RE_EMIT_S = float(os.environ.get("RE_EMIT_S", "15.0"))   # re-emit verdict every N s while still stalled
WALK_LIN = 0.05          # commanded lin at/above this = "wants to move"
WALK_ANG = 0.10
ARRIVE_RADIUS = float(os.environ.get("ARRIVE_RADIUS", "0.35"))
SCAN_GATE_M = float(os.environ.get("SCAN_GATE_M", "0.50"))
SCAN_GATE_DEG = float(os.environ.get("SCAN_GATE_DEG", "30"))
MAP_FRAME = os.environ.get("MAP_FRAME", "map")
BASE_FRAME = os.environ.get("BASE_FRAME", "spot/body")
ODOM_TOPIC = os.environ.get("ODOM_TOPIC", "/spot/odometry")
MPPI_CMD_TOPIC = os.environ.get("MPPI_CMD_TOPIC", "/nav2r_ctrl_cmd")
FINAL_CMD_TOPIC = os.environ.get("FINAL_CMD_TOPIC", "/spot/cmd_vel")
SCAN_TOPIC = os.environ.get("SCAN_TOPIC", "/scan")
USE_SIM_TIME = os.environ.get("USE_SIM_TIME", "false").lower() in ("1", "true", "yes")


class Forensics(Node):
    def __init__(self):
        super().__init__("nav2r_forensics")
        self.set_parameters(
            [rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, USE_SIM_TIME)])
        self.v = 0.0
        self.moving = False
        self.stop_since = None
        self.last_emit = None
        self.mppi = (0.0, 0.0)      # RAW MPPI (before cap_floor / nav_safety)
        self.mppi_t = 0.0
        self.final = (0.0, 0.0)     # final /spot/cmd_vel (after nav_safety)
        self.final_t = 0.0
        self.seed_t = 0.0
        self.seed_len = 0
        self.goal = None            # (x,y) map frame
        self.goal_t = 0.0
        self.scan_fwd = 999.0
        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)
        self.create_subscription(Odometry, ODOM_TOPIC, self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Twist, MPPI_CMD_TOPIC, self.on_mppi, 10)
        self.create_subscription(Twist, FINAL_CMD_TOPIC, self.on_final, 10)
        self.create_subscription(Path, "/nav2x/seed_path", self.on_seed, 10)
        self.create_subscription(PointStamped, "/way_point", self.on_goal, 10)
        self.create_subscription(LaserScan, SCAN_TOPIC, self.on_scan, qos_profile_sensor_data)
        self.create_timer(0.2, self.tick)
        print("nav2r_forensics up -- one line per stop event (MPPI chain, real Spot)", flush=True)

    def on_odom(self, m):
        self.v = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)

    def on_mppi(self, m):
        self.mppi = (m.linear.x, m.angular.z)
        self.mppi_t = time.monotonic()

    def on_final(self, m):
        self.final = (m.linear.x, m.angular.z)
        self.final_t = time.monotonic()

    def on_seed(self, m):
        self.seed_t = time.monotonic()
        self.seed_len = len(m.poses)

    def on_goal(self, m):
        g = (round(m.point.x, 2), round(m.point.y, 2))
        if self.goal is None or abs(g[0] - self.goal[0]) > 0.3 or abs(g[1] - self.goal[1]) > 0.3:
            self.goal = g
            self.goal_t = time.monotonic()
            print(f"{time.strftime('%H:%M:%S')} GOAL -> {g}", flush=True)
        else:
            self.goal = g
            self.goal_t = time.monotonic()

    def on_scan(self, m):
        half = math.radians(SCAN_GATE_DEG)
        best = 999.0
        a = m.angle_min
        for r in m.ranges:
            if -half <= a <= half and math.isfinite(r) and r > 0.0:
                best = min(best, r)
            a += m.angle_increment
        self.scan_fwd = best

    def _robot_xy(self):
        try:
            tf = self.tf_buf.lookup_transform(MAP_FRAME, BASE_FRAME, rclpy.time.Time(),
                                              timeout=Duration(seconds=0.1))
            return (tf.transform.translation.x, tf.transform.translation.y)
        except Exception:
            return None

    def verdict(self, now):
        mppi_lin, mppi_ang = self.mppi
        fin_lin, fin_ang = self.final
        if self.goal is None:
            return "NO_GOAL (idle)"
        goal_age = now - self.goal_t
        seed_age = now - self.seed_t if self.seed_t else 999.0
        rob = self._robot_xy()
        dist = math.hypot(self.goal[0] - rob[0], self.goal[1] - rob[1]) if rob else None
        if dist is not None and dist <= ARRIVE_RADIUS:
            return f"SETTLING (in radius, dist={dist:.2f}<={ARRIVE_RADIUS} -> clean arrival)"
        if abs(fin_lin) >= WALK_LIN or abs(fin_ang) >= WALK_ANG:
            return (f"CMD_IGNORED ({FINAL_CMD_TOPIC} lin={fin_lin:.2f} ang={fin_ang:.2f} but robot "
                    "not moving -> BD-side: gait/lease/e-stop/padding)")
        if (abs(mppi_lin) >= WALK_LIN or abs(mppi_ang) >= WALK_ANG) and abs(fin_lin) < 0.02:
            if self.scan_fwd < SCAN_GATE_M:
                return (f"SAFETY_GATE (MPPI wants lin={mppi_lin:.2f} but {FINAL_CMD_TOPIC}~0; "
                        f"forward scan {self.scan_fwd:.2f}m < {SCAN_GATE_M}m -> nav_safety scan gate)")
            return (f"SAFETY_GATE? (MPPI wants lin={mppi_lin:.2f} but {FINAL_CMD_TOPIC}~0; forward "
                    f"scan {self.scan_fwd:.2f}m clear -> nav_safety zeroed for another reason)")
        if goal_age > 5.0 and seed_age > 2.0:
            d = f"{dist:.2f}" if dist is not None else "?"
            return (f"GOAL_EXPIRED (goal {goal_age:.0f}s old, seed quiet {seed_age:.1f}s, "
                    f"dist={d} -> explorer abandoned/rotated target)")
        d = f"{dist:.2f}" if dist is not None else "?"
        return (f"MPPI_NO_TRAJ (goal active dist={d}, MPPI out~0 lin={mppi_lin:.2f} -> no valid "
                f"trajectory on costmap; seed_age={seed_age:.1f}s len={self.seed_len})")

    def tick(self):
        now = time.monotonic()
        if self.v > MOVE_V:
            if not self.moving:
                print(f"{time.strftime('%H:%M:%S')} MOVING (v={self.v:.2f})", flush=True)
            self.moving = True
            self.stop_since = None
            self.last_emit = None
            return
        if self.v < STOP_V and self.moving:
            if self.stop_since is None:
                self.stop_since = now
            dur = now - self.stop_since
            # emit at first dwell, then RE-EMIT every RE_EMIT_S while STILL stalled (persistent
            # stall visibility with cumulative duration) instead of one line then silence.
            if dur > DWELL_S and (self.last_emit is None or now - self.last_emit >= RE_EMIT_S):
                tag = "STOPPED" if self.last_emit is None else "STILL-STOPPED"
                print(f"{time.strftime('%H:%M:%S')} *** {tag} [{dur:.0f}s]: {self.verdict(now)}",
                      flush=True)
                self.last_emit = now


def main():
    rclpy.init()
    n = Forensics()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
