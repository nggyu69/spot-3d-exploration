#!/usr/bin/env python3
"""nav2r_cap_floor.py -- REAL-Spot shaping node between MPPI output and nav_safety input.

Sits in the real Nav2 chain as:
    MPPI controller_server (IN_TOPIC, default /nav2r_ctrl_cmd)
      -> nav2r_cap_floor  (this node)
      -> /cmu_cmd_vel  -> nav_safety.py (sole /spot/cmd_vel owner, final cap + scan gate)

Applies exactly and only, per command:
  * linear cap    |lin_x| <= LIN_CAP, |lin_y| <= LIN_CAP        (default 0.30)
  * angular cap   |ang_z| <= ANG_CAP                            (default 0.4)
  * forward/reverse floor  on linear.x: if the controller intends drive along x
        (EPS < |lin_x| < LIN_FLOOR) bump |lin_x| up to LIN_FLOOR, keeping sign.
        SYMMETRIC (both signs) because MPPI now samples reverse (vx_min -0.15), and
        Boston Dynamics silently ignores forward commands below ~0.13-0.15 m/s
        (hardware-proven; the "LIN_FLOOR 0.15" demo10 semantics).
  * lateral floor on linear.y: same rule with LAT_FLOOR / LAT_FLOOR_EPS. The BD
        LATERAL walk threshold is UNKNOWN on hardware -- default mirrors LIN_FLOOR
        (0.15) but is a separate param so it can be tuned or disabled (LAT_FLOOR=0.0)
        independently. See HARDWARE_PORT_CHECKLIST.md "lateral floor" test item.

WHY THIS NODE EXISTS (vs the sim nav2x chain, where MPPI fed /cmu_cmd_vel directly):
  1. nav_safety.py is PROTECTED and does NOT apply a floor -- it only caps + scan-gates.
     On real, BD ignores sub-threshold commands, so an explicit floor is required and
     nav_safety cannot provide it. This node adds it without touching nav_safety.
  2. CRITICAL vs the ab_cap_floor.py ancestor: that node DROPPED linear.y (read only
     lin.x / ang.z). MPPI is now motion_model Omni (vy_max 0.2); dropping y would kill
     strafe. This node passes, caps, AND floors linear.y.

The floor uses an EPS lower guard so it NEVER injects motion onto an axis the controller
left near-zero (e.g. a mostly-forward command with |lin_y| < LAT_FLOOR_EPS keeps y as-is --
no phantom strafe). If a small-but-real y on a forward drive gets amplified in practice,
raise LAT_FLOOR_EPS or set LAT_FLOOR=0.0 (checklist covers this).

Env:
  IN_TOPIC   raw controller command topic   (default /nav2r_ctrl_cmd)
  IN_TYPE    twist | twiststamped            (default twist -- nav2 controller_server emits Twist)
  OUT_TOPIC  shaped command to nav_safety    (default /cmu_cmd_vel)
  CAP_LIN / CAP_ANG                          (default 0.30 / 0.4)
  LIN_FLOOR  forward/reverse x floor         (default 0.15)   LIN_FLOOR_EPS (default 0.02)
  LAT_FLOOR  lateral y floor                 (default 0.15)   LAT_FLOOR_EPS (default 0.05)
  USE_SIM_TIME                               (default false)
  LOG_DIR / PREFIX  -> writes <prefix>_capfloor_pids.txt
"""
import os
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, TwistStamped

IN_TOPIC = os.environ.get("IN_TOPIC", "/nav2r_ctrl_cmd")
IN_TYPE = os.environ.get("IN_TYPE", "twist").lower()
OUT_TOPIC = os.environ.get("OUT_TOPIC", "/cmu_cmd_vel")
CAP_LIN = float(os.environ.get("CAP_LIN", "0.30"))
CAP_ANG = float(os.environ.get("CAP_ANG", "0.4"))
LIN_FLOOR = float(os.environ.get("LIN_FLOOR", "0.15"))
LIN_FLOOR_EPS = float(os.environ.get("LIN_FLOOR_EPS", "0.02"))
LAT_FLOOR = float(os.environ.get("LAT_FLOOR", "0.15"))
LAT_FLOOR_EPS = float(os.environ.get("LAT_FLOOR_EPS", "0.05"))
USE_SIM_TIME = os.environ.get("USE_SIM_TIME", "false").lower() in ("1", "true", "yes")


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _floor(v, floor, eps):
    """Symmetric magnitude floor with an EPS lower guard: only an axis the controller is
    already driving (eps < |v| < floor) is bumped to +/-floor; |v| <= eps is left untouched
    (no phantom motion), |v| >= floor passes through."""
    if floor <= 0.0:
        return v
    a = abs(v)
    if eps < a < floor:
        return floor if v > 0.0 else -floor
    return v


class CapFloor(Node):
    def __init__(self):
        super().__init__("nav2r_cap_floor")
        self.set_parameters(
            [rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, USE_SIM_TIME)])
        self.pub = self.create_publisher(Twist, OUT_TOPIC, 10)
        if IN_TYPE == "twiststamped":
            self.create_subscription(TwistStamped, IN_TOPIC, self._on_stamped, 20)
        else:
            self.create_subscription(Twist, IN_TOPIC, self._on_twist, 20)
        self.get_logger().info(
            "nav2r_cap_floor: %s(%s) -> %s | cap lin=%.3f ang=%.3f | floor x=%.3f(eps %.3f) "
            "y=%.3f(eps %.3f) | sim_time=%s"
            % (IN_TOPIC, IN_TYPE, OUT_TOPIC, CAP_LIN, CAP_ANG, LIN_FLOOR, LIN_FLOOR_EPS,
               LAT_FLOOR, LAT_FLOOR_EPS, USE_SIM_TIME))
        log_dir = os.environ.get("LOG_DIR", "/root/nav2x_logs")
        prefix = os.environ.get("PREFIX", "nav2r")
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, prefix + "_capfloor_pids.txt"), "w") as f:
            f.write("nav2r_cap_floor %d\n" % os.getpid())

    def _on_stamped(self, m):
        self._emit(m.twist.linear.x, m.twist.linear.y, m.twist.angular.z)

    def _on_twist(self, m):
        self._emit(m.linear.x, m.linear.y, m.angular.z)

    def _emit(self, lx, ly, az):
        lx = _clamp(lx, -CAP_LIN, CAP_LIN)
        ly = _clamp(ly, -CAP_LIN, CAP_LIN)
        az = _clamp(az, -CAP_ANG, CAP_ANG)
        lx = _floor(lx, LIN_FLOOR, LIN_FLOOR_EPS)
        ly = _floor(ly, LAT_FLOOR, LAT_FLOOR_EPS)
        out = Twist()
        out.linear.x = float(lx)
        out.linear.y = float(ly)
        out.angular.z = float(az)
        self.pub.publish(out)


def main():
    rclpy.init()
    n = CapFloor()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
