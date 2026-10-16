#!/usr/bin/env python3
"""nav2r_click_goal.py -- REAL-Spot port of nav2x_click_goal.py (rviz click-to-goal bridge).

Subscribes /clicked_point (geometry_msgs/PointStamped) from rviz's "Publish Point" toolbar tool
and republishes it to /way_point (PointStamped, frame `map`) -- the goal input nav2r_goal_relay.py
consumes. Lets the user place nav goals by clicking in rviz instead of typing coordinates. If the
clicked point arrives in a frame other than `map`, it is TF-transformed to `map`.

This is the manual goal source for the FIRST hardware session (no explorer). Identical logic to
the sim node; only USE_SIM_TIME is env-driven (default false -- real robot has no /clock).

Run inside spot_container:  python3 /root/nav2r_click_goal.py
Env: CLICK_TOPIC (/clicked_point) WAYPOINT_TOPIC (/way_point) MAP_FRAME (map) USE_SIM_TIME (false)
"""
import os

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from geometry_msgs.msg import PointStamped
import tf2_ros
from tf2_geometry_msgs import do_transform_point

CLICK_TOPIC = os.environ.get("CLICK_TOPIC", "/clicked_point")
WAYPOINT_TOPIC = os.environ.get("WAYPOINT_TOPIC", "/way_point")
MAP_FRAME = os.environ.get("MAP_FRAME", "map")
USE_SIM_TIME = os.environ.get("USE_SIM_TIME", "false").lower() in ("1", "true", "yes")


class ClickGoal(Node):
    def __init__(self):
        super().__init__("nav2r_click_goal")
        self.set_parameters(
            [rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, USE_SIM_TIME)])
        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)
        self.pub = self.create_publisher(PointStamped, WAYPOINT_TOPIC, 5)
        self.create_subscription(PointStamped, CLICK_TOPIC, self.on_click, 5)
        self.n = 0
        self.get_logger().info(
            "nav2r_click_goal: %s -> %s (frame %s, sim_time %s). Use rviz 'Publish Point'."
            % (CLICK_TOPIC, WAYPOINT_TOPIC, MAP_FRAME, USE_SIM_TIME))

    def on_click(self, msg: PointStamped):
        src = msg.header.frame_id or MAP_FRAME
        out = PointStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = MAP_FRAME
        if src == MAP_FRAME:
            out.point = msg.point
        else:
            try:
                tf = self.tf_buf.lookup_transform(MAP_FRAME, src, rclpy.time.Time(),
                                                  timeout=Duration(seconds=0.2))
                out.point = do_transform_point(msg, tf).point
            except Exception as e:
                self.get_logger().warn("click TF %s<-%s failed: %s" % (MAP_FRAME, src, e))
                return
        self.pub.publish(out)
        self.n += 1
        self.get_logger().info(
            "goal #%d from rviz click -> %s (%.2f, %.2f)"
            % (self.n, WAYPOINT_TOPIC, out.point.x, out.point.y))


def main():
    rclpy.init()
    n = ClickGoal()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
