#!/usr/bin/env python3
"""nav2x_click_goal.py -- rviz click-to-goal bridge for the A*-seed MPPI chain.

Subscribes /clicked_point (geometry_msgs/PointStamped) published by rviz's "Publish Point"
toolbar tool, and republishes it to /way_point (PointStamped, frame `map`) -- the goal input
the A* relay (nav2x_goal_relay2.py) consumes. Lets the user place nav goals by clicking in
rviz instead of typing coordinates. If the clicked point arrives in a frame other than `map`,
it is transformed to `map` via TF.

Run inside spot_container:
  python3 /root/nav2x_click_goal.py
Env: CLICK_TOPIC (/clicked_point) WAYPOINT_TOPIC (/way_point) MAP_FRAME (map)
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


class ClickGoal(Node):
    def __init__(self):
        super().__init__("nav2x_click_goal")
        self.set_parameters(
            [rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)
        self.pub = self.create_publisher(PointStamped, WAYPOINT_TOPIC, 5)
        self.create_subscription(PointStamped, CLICK_TOPIC, self.on_click, 5)
        self.n = 0
        self.get_logger().info(
            "nav2x_click_goal: %s -> %s (frame %s). Use rviz 'Publish Point' to place goals."
            % (CLICK_TOPIC, WAYPOINT_TOPIC, MAP_FRAME))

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
