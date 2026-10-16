#!/usr/bin/env python3
"""
Republishes map->spot/odom at a high rate with current wall-clock stamps.

slam_toolbox stamps each broadcast at the scan time (which, with a 3 Hz
Velodyne plus pipeline latency, lags wall time by 300-500 ms). Nav2's
transformPose() uses the input pose's "now" stamp directly, and fails with
"Lookup would require extrapolation into the future" because slam's latest
TF in the buffer is older than the requested time. transform_tolerance
parameters do NOT cover this failure path.

This node watches /tf for slam's actual map->spot/odom updates (detected by
transform value changes), caches the latest, and republishes it at a fixed
rate stamped with this->now(). The transform value is unchanged - only the
timestamp is refreshed.
"""

import rclpy
from rclpy.node import Node
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import TransformStamped


class TfFreshener(Node):
    def __init__(self):
        super().__init__("tf_freshener")
        self.declare_parameter("parent_frame", "map")
        self.declare_parameter("child_frame", "spot/odom")
        self.declare_parameter("publish_rate", 50.0)

        self.parent = self.get_parameter("parent_frame").value
        self.child = self.get_parameter("child_frame").value
        rate = float(self.get_parameter("publish_rate").value)

        self._cached_transform = None
        self._last_value = None

        self.create_subscription(TFMessage, "/tf", self._on_tf, 100)
        self._pub = self.create_publisher(TFMessage, "/tf", 100)
        self.create_timer(1.0 / rate, self._tick)

        self.get_logger().info(
            f"Freshening {self.parent} -> {self.child} at {rate:.0f} Hz"
        )

    def _on_tf(self, msg: TFMessage) -> None:
        for t in msg.transforms:
            if t.header.frame_id != self.parent or t.child_frame_id != self.child:
                continue
            tr = t.transform
            value = (
                round(tr.translation.x, 6), round(tr.translation.y, 6),
                round(tr.translation.z, 6), round(tr.rotation.x, 6),
                round(tr.rotation.y, 6), round(tr.rotation.z, 6),
                round(tr.rotation.w, 6),
            )
            if value != self._last_value:
                self._last_value = value
                self._cached_transform = tr

    def _tick(self) -> None:
        if self._cached_transform is None:
            return
        fresh = TransformStamped()
        fresh.transform = self._cached_transform
        fresh.header.frame_id = self.parent
        fresh.child_frame_id = self.child
        fresh.header.stamp = self.get_clock().now().to_msg()
        self._pub.publish(TFMessage(transforms=[fresh]))


def main():
    rclpy.init()
    rclpy.spin(TfFreshener())
    rclpy.shutdown()


if __name__ == "__main__":
    main()
