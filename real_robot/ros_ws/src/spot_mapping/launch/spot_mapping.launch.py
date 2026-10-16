"""
Launch file for 2D SLAM mapping with Boston Dynamics Spot.

Pipeline:
  Velodyne/depth point cloud → pointcloud_to_laserscan → slam_toolbox → /map

Usage:
  # Default (Velodyne, spot_name="spot"):
  ros2 launch spot_mapping spot_mapping.launch.py

  # Using a depth camera instead of Velodyne:
  ros2 launch spot_mapping spot_mapping.launch.py \
      point_cloud_topic:=/spot/depth_registered/frontleft/points

  # With RViz:
  ros2 launch spot_mapping spot_mapping.launch.py launch_rviz:=True

Saving the map:
  ros2 run nav2_map_server map_saver_cli -f ~/my_map
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare("spot_mapping")

    # ── Declare arguments ──
    spot_name_arg = DeclareLaunchArgument(
        "spot_name",
        default_value="spot",
        description="Spot robot name (namespace and frame prefix)",
    )

    point_cloud_topic_arg = DeclareLaunchArgument(
        "point_cloud_topic",
        default_value="/spot/velodyne/points",
        description="Input PointCloud2 topic to convert to LaserScan",
    )

    scan_topic_arg = DeclareLaunchArgument(
        "scan_topic",
        default_value="/spot/scan",
        description="Output LaserScan topic for SLAM",
    )

    slam_params_arg = DeclareLaunchArgument(
        "slam_params_file",
        default_value=PathJoinSubstitution([pkg_share, "config", "slam_toolbox_params.yaml"]),
        description="Path to slam_toolbox parameter file",
    )

    pc2ls_params_arg = DeclareLaunchArgument(
        "pc2ls_params_file",
        default_value=PathJoinSubstitution([pkg_share, "config", "pointcloud_to_laserscan.yaml"]),
        description="Path to pointcloud_to_laserscan parameter file",
    )

    launch_rviz_arg = DeclareLaunchArgument(
        "launch_rviz",
        default_value="True",
        description="Launch RViz with mapping display config",
    )

    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="false",
        description="Use simulation clock",
    )

    # ── Nodes ──

    # Convert 3D point cloud to 2D laser scan
    pointcloud_to_laserscan_node = Node(
        package="pointcloud_to_laserscan",
        executable="pointcloud_to_laserscan_node",
        name="pointcloud_to_laserscan_node",
        output="screen",
        parameters=[LaunchConfiguration("pc2ls_params_file"),
                    {"use_sim_time": LaunchConfiguration("use_sim_time")}],
        remappings=[
            ("cloud_in", LaunchConfiguration("point_cloud_topic")),
            ("scan", LaunchConfiguration("scan_topic")),
        ],
    )

    # SLAM Toolbox — online async for real-time mapping
    slam_toolbox_node = Node(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        output="screen",
        parameters=[LaunchConfiguration("slam_params_file"),
                    {"use_sim_time": LaunchConfiguration("use_sim_time")}],
    )

    # RViz
    rviz_config = PathJoinSubstitution([pkg_share, "rviz", "mapping.rviz"])
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config],
        parameters=[{"use_sim_time": LaunchConfiguration("use_sim_time")}],
        condition=IfCondition(LaunchConfiguration("launch_rviz")),
    )

    return LaunchDescription([
        spot_name_arg,
        point_cloud_topic_arg,
        scan_topic_arg,
        slam_params_arg,
        pc2ls_params_arg,
        launch_rviz_arg,
        use_sim_time_arg,
        pointcloud_to_laserscan_node,
        slam_toolbox_node,
        rviz_node,
    ])
