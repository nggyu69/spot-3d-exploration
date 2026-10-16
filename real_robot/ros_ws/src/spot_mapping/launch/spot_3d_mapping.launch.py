"""
Launch file for 3D SLAM mapping with Boston Dynamics Spot using RTAB-Map.

Pipeline:
  Velodyne (/spot/velodyne/points) ──→ RTAB-Map (ICP, odom from TF)
                                          ├──→ /rtabmap/cloud_map  (3D point cloud)
                                          ├──→ /rtabmap/map        (2D occupancy grid)
                                          └──→ map → spot/odom TF
  pointcloud_to_laserscan ──→ /spot/scan (RViz visualization only)

Usage:
  ros2 launch spot_mapping spot_3d_mapping.launch.py
  ros2 launch spot_mapping spot_3d_mapping.launch.py delete_db:=true
  ros2 launch spot_mapping spot_3d_mapping.launch.py launch_rviz:=false

Saving the map:
  ros2 run nav2_map_server map_saver_cli -f ~/my_map -t /rtabmap/map
  # 3D map auto-saved to ~/.ros/rtabmap.db
  # Export: rtabmap-export --cloud --poses ~/.ros/rtabmap.db
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare("spot_mapping")

    # ── Arguments ──
    spot_name_arg = DeclareLaunchArgument(
        "spot_name", default_value="spot",
        description="Spot robot name (namespace and frame prefix)",
    )

    point_cloud_topic_arg = DeclareLaunchArgument(
        "point_cloud_topic", default_value="/spot/velodyne/points",
        description="Input PointCloud2 topic (Velodyne or depth registered)",
    )

    scan_topic_arg = DeclareLaunchArgument(
        "scan_topic", default_value="/spot/scan",
        description="2D LaserScan topic for RViz visualization",
    )

    rtabmap_params_arg = DeclareLaunchArgument(
        "rtabmap_params_file",
        default_value=PathJoinSubstitution([pkg_share, "config", "rtabmap_params.yaml"]),
        description="Path to RTAB-Map parameter file",
    )

    pc2ls_params_arg = DeclareLaunchArgument(
        "pc2ls_params_file",
        default_value=PathJoinSubstitution([pkg_share, "config", "pointcloud_to_laserscan.yaml"]),
        description="Path to pointcloud_to_laserscan parameter file",
    )

    delete_db_arg = DeclareLaunchArgument(
        "delete_db", default_value="true",
        description="Delete previous RTAB-Map database on start (fresh map)",
    )

    launch_rviz_arg = DeclareLaunchArgument(
        "launch_rviz", default_value="true",
        description="Launch RViz with 3D mapping display config",
    )

    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time", default_value="false",
        description="Use simulation clock",
    )

    # ── Nodes ──

    # Convert 3D point cloud → 2D laser scan (for RViz visualization only)
    pointcloud_to_laserscan_node = Node(
        package="pointcloud_to_laserscan",
        executable="pointcloud_to_laserscan_node",
        name="pointcloud_to_laserscan_node",
        output="screen",
        parameters=[
            LaunchConfiguration("pc2ls_params_file"),
            {"use_sim_time": LaunchConfiguration("use_sim_time")},
        ],
        remappings=[
            ("cloud_in", LaunchConfiguration("point_cloud_topic")),
            ("scan", LaunchConfiguration("scan_topic")),
        ],
    )

    # RTAB-Map SLAM node — subscribes ONLY to scan_cloud.
    # Odometry is read from TF (spot/odom → spot/body) set via odom_frame_id
    # in the params file, so no odom topic sync is needed.
    rtabmap_node = Node(
        package="rtabmap_slam",
        executable="rtabmap",
        name="rtabmap",
        namespace="rtabmap",
        output="screen",
        parameters=[
            LaunchConfiguration("rtabmap_params_file"),
            {"use_sim_time": LaunchConfiguration("use_sim_time")},
        ],
        remappings=[
            ("scan_cloud", LaunchConfiguration("point_cloud_topic")),
        ],
        arguments=[
            PythonExpression([
                "'--delete_db_on_start' if '",
                LaunchConfiguration("delete_db"),
                "' == 'true' else ''"
            ]),
        ],
    )

    # RViz
    rviz_config = PathJoinSubstitution([pkg_share, "rviz", "mapping_3d.rviz"])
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
        rtabmap_params_arg,
        pc2ls_params_arg,
        delete_db_arg,
        launch_rviz_arg,
        use_sim_time_arg,
        pointcloud_to_laserscan_node,
        rtabmap_node,
        rviz_node,
    ])
