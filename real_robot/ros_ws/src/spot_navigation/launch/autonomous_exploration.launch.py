"""
Top-level launch: SLAM (spot_mapping) + Nav2 + explore_lite.

Each layer is toggleable via launch args:
    launch_slam:=false       skip SLAM (e.g. you started spot_mapping in another terminal)
    launch_nav2:=false       skip Nav2
    launch_explore:=false    skip exploration (manual goals via RViz)
    launch_rviz:=true        launch the spot_mapping RViz (off by default)

Default: brings up everything except RViz.
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    launch_slam = LaunchConfiguration("launch_slam")
    launch_nav2 = LaunchConfiguration("launch_nav2")
    launch_explore = LaunchConfiguration("launch_explore")
    launch_rviz = LaunchConfiguration("launch_rviz")
    point_cloud_topic = LaunchConfiguration("point_cloud_topic")

    declare_args = [
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("launch_slam", default_value="true"),
        DeclareLaunchArgument("launch_nav2", default_value="true"),
        DeclareLaunchArgument("launch_explore", default_value="true"),
        DeclareLaunchArgument("launch_rviz", default_value="false"),
        DeclareLaunchArgument(
            "point_cloud_topic",
            default_value="/spot/velodyne/points",
            description="PointCloud2 topic fed into pointcloud_to_laserscan",
        ),
    ]

    # Republishes map -> spot/odom with fresh now() stamps so Nav2's
    # transformPose calls don't fail with "extrapolation into the future".
    tf_freshener = Node(
        package="spot_navigation",
        executable="tf_freshener.py",
        name="tf_freshener",
        output="screen",
        parameters=[{
            "parent_frame": "map",
            "child_frame": "spot/odom",
            "publish_rate": 50.0,
        }],
    )

    slam_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare("spot_mapping"), "launch", "spot_mapping.launch.py"
        ])),
        condition=IfCondition(launch_slam),
        launch_arguments={
            "use_sim_time": use_sim_time,
            "launch_rviz": launch_rviz,
            "point_cloud_topic": point_cloud_topic,
        }.items(),
    )

    nav2_params_file = PathJoinSubstitution([
        FindPackageShare("spot_navigation"), "config", "nav2_params.yaml"
    ])
    explore_params_file = PathJoinSubstitution([
        FindPackageShare("spot_navigation"), "config", "explore_params.yaml"
    ])

    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare("spot_navigation"), "launch", "nav2.launch.py"
        ])),
        condition=IfCondition(launch_nav2),
        launch_arguments={
            "use_sim_time": use_sim_time,
            "params_file": nav2_params_file,
        }.items(),
    )

    explore_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare("spot_navigation"), "launch", "explore.launch.py"
        ])),
        condition=IfCondition(launch_explore),
        launch_arguments={
            "use_sim_time": use_sim_time,
            "params_file": explore_params_file,
        }.items(),
    )

    # Stagger startup. Velodyne in Webots only publishes at ~3 Hz, so slam
    # needs ~10 s to accumulate a usable initial map before explore_lite can
    # do its first frontier search. If explore starts too early, its first
    # tick logs "Robot out of costmap bounds" and gives up permanently.
    nav2_after_slam = TimerAction(period=5.0, actions=[nav2_launch])
    explore_after_nav2 = TimerAction(period=35.0, actions=[explore_launch])

    return LaunchDescription([
        *declare_args,
        tf_freshener,
        slam_launch,
        nav2_after_slam,
        explore_after_nav2,
    ])
