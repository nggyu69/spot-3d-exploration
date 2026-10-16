"""
explore_lite for Spot.

Subscribes to /map (slam_toolbox) and drives Nav2's navigate_to_pose action.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    params_file = LaunchConfiguration("params_file")

    declare_use_sim_time = DeclareLaunchArgument(
        "use_sim_time", default_value="true",
        description="Use simulation clock",
    )
    declare_params_file = DeclareLaunchArgument(
        "params_file",
        default_value=PathJoinSubstitution([
            FindPackageShare("spot_navigation"), "config", "explore_params.yaml"
        ]),
        description="Path to explore_lite params YAML",
    )

    # tf/tf_static must be relative so explore_lite sees the global TF tree.
    remappings = [("/tf", "tf"), ("/tf_static", "tf_static")]

    explore_node = Node(
        package="explore_lite",
        executable="explore",
        name="explore_node",
        output="screen",
        parameters=[params_file, {"use_sim_time": use_sim_time}],
        remappings=remappings,
    )

    return LaunchDescription([
        declare_use_sim_time,
        declare_params_file,
        explore_node,
    ])
