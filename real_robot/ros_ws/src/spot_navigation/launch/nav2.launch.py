"""
Nav2 stack for Spot.

All nodes are launched directly (no nav2_bringup wrapper) so we have explicit
control over the cmd_vel remap to /spot/cmd_vel.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    autostart = LaunchConfiguration("autostart")
    params_file = LaunchConfiguration("params_file")

    declare_use_sim_time = DeclareLaunchArgument(
        "use_sim_time", default_value="true",
        description="Use simulation clock",
    )
    declare_autostart = DeclareLaunchArgument(
        "autostart", default_value="true",
        description="Auto-activate Nav2 lifecycle nodes",
    )
    declare_params_file = DeclareLaunchArgument(
        "params_file",
        default_value=PathJoinSubstitution([
            FindPackageShare("spot_navigation"), "config", "nav2_params.yaml"
        ]),
        description="Path to Nav2 params YAML",
    )

    # Lifecycle nodes that need to come up in this order.
    lifecycle_nodes = [
        "controller_server",
        "smoother_server",
        "planner_server",
        "behavior_server",
        "bt_navigator",
        "waypoint_follower",
    ]

    common_params = [params_file, {"use_sim_time": use_sim_time}]

    # controller_server and behavior_server both publish cmd_vel; route to Spot.
    cmd_vel_remap = ("cmd_vel", "/spot/cmd_vel")

    nodes = [
        Node(
            package="nav2_controller",
            executable="controller_server",
            name="controller_server",
            output="screen",
            parameters=common_params,
            remappings=[cmd_vel_remap],
        ),
        Node(
            package="nav2_smoother",
            executable="smoother_server",
            name="smoother_server",
            output="screen",
            parameters=common_params,
        ),
        Node(
            package="nav2_planner",
            executable="planner_server",
            name="planner_server",
            output="screen",
            parameters=common_params,
        ),
        Node(
            package="nav2_behaviors",
            executable="behavior_server",
            name="behavior_server",
            output="screen",
            parameters=common_params,
            remappings=[cmd_vel_remap],
        ),
        Node(
            package="nav2_bt_navigator",
            executable="bt_navigator",
            name="bt_navigator",
            output="screen",
            parameters=common_params,
        ),
        Node(
            package="nav2_waypoint_follower",
            executable="waypoint_follower",
            name="waypoint_follower",
            output="screen",
            parameters=common_params,
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_navigation",
            output="screen",
            parameters=[{
                "use_sim_time": use_sim_time,
                "autostart": autostart,
                "node_names": lifecycle_nodes,
            }],
        ),
    ]

    return LaunchDescription([
        declare_use_sim_time,
        declare_autostart,
        declare_params_file,
        *nodes,
    ])
