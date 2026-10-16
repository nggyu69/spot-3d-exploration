"""
3D mapping for real Spot, decoupled from exploration.

Pipeline:
  /spot/velodyne/points          ─┐
  /spot/depth_registered/*/points ┼─→ pointcloud_merger ─→ /spot/merged_cloud ─→ assembler ─→ /spot/assembled_cloud_3d
  (5 depth cams)                  ─┘                                              ▲
                                                                      map → spot/odom TF from the chosen odom source

Pick a mapping strategy via the `mapper:=` arg:
  - `assembler`: DEFAULT. slam_toolbox 2D (Velodyne laserscan) publishes
                 map→spot/odom; cloud_assembler accumulates /spot/merged_cloud
                 in spot/odom and re-projects to map. Clean, but 2D-only:
                 pitch/roll/z are never corrected → walls smear on a legged
                 robot.
  - `cuvslam`:   NVIDIA cuVSLAM 6DOF visual odometry on the 5 fisheye body
                 cameras publishes map→spot/odom at camera rate (~15 Hz),
                 REPLACING slam_toolbox. Same merger + assembler downstream
                 (they just follow TF), so the 3D map inherits full 6DOF
                 correction. No 2D occupancy grid in this mode. Needs the
                 cuvslam-enabled image and `--gpus all`.
  - `rtabmap`:   RTAB-Map ICP SLAM on /spot/merged_cloud directly. Drifts on
                 this robot's shaky leg odom; kept for comparison.

Usage:
  ros2 launch spot_navigation spot_3d_mapping.launch.py                    # assembler (default)
  ros2 launch spot_navigation spot_3d_mapping.launch.py mapper:=cuvslam    # 6DOF visual odom
  ros2 launch spot_navigation spot_3d_mapping.launch.py mapper:=rtabmap
  ros2 launch spot_navigation spot_3d_mapping.launch.py launch_rviz:=false

Teleop (separate terminal):
  ros2 run teleop_twist_keyboard teleop_twist_keyboard \
      --ros-args -r /cmd_vel:=/spot/cmd_vel
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, GroupAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _declare_args():
    return [
        DeclareLaunchArgument(
            "mapper", default_value="assembler",
            description="Mapping strategy: assembler | cuvslam | rtabmap",
        ),
        DeclareLaunchArgument(
            "merged_cloud_topic", default_value="/spot/merged_cloud",
            description="Topic the merger publishes and the assembler subscribes to",
        ),
        DeclareLaunchArgument(
            "target_frame", default_value="spot/body",
            description="Common frame for the merged cloud (must be in the TF tree)",
        ),
        DeclareLaunchArgument("merger_rate", default_value="10.0", description="Hz the merger publishes"),
        DeclareLaunchArgument("source_voxel_size", default_value="0.05", description="Per-sensor voxel (m, 0=off)"),
        DeclareLaunchArgument("output_voxel_size", default_value="0.05", description="Merged-cloud voxel (m, 0=off)"),
        DeclareLaunchArgument("delete_db", default_value="true", description="Delete RTAB-Map db on start"),
        DeclareLaunchArgument("launch_rviz", default_value="true", description="Launch RViz (mapping_3d.rviz)"),
        DeclareLaunchArgument("use_sim_time", default_value="false", description="Use simulation clock"),
        DeclareLaunchArgument(
            "assembler_max_omega", default_value="0.5",
            description="Assembler fast-rotation skip threshold (rad/s, 0=disable). "
                        "Can be relaxed in cuvslam mode since corrections come at camera rate.",
        ),
        DeclareLaunchArgument(
            "rtabmap_params_file",
            default_value=PathJoinSubstitution([FindPackageShare("spot_navigation"), "config", "rtabmap_3d_params.yaml"]),
            description="Path to RTAB-Map parameter file",
        ),
        # ── cuVSLAM mode args ──
        DeclareLaunchArgument(
            "cuvslam_multicam_mode", default_value="Performance",
            description="cuVSLAM multicamera mode: Performance | Precision | Moderate",
        ),
        DeclareLaunchArgument(
            "cuvslam_sync_slop", default_value="0.02",
            description="ApproximateTimeSynchronizer slop (s) across the 5 cameras",
        ),
        DeclareLaunchArgument(
            "cuvslam_rotate90_front", default_value="none",
            description="Reserved front-camera rotation handling (v1 supports 'none')",
        ),
    ]


def launch_setup(context, *args, **kwargs):
    spot_nav_share = FindPackageShare("spot_navigation")
    spot_mapping_share = FindPackageShare("spot_mapping")

    mapper = LaunchConfiguration("mapper").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time")
    merged_cloud_topic = LaunchConfiguration("merged_cloud_topic")

    actions = []

    # ── pointcloud_merger (every mode) ──
    actions.append(Node(
        package="spot_navigation",
        executable="pointcloud_merger.py",
        name="pointcloud_merger",
        output="screen",
        parameters=[{
            "input_topics": [
                "/spot/velodyne/points",
                "/spot/depth_registered/frontleft/points",
                "/spot/depth_registered/frontright/points",
                "/spot/depth_registered/left/points",
                "/spot/depth_registered/right/points",
                "/spot/depth_registered/back/points",
            ],
            "output_topic": merged_cloud_topic,
            "target_frame": LaunchConfiguration("target_frame"),
            "publish_rate": LaunchConfiguration("merger_rate"),
            "source_voxel_size": LaunchConfiguration("source_voxel_size"),
            "output_voxel_size": LaunchConfiguration("output_voxel_size"),
            "use_sim_time": use_sim_time,
        }],
    ))

    # Shared assembler node factory (assembler + cuvslam modes use it identically;
    # it just follows whatever publishes map→spot/odom).
    def assembler_node():
        return Node(
            package="spot_navigation",
            executable="cloud_assembler.py",
            name="cloud_assembler",
            output="screen",
            parameters=[{
                "input_topic": merged_cloud_topic,
                "output_topic": "/spot/assembled_cloud_3d",
                "map_frame": "map",
                "publish_rate": 1.0,
                "voxel_size": LaunchConfiguration("output_voxel_size"),
                "max_angular_velocity": LaunchConfiguration("assembler_max_omega"),
                "use_sim_time": use_sim_time,
            }],
        )

    if mapper == "assembler":
        # slam_toolbox 2D pose source. GroupAction(scoped=True) keeps its
        # launch args (launch_rviz:=false etc.) from leaking into this parent.
        actions.append(GroupAction([
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([spot_mapping_share, "launch", "spot_mapping.launch.py"])
                ),
                launch_arguments={
                    "use_sim_time": "false",
                    "launch_rviz": "false",
                    "point_cloud_topic": "/spot/velodyne/points",
                }.items(),
            ),
        ], scoped=True))
        actions.append(assembler_node())

    elif mapper == "cuvslam":
        # cuVSLAM owns map→spot/odom (6DOF). NO slam_toolbox, NO rtabmap.
        actions.append(Node(
            package="spot_navigation",
            executable="cuvslam_odometry.py",
            name="cuvslam_odometry",
            output="screen",
            parameters=[{
                "camera_list": ["frontleft", "frontright", "left", "right", "back"],
                "map_frame": "map",
                "odom_frame": "spot/odom",
                "body_frame": "spot/body",
                "multicam_mode": LaunchConfiguration("cuvslam_multicam_mode"),
                "sync_slop": LaunchConfiguration("cuvslam_sync_slop"),
                "rotate90_front": LaunchConfiguration("cuvslam_rotate90_front"),
                "use_sim_time": use_sim_time,
            }],
        ))
        actions.append(assembler_node())

    elif mapper == "rtabmap":
        actions.append(Node(
            package="rtabmap_slam",
            executable="rtabmap",
            name="rtabmap",
            namespace="rtabmap",
            output="screen",
            parameters=[
                LaunchConfiguration("rtabmap_params_file"),
                {"use_sim_time": use_sim_time},
            ],
            remappings=[("scan_cloud", merged_cloud_topic)],
            arguments=[
                PythonExpression([
                    "'--delete_db_on_start' if '", LaunchConfiguration("delete_db"), "' == 'true' else ''",
                ]),
            ],
        ))

    else:
        raise RuntimeError(
            f"unknown mapper:='{mapper}' (expected assembler | cuvslam | rtabmap)")

    # ── RViz (reuses spot_mapping's 3D config) ──
    actions.append(Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", PathJoinSubstitution([spot_mapping_share, "rviz", "mapping_3d.rviz"])],
        parameters=[{"use_sim_time": use_sim_time}],
        condition=IfCondition(LaunchConfiguration("launch_rviz")),
    ))

    return actions


def generate_launch_description():
    return LaunchDescription(_declare_args() + [OpaqueFunction(function=launch_setup)])
