"""
spot_fast_mapping.launch.py — one-command bring-up of the FAST-LIDAR 3D mapping
stack with a selectable odometry-correction source. Run INSIDE spot_container.

  odom_source:=slam     (default) slam_toolbox 2D on the fast laserscan -> map->spot/odom
                        (corrects x/y/yaw only; the proven baseline)
  odom_source:=kissicp  leg-odom-ASSISTED KISS-ICP 6DOF -> bridge -> map->spot/odom
                        (scans reframed into spot/odom so KISS only tracks drift;
                         kiss_leg_prior:=false reverts to raw KISS, known-bad on spins.
                         `source /root/lio_ws/install/setup.bash` first)
  odom_source:=compare  kissicp PLUS a second assembler accumulating in raw
                        spot/odom (pure leg odom, no correction). Side-by-side
                        A/B in one RViz: /spot/assembled_cloud_3d (KISS, height-
                        colored) vs /spot/assembled_cloud_legodom (flat orange).
                        slam can't join the A/B — only one map->spot/odom parent.
  odom_source:=fastlio  FAST-LIO2 lidar-inertial 6DOF -> bridge -> map->spot/odom
                        (BLOCKED on this robot: Spot IMU needs BD's joint-level control
                         license. Stack is built+configured if the license ever arrives.)

ACCUMULATION FRAME NOTE: in the 6DOF modes (kissicp/compare/fastlio) the assembler
accumulates in MAP — each scan is baked with the correction AT ITS STAMP, so the
6DOF odometry shapes the map's internal quality. slam mode keeps the original
behavior (accumulate in spot/odom, rigid latest-correction at publish) because 2D
slam corrections arrive as discrete jumps that would jitter into the baked map.

PREREQUISITES (manual, do these first):
  1. spot_driver up on LEG odom (original config). For fastlio also bring up the IMU
     (spot_driver controllable:=True / spot_ros2_control — see handoff).
  2. Velodyne bypass feeding raw VLP-16 to 127.0.0.1:2368:
       CORE I/O: sudo python3 /tmp/coreio_velodyne_forward.py
       tunnel:   ssh -p 20022 -N -L 2369:127.0.0.1:2369 spot@$SPOT_IP
       laptop:   python3 -u real_robot/host/laptop_velodyne_recv.py

Common pipeline (both modes):
  raw VLP-16 @127.0.0.1:2368 -> velodyne bridge -> /velodyne_points (frame spot/velodyne)
  static spot/body -> spot/velodyne  (rigid mount from BD proto)
  /velodyne_points -> pointcloud_merger -> /spot/merged_cloud -> cloud_assembler
                   -> /spot/assembled_cloud_3d (in map)

FASTRTPS SHM profile is REQUIRED for the 627 KiB clouds; set here for all nodes.
FAST-LIO keep-still note: keep the robot stationary ~2 s after launch (IMU gravity init).
"""
import os

import ament_index_python.packages
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def launch_setup(context, *args, **kwargs):
    nav_share = ament_index_python.packages.get_package_share_directory("spot_navigation")
    odom_source = LaunchConfiguration("odom_source").perform(context)

    actions = []

    # SHM profile for every node in this launch (big clouds drop ~80% without it)
    actions.append(SetEnvironmentVariable(
        "FASTRTPS_DEFAULT_PROFILES_FILE", os.path.join(nav_share, "config", "fastdds_largemsg.xml")))

    # raw VLP-16 (127.0.0.1:2368) -> /velodyne_points, frame spot/velodyne.
    # graphnav mode uses BD's own /spot/velodyne/points (publish_point_clouds:=True) — no bypass needed.
    if odom_source != "graphnav":
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(nav_share, "launch", "velodyne_bridge_composed.launch.py"))))

    # rigid sensor mount (body->velodyne), extracted from BD point-cloud proto.
    # Re-extract with claude_handovers/velo_tf_extract.py if the EAP is remounted.
    actions.append(Node(
        package="tf2_ros", executable="static_transform_publisher", name="velodyne_mount_tf",
        arguments=["--x", "-0.2375", "--y", "0.0", "--z", "0.1914",
                   "--qx", "0.0", "--qy", "0.0", "--qz", "0.309017", "--qw", "0.951057",
                   "--frame-id", "spot/body", "--child-frame-id", "spot/velodyne"]))

    rviz_config = "mapping_vision.rviz"

    if odom_source == "slam":
        # 2D slam correction (the proven baseline): laserscan -> slam_toolbox -> map->spot/odom
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([FindPackageShare("spot_mapping"), "launch", "spot_mapping.launch.py"])),
            launch_arguments={"point_cloud_topic": "/velodyne_points", "launch_rviz": "false"}.items()))

    elif odom_source in ("kissicp", "compare"):
        # LEG-ODOM-ASSISTED KISS-ICP (default, kiss_leg_prior:=true).
        # Raw KISS failed on in-place rotation (spiral-of-rooms: VLP-16
        # floor/ceiling rings are rotationally symmetric -> ICP locks to "no
        # rotation" during spins). Fix: kiss_cloud_prep reframes each scan
        # into spot/odom via leg odom at its stamp, so KISS sees a near-static
        # world and tracks only the slow leg drift. Its pose IS map->spot/odom
        # (bridge does identity composition: body_frame == odom_frame).
        kiss_leg_prior = LaunchConfiguration("kiss_leg_prior").perform(context).lower() == "true"
        kiss_deskew = LaunchConfiguration("kiss_deskew").perform(context).lower() == "true"
        deskew_twist = LaunchConfiguration("deskew_twist").perform(context).lower() == "true"
        if kiss_leg_prior:
            actions.append(Node(
                package="spot_navigation", executable="kiss_cloud_prep.py",
                name="kiss_cloud_prep", output="screen",
                parameters=[{"input_topic": "/velodyne_points", "output_topic": "/kiss_input",
                             "target_frame": "spot/odom",
                             "min_range": 0.9, "max_range": 30.0,
                             # twist-based deskew (leg-odom omega): cuts the
                             # in-place-rotation slip rate ~69%->17% (run2,
                             # offline-validated). Needs /spot/odometry.
                             # deskew_twist:=false reverts to the rev5 stack.
                             "deskew_twist": deskew_twist, "odom_topic": "/spot/odometry"}]))
            kiss_topic = "/kiss_input"
            kiss_params = {
                "base_frame": "",                  # pose of the cloud frame (= spot/odom)
                "data.deskew": False,              # time field dropped; motion mostly removed
                "data.min_range": 0.0,             # filtering already done in sensor frame —
                "data.max_range": 100.0,           #  these would measure from the ODOM origin
            }
            bridge_body_frame = "spot/odom"        # identity composition: pose -> map->odom
        else:
            # raw KISS on the sensor stream (kept for A/B; known-bad on spins)
            kiss_topic = "/velodyne_points"
            kiss_params = {
                "base_frame": "spot/body",
                "data.deskew": kiss_deskew,
                "data.min_range": 0.9,
                "data.max_range": 15.0,
            }
            bridge_body_frame = "spot/body"
        actions.append(Node(
            package="kiss_icp", executable="kiss_icp_node", name="kiss_icp", output="screen",
            remappings=[("pointcloud_topic", kiss_topic)],
            parameters=[{
                **kiss_params,
                "lidar_odom_frame": "kiss_odom",
                "publish_odom_tf": False,          # the bridge owns map->spot/odom
                "publish_debug_clouds": True,      # /kiss/local_map etc.
                "mapping.voxel_size": 0.1,         # explicit! default is max_range/100
                "adaptive_threshold.initial_threshold": 0.3,
                "use_sim_time": False,
            }]))
        actions.append(Node(
            package="spot_navigation", executable="fastlio_to_tf.py", name="lidar_odom_to_tf",
            output="screen",
            parameters=[{"odom_topic": "/kiss/odometry", "map_frame": "map",
                         "odom_frame": "spot/odom", "body_frame": bridge_body_frame}]))
        if odom_source == "compare":
            # A/B chain: a SECOND assembler accumulating in raw spot/odom —
            # pure leg odometry, untouched by the KISS correction. Same merged
            # scans, same rotation gate; only the odometry differs.
            actions.append(Node(
                package="spot_navigation", executable="cloud_assembler.py",
                name="cloud_assembler_legodom", output="screen",
                parameters=[{"input_topic": "/spot/merged_cloud",
                             "accumulation_frame": "spot/odom",
                             "map_frame": "spot/odom",
                             "output_topic": "/spot/assembled_cloud_legodom",
                             "odom_topic": "/spot/odometry"}]))
            rviz_config = "mapping_compare.rviz"

    elif odom_source == "fastlio":
        # FAST-LIO2 6DOF lidar-inertial odometry. The fast_lio package lives in the
        # /root/lio_ws overlay — source it before launching.
        actions.append(Node(
            package="fast_lio", executable="fastlio_mapping", name="fastlio_mapping",
            output="screen",
            parameters=[os.path.join(nav_share, "config", "fastlio_spot_vlp16.yaml"),
                        {"use_sim_time": False}]))
        # /Odometry (camera_init->body) -> map->spot/odom correction
        actions.append(Node(
            package="spot_navigation", executable="fastlio_to_tf.py", name="fastlio_to_tf",
            output="screen",
            parameters=[{"odom_topic": "/Odometry", "map_frame": "map",
                         "odom_frame": "spot/odom", "body_frame": "spot/body"}]))
        # map ≡ camera_init by construction; static identity lets RViz (fixed frame
        # map) display FAST-LIO's /cloud_registered (frame camera_init) directly.
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="map_camera_init_tf",
            arguments=["--x", "0", "--y", "0", "--z", "0",
                       "--qx", "0", "--qy", "0", "--qz", "0", "--qw", "1",
                       "--frame-id", "map", "--child-frame-id", "camera_init"]))
        rviz_config = "mapping_fastlio.rviz"

    elif odom_source == "graphnav":
        # Boston Dynamics ONBOARD GraphNav mapping/localization (stock SDK only).
        # PREREQUISITE: launch spot_driver separately with
        #   publish_graph_nav_pose:=true  (publishes /graph_nav/body_pose = seed_tform_body
        #   + TF graph_nav_map -> spot/body, ~10 Hz). This branch then composes
        #   map->spot/odom from that pose (identical math to fastlio_to_tf).
        # map == graph_nav seed frame (static identity below).
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="map_graphnav_seed_tf",
            arguments=["--x", "0", "--y", "0", "--z", "0",
                       "--qx", "0", "--qy", "0", "--qz", "0", "--qw", "1",
                       "--frame-id", "map", "--child-frame-id", "graph_nav_map"]))
        # pose -> map->spot/odom TF bridge
        actions.append(Node(
            package="spot_navigation", executable="graphnav_odometry.py", name="graphnav_odometry",
            output="screen",
            parameters=[{"pose_topic": "/graph_nav/body_pose", "map_frame": "map",
                         "odom_frame": "spot/odom", "body_frame": "spot/body",
                         "use_sim_time": False}]))
        # BD's own assembled 3D map cloud (latched, frame map) for direct A/B vs the
        # cloud_assembler/nvblox map. Own read-only SDK connection; does not take the
        # robot lease unless graphnav_mode:=record.
        actions.append(Node(
            package="spot_navigation", executable="graphnav_map_publisher.py",
            name="graphnav_map_publisher", output="screen",
            parameters=[{"hostname": LaunchConfiguration("graphnav_hostname"),
                         "username": LaunchConfiguration("graphnav_username"),
                         "password": LaunchConfiguration("graphnav_password"),
                         "mode": LaunchConfiguration("graphnav_mode"),
                         "graph_path": LaunchConfiguration("graphnav_graph_path"),
                         "map_frame": "map",
                         "cloud_topic": "/spot/graphnav/map_cloud",
                         "refresh_period_sec": LaunchConfiguration("graphnav_refresh_period"),
                         "waypoint_interval_sec": LaunchConfiguration("graphnav_waypoint_interval"),
                         "voxel_downsample": 0.05,
                         "use_sim_time": False}]))
        rviz_config = "mapping_vision.rviz"

    else:
        raise RuntimeError(
            f"unknown odom_source:='{odom_source}' (expected slam | kissicp | compare | fastlio | graphnav)")

    # merger + main assembler (all modes — they just follow TF).
    # 6DOF modes accumulate in MAP (correction baked per-scan at its stamp);
    # slam keeps the original odom-accumulation (see header note).
    acc_frame = "spot/odom" if odom_source == "slam" else "map"
    # graphnav mode: BD driver publishes /spot/velodyne/points (decimated ~3 Hz, GraphNav-oriented).
    # All other modes: raw bypass -> /velodyne_points (~10 Hz full-rate).
    velodyne_input = "/spot/velodyne/points" if odom_source == "graphnav" else "/velodyne_points"
    actions.append(Node(
        package="spot_navigation", executable="pointcloud_merger.py", name="pointcloud_merger",
        output="screen",
        parameters=[{"input_topics": [velodyne_input],
                     "intermediate_frame": "spot/odom", "target_frame": "spot/body"}]))
    actions.append(Node(
        package="spot_navigation", executable="cloud_assembler.py", name="cloud_assembler",
        output="screen",
        parameters=[{"input_topic": "/spot/merged_cloud", "accumulation_frame": acc_frame,
                     "map_frame": "map", "odom_topic": "/spot/odometry"}]))

    actions.append(Node(
        package="rviz2", executable="rviz2", name="rviz2", output="screen",
        arguments=["-d", PathJoinSubstitution([FindPackageShare("spot_mapping"), "rviz", rviz_config])],
        condition=None))

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("odom_source", default_value="slam",
                              description="map->spot/odom source: slam (2D baseline) | kissicp (6DOF) "
                                          "| compare (kissicp + raw leg-odom A/B) | fastlio (blocked) "
                                          "| graphnav (BD onboard GraphNav mapping/localization)"),
        DeclareLaunchArgument("kiss_leg_prior", default_value="true",
                              description="reframe KISS input into spot/odom via leg odom so KISS "
                                          "only tracks drift (fixes in-place-rotation slip); "
                                          "false = raw KISS on the sensor stream (known-bad on spins)"),
        DeclareLaunchArgument("kiss_deskew", default_value="true",
                              description="(raw mode only) KISS-ICP motion deskew on the per-point "
                                          "'time' field"),
        DeclareLaunchArgument("deskew_twist", default_value="true",
                              description="(leg-prior mode) twist-based deskew in kiss_cloud_prep "
                                          "(rev6). false = rev5 stack (no deskew)"),
        # Credentials come from the environment (same variables spot_ros2 reads; see .env.example).
        DeclareLaunchArgument("graphnav_hostname", default_value=os.environ.get("SPOT_IP", ""),
                              description="(graphnav) Spot hostname for the map publisher SDK connection (env SPOT_IP)"),
        DeclareLaunchArgument("graphnav_username", default_value=os.environ.get("BOSDYN_CLIENT_USERNAME", ""),
                              description="(graphnav) Spot username (env BOSDYN_CLIENT_USERNAME)"),
        DeclareLaunchArgument("graphnav_password", default_value=os.environ.get("BOSDYN_CLIENT_PASSWORD", ""),
                              description="(graphnav) Spot password (env BOSDYN_CLIENT_PASSWORD)"),
        DeclareLaunchArgument("graphnav_mode", default_value="record",
                              description="(graphnav) record | localize | download. record = build a new "
                                          "BD map live; localize = upload graph_path + localize to it; "
                                          "download = one-shot publish of the onboard map"),
        DeclareLaunchArgument("graphnav_graph_path", default_value="",
                              description="(graphnav localize) path to a .walk map dir for upload"),
        DeclareLaunchArgument("graphnav_refresh_period", default_value="5.0",
                              description="(graphnav) map re-download + republish period (s); 0 = one-shot"),
        DeclareLaunchArgument("graphnav_waypoint_interval", default_value="8.0",
                              description="(graphnav record) CreateWaypoint interval (s)"),
        OpaqueFunction(function=launch_setup),
    ])
