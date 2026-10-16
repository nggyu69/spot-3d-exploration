"""
spot_nvblox_mapping.launch.py — LIVE nvblox GPU 3D mapping on the REAL Spot, with a
selectable odometry-correction source. Runs on the LAPTOP inside spot_container
(reuses the full x86 image: nvblox sm_120 + lio_ws + cuvslam + spot_navigation).
The robot only streams raw VLP-16 over the CORE I/O forwarder+tunnel.

  odom_source:=leg       pure leg odom — static identity map->spot/odom. nvblox bakes
                         scans at the leg-kinematic pose (razor-sharp in 6 DOF indoors,
                         per REV 7; no lidar/visual correction). Simplest, no extra deps.
  odom_source:=slam      slam_toolbox 2D on the fast laserscan -> map->spot/odom
                         (corrects x/y/yaw only; the proven 2D baseline).
  odom_source:=kissicp   leg-odom-assisted KISS-ICP 6DOF -> map->spot/odom (rev6 default:
                         scans reframed into spot/odom via leg odom + twist deskew so KISS
                         only tracks drift). `source /root/lio_ws/install/setup.bash` first.
  odom_source:=genz      GenZ-ICP (RA-L'24) leg-assisted, SAME reframe chain as kissicp but
                         GenZ-ICP instead of KISS. Bake-off robust winner (best whole-map MME;
                         best on long / multi-level runs). `source /root/lio_ws/install/setup.bash` first.
  odom_source:=cuvslam   NVIDIA cuVSLAM 6DOF visual odom on the 5 fisheye body cameras
                         -> map->spot/odom (~15 Hz). Needs the driver publishing the body
                         cams (rgb_cameras:=False) + --gpus all. KNOWN-BROKEN on Spot's
                         convergent fisheye pair (obs1=0 -> identity); prefer cuvslam_rgbd.
  odom_source:=cuvslam_rgbd  NVIDIA cuVSLAM single-camera RGBD VO: frontleft visual +
                         frontleft_depth_in_visual_frame -> map->spot/odom (~2-3 Hz).
                         Fetches images+depth from the BD SDK directly (driver creds from
                         spot_ros_config.yaml) + --gpus all. Validated live (14.9 m walk).
                         DRIFTY (sparse fisheye depth) — research/fallback, weaker than genz.
  odom_source:=fastlio   FAST-LIO2 lidar-inertial 6DOF -> map->spot/odom. Uses the
                         EXTERNAL BNO055 IMU on /bno055/imu (BD body IMU is license-
                         blocked) — bring up the bno055 forwarder+tunnel+node first
                         (handoff/spot/bno055/HANDOFF.md). Config:
                         spot_navigation/config/fastlio_spot_vlp16.yaml — VERIFY the
                         BNO055->velodyne extrinsic before trusting the map.
                         `source /root/lio_ws/install/setup.bash` first.

nvblox itself is ODOM-AGNOSTIC: it integrates each scan at the map->spot/velodyne pose
from TF, so the chosen odom_source is the ONLY thing that changes map quality. nvblox
runs in its own venv via /root/run_nvblox_live_robot.sh (ExecuteProcess, run_nvblox:=true).

PREREQUISITES (manual, live robot):
  1. spot_driver up on LEG odom. For cuvslam also bring up the body cameras
     (rgb_cameras:=False). For fastlio bring up the external BNO055 IMU first:
     coreio_bno055_forward.py on the CORE I/O + ssh -L 2369 tunnel + bno055_imu_node.py
     (source:=tcp) in spot_container -> /bno055/imu (see bno055/HANDOFF.md).
  2. Velodyne bypass feeding raw VLP-16 to 127.0.0.1:2368 (CORE I/O forwarder + SSH
     tunnel + laptop receiver — see spot_fast_lidar_mapping_handoff.md BRING-UP).
  For bag replay instead of the live robot, use /root/replay_nvblox.sh (no driver/bypass).

FASTRTPS SHM profile is REQUIRED for the 627 KiB clouds; set here for every node.
"""
import os

import ament_index_python.packages
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess,
                            IncludeLaunchDescription, OpaqueFunction,
                            SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def launch_setup(context, *args, **kwargs):
    nav_share = ament_index_python.packages.get_package_share_directory("spot_navigation")
    odom_source = LaunchConfiguration("odom_source").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context)
    sim = use_sim_time.lower() == "true"
    # frontiers:=true makes nvblox_live.py publish 3D frontier voxels for nvblox_explorer.py.
    frontiers = LaunchConfiguration("frontiers").perform(context)
    frontier_period = "1.0" if frontiers.lower() == "true" else "0.0"
    # nvblox_camera:=true fuses the frontleft depth camera into the nvblox TSDF (near-field fill,
    # on top of the lidar). Independent of odom_source. Needs the driver publishing the registered
    # depth (depth_registered_mode:=from_nodelets, RUNBOOK §3).
    nvblox_camera = LaunchConfiguration("nvblox_camera").perform(context).lower() == "true"
    # deskew omega_z source for the kissicp/genz reframe: "twist" (leg odom,
    # default) | "imu" (BNO055 gyro /bno055/imu). imu_gyro_sign flips the tape
    # mount's gyro axis if needed (verify with the §10 gyro sign check).
    deskew_source = LaunchConfiguration("deskew_source").perform(context)
    imu_gyro_sign = float(LaunchConfiguration("imu_gyro_sign").perform(context))

    actions = []

    # SHM profile for every node here (big clouds drop ~80% on loopback without it).
    actions.append(SetEnvironmentVariable(
        "FASTRTPS_DEFAULT_PROFILES_FILE", os.path.join(nav_share, "config", "fastdds_largemsg.xml")))

    # raw VLP-16 (127.0.0.1:2368) -> /velodyne_points, frame spot/velodyne.
    # Skip for bag replay (live_velodyne:=false) and for graphnav (uses BD's own cloud).
    if odom_source != "graphnav":
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(nav_share, "launch", "velodyne_bridge_composed.launch.py")),
            condition=IfCondition(LaunchConfiguration("live_velodyne"))))

    # rigid sensor mount (body->velodyne) from BD proto. Re-extract with
    # handoff/velo_tf_extract.py if the EAP is remounted. (Bags carry this in /tf_static,
    # but republishing the identical static TF is harmless.)
    actions.append(Node(
        package="tf2_ros", executable="static_transform_publisher", name="velodyne_mount_tf",
        arguments=["--x", "-0.2375", "--y", "0.0", "--z", "0.1914",
                   "--qx", "0.0", "--qy", "0.0", "--qz", "0.309017", "--qw", "0.951057",
                   "--frame-id", "spot/body", "--child-frame-id", "spot/velodyne"]))

    # ---- odom_source: each publishes map->spot/odom -----------------------------
    if odom_source == "leg":
        # pure leg odom: map == spot/odom. nvblox bakes scans at the leg-kinematic pose.
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="map_odom_identity",
            arguments=["--x", "0", "--y", "0", "--z", "0",
                       "--qx", "0", "--qy", "0", "--qz", "0", "--qw", "1",
                       "--frame-id", "map", "--child-frame-id", "spot/odom"]))

    elif odom_source == "slam":
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([FindPackageShare("spot_mapping"), "launch", "spot_mapping.launch.py"])),
            launch_arguments={"point_cloud_topic": "/velodyne_points", "launch_rviz": "false"}.items()))

    elif odom_source == "kissicp":
        # rev6 leg-odom-assisted KISS-ICP (proven). prep reframes each scan into spot/odom
        # via leg odom + twist deskew so KISS tracks only drift; its pose IS map->spot/odom.
        actions.append(Node(
            package="spot_navigation", executable="kiss_cloud_prep.py",
            name="kiss_cloud_prep", output="screen",
            parameters=[{"input_topic": "/velodyne_points", "output_topic": "/kiss_input",
                         "target_frame": "spot/odom", "min_range": 0.9, "max_range": 30.0,
                         "plane_voxel": 0.0, "deskew_twist": True, "odom_topic": "/spot/odometry",
                         "deskew_source": deskew_source, "imu_topic": "/bno055/imu",
                         "imu_gyro_sign": imu_gyro_sign,
                         "use_sim_time": sim}]))
        actions.append(Node(
            package="kiss_icp", executable="kiss_icp_node", name="kiss_icp", output="screen",
            remappings=[("pointcloud_topic", "/kiss_input")],
            parameters=[{"base_frame": "", "lidar_odom_frame": "kiss_odom",
                         "publish_odom_tf": False, "publish_debug_clouds": False,
                         "data.deskew": False, "data.min_range": 0.0, "data.max_range": 100.0,
                         "mapping.voxel_size": 0.1, "adaptive_threshold.initial_threshold": 0.3,
                         "use_sim_time": sim}]))
        actions.append(Node(
            package="spot_navigation", executable="fastlio_to_tf.py", name="lidar_odom_to_tf",
            output="screen",
            parameters=[{"odom_topic": "/kiss/odometry", "map_frame": "map",
                         "odom_frame": "spot/odom", "body_frame": "spot/odom",
                         "use_sim_time": sim}]))

    elif odom_source == "genz":
        # GenZ-ICP (RA-L'24) leg-assisted: identical kiss_cloud_prep reframe so GenZ only tracks
        # residual leg-odom drift -> /genz/odometry -> fastlio_to_tf. Bake-off robust winner.
        # genz_icp lives in /root/lio_ws (source it). Executable is `odometry_node` (not a kiss name).
        actions.append(Node(
            package="spot_navigation", executable="kiss_cloud_prep.py",
            name="kiss_cloud_prep", output="screen",
            parameters=[{"input_topic": "/velodyne_points", "output_topic": "/kiss_input",
                         "target_frame": "spot/odom", "min_range": 0.9, "max_range": 30.0,
                         "plane_voxel": 0.0, "deskew_twist": True, "odom_topic": "/spot/odometry",
                         "deskew_source": deskew_source, "imu_topic": "/bno055/imu",
                         "imu_gyro_sign": imu_gyro_sign,
                         "use_sim_time": sim}]))
        actions.append(Node(
            package="genz_icp", executable="odometry_node", name="odometry_node", output="screen",
            remappings=[("pointcloud_topic", "/kiss_input")],
            parameters=[{"odom_frame": "spot/odom", "base_frame": "",
                         "publish_odom_tf": False, "deskew": False, "visualize": False,
                         "min_range": 0.9, "max_range": 30.0, "voxel_size": 0.5,
                         "use_sim_time": sim}]))
        actions.append(Node(
            package="spot_navigation", executable="fastlio_to_tf.py", name="lidar_odom_to_tf",
            output="screen",
            parameters=[{"odom_topic": "/genz/odometry", "map_frame": "map",
                         "odom_frame": "spot/odom", "body_frame": "spot/odom",
                         "use_sim_time": sim}]))

    elif odom_source == "cuvslam":
        actions.append(Node(
            package="spot_navigation", executable="cuvslam_odometry.py", name="cuvslam_odometry",
            output="screen",
            parameters=[{"camera_list": ["frontleft", "frontright", "left", "right", "back"],
                         "map_frame": "map", "odom_frame": "spot/odom", "body_frame": "spot/body",
                         "multicam_mode": LaunchConfiguration("cuvslam_multicam_mode"),
                         "sync_slop": LaunchConfiguration("cuvslam_sync_slop"),
                         "rotate90_front": LaunchConfiguration("cuvslam_rotate90_front"),
                         "use_sim_time": sim}]))

    elif odom_source == "cuvslam_rgbd":
        # Single-camera RGBD cuVSLAM (frontleft visual + frontleft_depth_in_visual_frame).
        # Validated live (40 s walk -> 14.9 m path). Fetches images+depth from the BD SDK
        # directly, so it needs --gpus all and robot creds (from the driver config yaml).
        # NOTE: drifty (sparse fisheye depth, ~2-3 Hz) — research/fallback odom, not as
        # accurate as kissicp/genz for mapping.
        actions.append(Node(
            package="spot_navigation", executable="cuvslam_rgbd_odometry.py",
            name="cuvslam_rgbd_odometry", output="screen",
            parameters=[{"visual_source": "frontleft_fisheye_image",
                         "depth_source": "frontleft_depth_in_visual_frame",
                         "camera_frame": "spot/frontleft_fisheye",
                         "crop": LaunchConfiguration("cuvslam_rgbd_crop"),
                         "depth_scale_factor": LaunchConfiguration("cuvslam_rgbd_depth_scale"),
                         "map_frame": "map", "odom_frame": "spot/odom", "body_frame": "spot/body",
                         "use_sim_time": sim}]))

    elif odom_source == "fastlio":
        actions.append(Node(
            package="fast_lio", executable="fastlio_mapping", name="fastlio_mapping", output="screen",
            parameters=[os.path.join(nav_share, "config", "fastlio_spot_vlp16.yaml"),
                        {"use_sim_time": sim}]))
        actions.append(Node(
            package="spot_navigation", executable="fastlio_to_tf.py", name="fastlio_to_tf", output="screen",
            parameters=[{"odom_topic": "/Odometry", "map_frame": "map",
                         "odom_frame": "spot/odom", "body_frame": "spot/body",
                         # FAST-LIO's world is the tilted initial-IMU frame -> auto-level
                         # map->odom from the BNO055 gravity (still at startup). fastlio only.
                         "level_from_imu": True, "imu_topic": "/bno055/imu",
                         "use_sim_time": sim}]))
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="map_camera_init_tf",
            arguments=["--x", "0", "--y", "0", "--z", "0",
                       "--qx", "0", "--qy", "0", "--qz", "0", "--qw", "1",
                       "--frame-id", "map", "--child-frame-id", "camera_init"]))

    elif odom_source == "pointlio":
        # Point-LIO (dfloreaa/point_lio_ros2) lidar-inertial 6DOF -> map->spot/odom. Uses the
        # external BNO055 on /bno055/imu (bring it up first; see bno055/HANDOFF.md §10). Config:
        # spot_navigation/config/pointlio_spot_vlp16.yaml — measure the lidar<->IMU time offset
        # (time_offset_probe.py: +35 ms on spin_imu) and VERIFY timestamp_unit:0 + gyro sign.
        # Point-LIO model: per-point update + IMU-as-OUTPUT (use_imu_as_input:false) -> tolerates
        # the noisy BNO055 better than FAST-LIO. Pose published on /aft_mapped_to_init = T(camera_init
        # -> IMU body), SAME convention as FAST-LIO, so it reuses fastlio_to_tf with body=spot/body.
        # Point-LIO gravity-aligns internally (gravity_align:true) -> bridge level_from_imu:=False
        # (do NOT double-level).
        actions.append(Node(
            package="point_lio", executable="pointlio_mapping", name="pointlio_mapping", output="screen",
            parameters=[os.path.join(nav_share, "config", "pointlio_spot_vlp16.yaml"),
                        {"use_sim_time": sim}]))
        actions.append(Node(
            package="spot_navigation", executable="fastlio_to_tf.py", name="pointlio_to_tf", output="screen",
            parameters=[{"odom_topic": "/aft_mapped_to_init", "map_frame": "map",
                         "odom_frame": "spot/odom", "body_frame": "spot/body",
                         "level_from_imu": False,
                         "use_sim_time": sim}]))
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="map_camera_init_tf",
            arguments=["--x", "0", "--y", "0", "--z", "0",
                       "--qx", "0", "--qy", "0", "--qz", "0", "--qw", "1",
                       "--frame-id", "map", "--child-frame-id", "camera_init"]))

    elif odom_source == "graphnav":
        # Boston Dynamics ONBOARD GraphNav mapping/localization (stock SDK only).
        # PREREQUISITE: launch spot_driver separately with
        #   publish_graph_nav_pose:=true  (publishes /graph_nav/body_pose = seed_tform_body
        #   + TF graph_nav_map -> spot/body). nvblox then bakes scans at the BD pose.
        # map == graph_nav seed frame.
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="map_graphnav_seed_tf",
            arguments=["--x", "0", "--y", "0", "--z", "0",
                       "--qx", "0", "--qy", "0", "--qz", "0", "--qw", "1",
                       "--frame-id", "map", "--child-frame-id", "graph_nav_map"]))
        actions.append(Node(
            package="spot_navigation", executable="graphnav_odometry.py", name="graphnav_odometry",
            output="screen",
            parameters=[{"pose_topic": "/graph_nav/body_pose", "map_frame": "map",
                         "odom_frame": "spot/odom", "body_frame": "spot/body",
                         "use_sim_time": sim}]))
        # BD's own assembled 3D map cloud (latched) for direct A/B vs the nvblox mesh.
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
                         "use_sim_time": sim}]))
        # BD driver publishes /spot/velodyne/points (~3 Hz, GraphNav-oriented). Relay it to
        # /velodyne_points so nvblox_live.py (cloud_topic:=/velodyne_points) works unchanged.
        actions.append(Node(
            package="topic_tools", executable="relay", name="relay_bd_velodyne",
            output="screen",
            arguments=["/spot/velodyne/points", "/velodyne_points"],
            parameters=[{"use_sim_time": sim}]))

    elif odom_source == "rtabmap":
        # RTAB-Map graph SLAM as the map->spot/odom source. UNLIKE kissicp/genz (open-loop
        # lidar odometry only), rtabmap adds LIVE loop closure + pose-graph optimization, so
        # it BOUNDS global drift instead of just slowing it -- the whole point of this branch.
        #
        # Design forced by the TF single-parent rule: every odom_source here may publish ONLY
        # map->spot/odom (the BD driver owns spot/odom->spot/body; a static owns
        # spot/body->spot/velodyne), so a separate icp_odometry node would collide on a frame.
        # Instead ONE rtabmap node:
        #   - reads leg odom from TF (odom_frame_id=spot/odom) as its motion model
        #     (razor-sharp local 6DOF: leg-odom yaw residual std ~0.02 deg, flat floor),
        #   - refines each odometry link with lidar ICP (RGBD/NeighborLinkRefining),
        #   - detects lidar loop closures (RGBD/ProximityBySpace) and optimizes the graph,
        #   - publishes the corrected map->spot/odom.
        # Full 6DOF (Reg/Force3DoF=false -> x,y,z + roll,pitch,yaw all estimated).
        # nvblox still owns the dense map (RGBD/CreateOccupancyGrid=false); rtabmap's OWN
        # loop-closed cloud is on /rtabmap/cloud_map and in rtabmap_viz (rtab_viz:=true).
        #
        # CAVEATS: (1) lidar loop closure here is GEOMETRIC (proximity) -> needs bounded drift to
        # re-detect a revisited place. For drift-INDEPENDENT appearance loop closure (visual
        # bag-of-words -> GlobalClosure), add the frontleft camera with use_camera:=true (see
        # the use_camera block below + RUNBOOK "RTAB-Map phase 2"). (2) On loop closure the
        # map->spot/odom correction JUMPS; nvblox accumulates per-scan in 'map' and does NOT
        # deform, so a one-time seam appears in the nvblox mesh at closure -- the TRUE
        # loop-closed map is rtabmap's /cloud_map, not the nvblox mesh.
        restart = LaunchConfiguration("rtab_restart_map").perform(context).lower() == "true"
        # use_camera:=true feeds the frontleft RGB-D so rtabmap's visual bag-of-words turns on
        # (drift-INDEPENDENT GlobalClosure), on TOP of the lidar geometric proximity closures.
        # Validated offline on cam_loop2 via replay_map.sh CAM=1: 33 GlobalClosure (102-node graph).
        # Requires the driver with depth_registered_mode:=from_nodelets (RUNBOOK §3).
        use_camera = LaunchConfiguration("use_camera").perform(context).lower() == "true"
        rtab_args = (["-d"] if restart else []) + [   # -d = delete db on start (fresh map)
            "Reg/Force3DoF", "false",            # full 6DOF (x,y,z + roll/pitch/yaw)
            "RGBD/ForceOdom3DoF", "false",       # keep leg odom's z/roll/pitch (guard; only acts if Force3DoF)
            "Reg/Strategy", "1",                 # ICP registration
            "Mem/NotLinkedNodesKept", "false",
            "Mem/STMSize", "30",
            "Mem/LaserScanNormalK", "20",        # compute normals -> enables point-to-plane ICP
            "RGBD/NeighborLinkRefining", "true", # lidar ICP refines the leg-odom links (the odometry)
            "RGBD/ProximityBySpace", "true",     # lidar (geometric) loop closure
            "RGBD/ProximityPathMaxNeighbors", "10",
            "RGBD/AngularUpdate", "0.1",         # add a graph node every >=0.1 rad ...
            "RGBD/LinearUpdate", "0.1",          # ... or >=0.1 m of leg-odom motion
            "RGBD/OptimizeMaxError", "3.0",      # reject loop closures with high ICP residual
            "RGBD/CreateOccupancyGrid", "false", # nvblox owns the dense/occupancy map
            "Icp/PointToPlane", "true",
            "Icp/PointToPlaneK", "20",
            "Icp/VoxelSize", "0.1",              # downsample scans to 10 cm before ICP
            "Icp/Iterations", "10",
            "Icp/Epsilon", "0.001",
            "Icp/MaxTranslation", "2.0",
            "Icp/MaxCorrespondenceDistance", "0.5",
            "Icp/Strategy", "1",                 # libpointmatcher if available
            "Icp/OutlierRatio", "0.7",
            "Icp/CorrespondenceRatio", "0.2",
        ]
        if use_camera:
            # visual features must carry DEPTH to enter the BoW vocabulary; more features ->
            # richer dictionary -> more appearance closures (mono-only gives 0 words / 0 closure).
            rtab_args += ["Kp/MaxFeatures", "500"]

        # frontleft RGB-D packaging: mono image + registered depth (reprojected INTO the visual
        # frame by the driver's depth_registered_mode:=from_nodelets) + visual camera_info ->
        # /rgbd_image, consumed by rtabmap with subscribe_rgbd. No TF injection needed LIVE:
        # the driver publishes spot/body->spot/frontleft_fisheye as a transient_local static.
        if use_camera:
            actions.append(Node(
                package="rtabmap_sync", executable="rgbd_sync", name="rgbd_sync", output="screen",
                parameters=[{
                    "approx_sync": True,          # rgb (~1.9 Hz) and depth (~1.4 Hz) differ in rate
                    # rgb<->depth carry a ~67 ms stamp offset; approx_sync pairs nearest. If bad
                    # pairings appear, cap it with approx_sync_max_interval (e.g. 0.1); default 0
                    # (unlimited) matched the validated cam_loop2 run, so left unset here.
                    "use_sim_time": sim,
                }],
                remappings=[
                    ("rgb/image", "/spot/camera/frontleft/image"),
                    ("depth/image", "/spot/depth_registered/frontleft/image"),
                    ("rgb/camera_info", "/spot/camera/frontleft/camera_info"),
                ]))

        rtabmap_params = {
            "frame_id": "spot/body",
            "odom_frame_id": "spot/odom",        # read leg odom from TF -> publish map->spot/odom
            "subscribe_depth": False,
            "subscribe_rgb": False,
            "subscribe_scan_cloud": True,        # keep lidar ICP for the (geometric) transform
            "subscribe_rgbd": use_camera,        # camera BoW appearance closure when use_camera
            "approx_sync": True,
            "wait_for_transform": 0.3,
            "use_sim_time": sim,
        }
        rtabmap_remaps = [("scan_cloud", "/velodyne_points"),
                          # rtabmap builds its own OccupancyGrid once it has depth (use_camera)
                          # and would fight nvblox for /map (nvblox MUST be sole /map publisher
                          # for nav) -- park the rtabmap grid on its own topic:
                          ("map", "/rtabmap/map"),
                          ("octomap_grid", "/rtabmap/octomap_grid"),
                          ("octomap_obstacles", "/rtabmap/octomap_obstacles")]
        if use_camera:
            rtabmap_remaps.append(("rgbd_image", "/rgbd_image"))
        actions.append(Node(
            package="rtabmap_slam", executable="rtabmap", name="rtabmap", output="screen",
            parameters=[rtabmap_params],
            remappings=rtabmap_remaps,
            arguments=rtab_args))
        # Optional live graph/loop-closure viz. The TRUE loop-closed map is shown HERE, not in
        # the nvblox RViz (which won't deform on closure). rtab_viz:=true to enable.
        actions.append(Node(
            package="rtabmap_viz", executable="rtabmap_viz", name="rtabmap_viz", output="screen",
            parameters=[{"frame_id": "spot/body", "odom_frame_id": "spot/odom",
                         "subscribe_scan_cloud": True, "approx_sync": True,
                         "wait_for_transform": 0.3, "use_sim_time": sim}],
            remappings=[("scan_cloud", "/velodyne_points")],
            condition=IfCondition(LaunchConfiguration("rtab_viz"))))

    else:
        raise RuntimeError(
            f"unknown odom_source:='{odom_source}' (expected leg | slam | kissicp | genz | cuvslam | cuvslam_rgbd | fastlio | pointlio | rtabmap | graphnav)")

    # ---- nvblox GPU mapper (own venv, ExecuteProcess) ---------------------------
    nvblox_env = {"USE_SIM_TIME": use_sim_time, "FRONTIER_PERIOD": frontier_period}
    if nvblox_camera:
        # all 5 Spot body depth cameras -> nvblox TSDF (near-field 360 fill). Override the set
        # with nvblox_cam_topics:= (comma-separated) to use a subset (e.g. just frontleft).
        nvblox_env["DEPTH_CAM_TOPICS"] = LaunchConfiguration("nvblox_cam_topics").perform(context)
    actions.append(ExecuteProcess(
        cmd=["bash", "/root/run_nvblox_live_robot.sh"],
        name="nvblox_live", output="screen",
        additional_env=nvblox_env,
        condition=IfCondition(LaunchConfiguration("run_nvblox"))))

    # ---- RViz: nvblox mesh + 2D /map (fixed frame map) --------------------------
    actions.append(Node(
        package="rviz2", executable="rviz2", name="rviz2", output="screen",
        arguments=["-d", "/root/nav_nvblox.rviz"],
        parameters=[{"use_sim_time": sim}],
        condition=IfCondition(LaunchConfiguration("rviz"))))

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("odom_source", default_value="leg",
                              description="map->spot/odom source: leg | slam | kissicp | genz | cuvslam | fastlio | pointlio | rtabmap | graphnav"),
        DeclareLaunchArgument("rtab_restart_map", default_value="true",
                              description="(rtabmap) true: delete the rtabmap db and start a fresh map. "
                                          "false: continue/localize on the existing ~/.ros/rtabmap.db"),
        DeclareLaunchArgument("rtab_viz", default_value="false",
                              description="(rtabmap) launch rtabmap_viz (shows the loop-closed graph + "
                                          "optimized cloud; the nvblox RViz does NOT deform on closure)"),
        DeclareLaunchArgument("use_camera", default_value="false",
                              description="(rtabmap) feed the frontleft RGB-D (rgbd_sync -> subscribe_rgbd) "
                                          "so visual bag-of-words appearance loop closure (GlobalClosure) "
                                          "runs alongside the lidar geometric closures. Requires the driver "
                                          "with depth_registered_mode:=from_nodelets (RUNBOOK §3)."),
        DeclareLaunchArgument("use_sim_time", default_value="false",
                              description="true for bag replay (clock from the bag); false for the live robot"),
        DeclareLaunchArgument("live_velodyne", default_value="true",
                              description="true: bring up the raw VLP-16 bridge (live robot). "
                                          "false: the bag/sim already publishes /velodyne_points"),
        DeclareLaunchArgument("run_nvblox", default_value="true",
                              description="true: ExecuteProcess /root/run_nvblox_live_robot.sh (the GPU "
                                          "mapper). false: run it yourself in a separate terminal"),
        DeclareLaunchArgument("rviz", default_value="true", description="launch RViz (nav_nvblox.rviz)"),
        DeclareLaunchArgument("frontiers", default_value="false",
                              description="true: nvblox_live.py publishes /nvblox_live/frontier_voxels "
                                          "for nvblox_explorer.py (the custom 3D explorer)"),
        DeclareLaunchArgument("nvblox_camera", default_value="false",
                              description="true: fuse the Spot body depth cameras into the nvblox TSDF "
                                          "for near-field fill (see nvblox_cam_topics for the set). "
                                          "Independent of odom_source; needs the driver with "
                                          "depth_registered_mode:=from_nodelets (RUNBOOK §3)."),
        DeclareLaunchArgument(
            "nvblox_cam_topics",
            default_value=("/spot/depth_registered/frontleft/image,/spot/depth_registered/frontright/image,"
                           "/spot/depth_registered/left/image,/spot/depth_registered/right/image,"
                           "/spot/depth_registered/back/image"),
            description="(nvblox_camera) comma-separated registered-depth image topics to fuse "
                        "(default = all 5 body cams; set to just frontleft for a subset)"),
        DeclareLaunchArgument("deskew_source", default_value="twist",
                              description="kissicp/genz reframe deskew omega_z source: "
                                          "twist (leg odom, default) | imu (BNO055 gyro /bno055/imu)"),
        DeclareLaunchArgument("imu_gyro_sign", default_value="1.0",
                              description="flip BNO055 gyro z if the tape mount inverts the axis "
                                          "(+1 validated on imu_drive; verify via §10 gyro sign check)"),
        DeclareLaunchArgument("cuvslam_multicam_mode", default_value="Performance"),
        DeclareLaunchArgument("cuvslam_sync_slop", default_value="0.02"),
        DeclareLaunchArgument("cuvslam_rotate90_front", default_value="none"),
        DeclareLaunchArgument("cuvslam_rgbd_crop", default_value="0",
                              description="(cuvslam_rgbd) square centre-crop px on frontleft (0=full 640x480); "
                                          "crop trims fisheye edge distortion, central FOV tracks best"),
        DeclareLaunchArgument("cuvslam_rgbd_depth_scale", default_value="0.0",
                              description="(cuvslam_rgbd) depth_scale_factor; 0=auto from ImageResponse "
                                          "(BD=999). cuVSLAM DIVIDES: m=px/scale"),
        # Credentials come from the environment (same variables spot_ros2 reads; see .env.example).
        DeclareLaunchArgument("graphnav_hostname", default_value=os.environ.get("SPOT_IP", ""),
                              description="(graphnav) Spot hostname for the map publisher SDK connection (env SPOT_IP)"),
        DeclareLaunchArgument("graphnav_username", default_value=os.environ.get("BOSDYN_CLIENT_USERNAME", ""),
                              description="(graphnav) Spot username (env BOSDYN_CLIENT_USERNAME)"),
        DeclareLaunchArgument("graphnav_password", default_value=os.environ.get("BOSDYN_CLIENT_PASSWORD", ""),
                              description="(graphnav) Spot password (env BOSDYN_CLIENT_PASSWORD)"),
        DeclareLaunchArgument("graphnav_mode", default_value="record",
                              description="(graphnav) record | localize | download"),
        DeclareLaunchArgument("graphnav_graph_path", default_value="",
                              description="(graphnav localize) path to a .walk map dir for upload"),
        DeclareLaunchArgument("graphnav_refresh_period", default_value="5.0",
                              description="(graphnav) map re-download + republish period (s); 0 = one-shot"),
        DeclareLaunchArgument("graphnav_waypoint_interval", default_value="8.0",
                              description="(graphnav record) CreateWaypoint interval (s)"),
        OpaqueFunction(function=launch_setup),
    ])
