#!/usr/bin/env bash
# run_nvblox_live_robot_v2.sh — v2 variant: identical to run_nvblox_live_robot.sh but launches
# nvblox_live_v2.py (adds the floor-relative costmap band; pass -p cm_floor_relative:=true
# -p cm_floor_zlo:=0.30 -p cm_floor_zhi:=0.80 via "$@" to enable it).
# run_nvblox_live_robot.sh — LIVE nvblox GPU 3D map (mesh + ESDF + /map) from the
# REAL Spot's raw VLP-16 stream. Runs on the LAPTOP, reusing the full x86 image
# (spot_container, :methods-wip lineage + nvblox build). The robot only streams
# velodyne over the CORE I/O forwarder+tunnel; ALL GPU mapping happens here.
#
# nvblox lives in /root/nvblox_venv (torch 2.9.1+cu128, built for sm_120 Blackwell),
# a SEPARATE venv from the system ROS python — so it must be launched as its own
# process (not a launch_ros Node). This script bakes that env.
#
#   USE_SIM_TIME=true   bag replay (replay_nvblox.sh sets this)
#   USE_SIM_TIME=false  the live robot (default)
# Any extra `--ros-args -p k:=v` pass straight through to override a param.
#
# Frames: scans are integrated at the map->spot/velodyne pose looked up from TF, so
# nvblox is ODOM-AGNOSTIC — whatever odom_source publishes map->spot/odom (leg / slam
# / kissicp / cuvslam / fastlio) shapes the map. target_frame=map => the correction
# is baked per scan (same as cloud_assembler accumulation_frame=map).
set -e
source /opt/ros/humble/setup.bash

export CUDA_HOME=/usr/local/cuda-12.8
VENV=/root/nvblox_venv
export LD_LIBRARY_PATH=$VENV/lib/python3.10/site-packages/nvblox_torch/lib/nvblox:/root/nvblox/build/nvblox:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}
# Big PointCloud2 over host loopback drops ~80% without the SHM profile (project gotcha).
# SAME-CONTAINER SHM here (bridge+odom+nvblox all in spot_container) — NOT the Isaac
# cross-container udp_only profile.
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-/root/fastdds_largemsg.xml}

USE_SIM_TIME=${USE_SIM_TIME:-false}
# 3D frontier voxels for nvblox_explorer.py. 0.0 = off (default; the launch's
# frontiers:=true arg sets this to 1.0, or export FRONTIER_PERIOD=1.0 directly).
FRONTIER_PERIOD=${FRONTIER_PERIOD:-0.0}

# Optional: fuse depth CAMERA(S) into the same TSDF. DEPTH_CAM_TOPICS='' = off (lidar-only,
# default); comma-separated registered-depth image topics otherwise. The launch's
# nvblox_camera:=true / replay_map.sh NVBLOX_CAM=1 set it (default = all 5 body cams). Denoise
# knobs (edge-jump / min-neighbours / bilateral / max-range) are overridable via env.
# YAW_GATE_RADS>0 (real robot only) skips DEPTH-CAMERA frames while the robot yaws faster
# than that (rad/s), suppressing rotate-in-place above-body floaters. 0.0 = disabled
# (default; lidar path + sim/replay behaviour unchanged). See depth_floater_forensics.md.
# TRANS_GATE_M>0 (real robot only) skips DEPTH-CAMERA frames while the robot dwells (moved
# < that many m in XY since the last integrated cam frame), suppressing dwell-time stereo
# floaters that only self-carve under camera translation; a frame is force-integrated every
# TRANS_GATE_MAX_SKIP_S so a parked robot never goes blind. 0.0 = disabled (default).
# DESPECKLE_MAX_CLUSTER>0 (real robot) periodically 3D connected-component labels the occupied
# grid and clears mid-air phantom clusters of <= that many voxels every DESPECKLE_PERIOD_S; thin
# real structure (legs) survives via floor-connected vertical runs. 0 = disabled (default).
# Recommended real value: DESPECKLE_MAX_CLUSTER=6 DESPECKLE_PERIOD_S=5.0.
DEPTH_CAM_TOPICS=${DEPTH_CAM_TOPICS:-}
DEPTH_CAM_ARGS=()
if [ -n "$DEPTH_CAM_TOPICS" ]; then
  DEPTH_CAM_ARGS=(-p depth_cam_topics:=${DEPTH_CAM_TOPICS} \
    -p depth_cam_max_range:=${DEPTH_CAM_MAX_RANGE:-3.0} \
    -p depth_edge_max_jump:=${DEPTH_EDGE_MAX_JUMP:-0.15} \
    -p depth_min_valid_neighbors:=${DEPTH_MIN_VALID_NEIGHBORS:-3} \
    -p depth_bilateral_sigma:=${DEPTH_BILATERAL_SIGMA:-0.0} \
    -p yaw_gate_rads:=${YAW_GATE_RADS:-0.0} \
    -p yaw_gate_odom_topic:=${YAW_GATE_ODOM_TOPIC:-/spot/odometry} \
    -p trans_gate_m:=${TRANS_GATE_M:-0.0} \
    -p trans_gate_max_skip_s:=${TRANS_GATE_MAX_SKIP_S:-10.0})
fi

exec $VENV/bin/python /root/nvblox_live_v2.py --ros-args \
  -p use_sim_time:=${USE_SIM_TIME} \
  -p cloud_topic:=/velodyne_points \
  -p target_frame:=map \
  -p voxel:=0.05 \
  -p min_range:=0.9 \
  -p max_height:=1.5 \
  -p lidar_z_min_rel_body:=${LIDAR_Z_MIN_REL_BODY:-0.0} \
  -p na:=1800 -p ne:=16 -p vfov:=0.5236 \
  -p mesh_period:=1.0 \
  -p esdf_period:=0.0 \
  -p costmap_period:=2.0 \
  -p map_topic:=/map -p map_frame:=map -p map_res:=0.05 \
  -p cm_zlo:=0.3 -p cm_zhi:=0.8 -p obstacle_thresh:=0.15 \
  -p frontier_period:=${FRONTIER_PERIOD} \
  -p frontier_topic:=/nvblox_live/frontier_voxels \
  -p fr_res:=0.10 -p fr_clearance:=${FR_CLEARANCE:-0.4} -p fr_zlo:=0.2 -p fr_zhi:=1.2 \
  -p fr_floor_relative:=true -p fr_zmin:=-0.5 -p fr_zmax:=2.5 \
  -p fr_above_lo:=${FR_ABOVE_LO:-0.2} -p fr_above_hi:=1.2 \
  -p fr_base_frame:=${FR_BASE_FRAME:-spot/body} \
  -p fr_body_below:=${FR_BODY_BELOW:-0.5} -p fr_body_above:=${FR_BODY_ABOVE:-0.8} \
  -p occl_cull:=${OCCL_CULL:-false} -p occl_above_m:=${OCCL_ABOVE_M:-0.20} -p occl_side:=${OCCL_SIDE:-0} \
  -p occl_below_m:=${OCCL_BELOW_M:-0.0} \
  -p despeckle_max_cluster:=${DESPECKLE_MAX_CLUSTER:-0} -p despeckle_period_s:=${DESPECKLE_PERIOD_S:-5.0} \
  "${DEPTH_CAM_ARGS[@]}" \
  "$@"
