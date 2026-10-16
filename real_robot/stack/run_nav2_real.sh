#!/usr/bin/env bash
# run_nav2_real.sh -- REAL-Spot Nav2/MPPI navigation chain (spot_container side).
#
# Launches ONLY the Nav2 chain. It does NOT start / touch the already-running driver, rtabmap,
# or nvblox_live -- those are the user's bring-up steps 1-3 (forwarder/tunnel/driver/stand ->
# spot_nvblox_mapping.launch.py odom_source:=rtabmap -> run_nvblox_live_robot.sh). This is the
# real-port replacement for the CMU chain (run_cmu_nav_real.sh stays as the untouched fallback).
#
# Chain (real frames baked in):
#   MPPI controller_server (nav2r_mppi.yaml) --cmd--> /nav2r_ctrl_cmd
#     -> nav2r_cap_floor  (cap 0.30/0.4 + x/y floor 0.15) --> /cmu_cmd_vel
#     -> nav_safety.py    (PROTECTED, sole /spot/cmd_vel owner, final cap + scan gate) --> /spot/cmd_vel
#   nav2r_goal_relay (A* on nvblox /map) : /way_point -> FollowPath to MPPI (settle/stop)
#   pointcloud_to_laserscan : /velodyne_points -> /scan  (nav_safety front gate AND obstacle_layer)
#   nav2r_click_goal : rviz "Publish Point" -> /way_point  (manual goals; FIRST session = no explorer)
#
# The explorer is NOT started here. First hardware session = manual click-goals. To add autonomous
# exploration later, run the UNCHANGED run_explorer_real.sh alongside this (Stage C).
#
# Run (manual click-goal session):  docker exec -e PREFIX=nav2r1 spot_container bash /root/run_nav2_real.sh
# Merged /scan (velodyne + 5 body depth cams, low-obstacle vision, odom-drift-immune):
#                                   docker exec -e PREFIX=nav2r1 -e SCAN_SOURCE=merged spot_container bash /root/run_nav2_real.sh
# Standing test (no scan producer -> nav_safety fail-safe freezes all motion):
#                                   docker exec -e PREFIX=nav2r0 -e SCAN_SOURCE=none spot_container bash /root/run_nav2_real.sh
set -o pipefail
set +u
source /opt/ros/humble/setup.bash
source /root/spot_ws/install/setup.bash 2>/dev/null || true
set -u

export ROS_DOMAIN_ID=0
export FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_largemsg.xml
export USE_SIM_TIME=false   # real robot has no /clock; nav2r_* python nodes read this

PREFIX=${PREFIX:-nav2r1}
LOG_DIR=${LOG_DIR:-/root/nav2x_logs}

# ---- real frames / topics (measured; see HARDWARE_PORT_CHECKLIST.md) ----
MAP_FRAME=${MAP_FRAME:-map}
ODOM_FRAME=${ODOM_FRAME:-spot/odom}     # MUST equal nav2r_mppi.yaml local_costmap.global_frame
BASE_FRAME=${BASE_FRAME:-spot/body}
CLOUD_TOPIC=${CLOUD_TOPIC:-/velodyne_points}
SCAN_TOPIC=${SCAN_TOPIC:-/scan}
ODOM_TOPIC=${ODOM_TOPIC:-/spot/odometry}
CMD_OUT_TOPIC=${CMD_OUT_TOPIC:-/spot/cmd_vel}   # BD driver cmd input
CTRL_CMD_TOPIC=${CTRL_CMD_TOPIC:-/nav2r_ctrl_cmd}   # RAW MPPI out
CMU_CMD_TOPIC=${CMU_CMD_TOPIC:-/cmu_cmd_vel}        # cap_floor out / nav_safety in

# ---- caps / floors ----
NAV_LINEAR_CAP=${NAV_LINEAR_CAP:-0.30}   # nav_safety final cap; >= MPPI vx_max so it never clamps below
NAV_ANGULAR_CAP=${NAV_ANGULAR_CAP:-0.4}
CAP_LIN=${CAP_LIN:-0.30}
CAP_ANG=${CAP_ANG:-0.4}
LIN_FLOOR=${LIN_FLOOR:-0.15}   # BD ignores forward |lin|<~0.13-0.15 (hardware-proven)
LAT_FLOOR=${LAT_FLOOR:-0.15}   # BD LATERAL threshold UNKNOWN -- test early; set 0.0 to disable
ARRIVE_RADIUS=${ARRIVE_RADIUS:-0.35}
MPPI_YAML=${MPPI_YAML:-/root/nav2r_mppi.yaml}
SCAN_SOURCE=${SCAN_SOURCE:-velodyne}   # velodyne | merged | none
#   velodyne : /scan from /velodyne_points only (current, UNCHANGED default)
#   merged   : nav2r_cloud_merge fuses velodyne + 5 body depth cams -> /nav2r_merged_cloud
#              (spot/body, per-source z-cropped), then p2l on THAT with a wide-open band.
#   none     : no /scan producer (standing test; nav_safety fail-safe freezes motion)
MERGE_CLOUD_TOPIC=${MERGE_CLOUD_TOPIC:-/nav2r_merged_cloud}

mkdir -p "$LOG_DIR"
PIDFILE="$LOG_DIR/${PREFIX}_nav2r_pids.txt"
: > "$PIDFILE"
L="$LOG_DIR/$PREFIX"

record(){ echo "$2 $1" >> "$PIDFILE"; echo "[nav2r] started $2 pid=$1"; }
start(){ local n="$1"; shift; setsid nohup "$@" >"$L.$n.log" 2>&1 & record "$!" "$n"; }

# ---- STALE-CHAIN SWEEP (2026-07-23): every restart leaked the previous cloud_merge + p2l
# (5 merge instances + a floor-scooping day-1 p2l were found co-publishing /scan — the "phantom
# pink field"). Before starting anything, kill leftovers from ANY prior chain run by exact PID,
# cmdline-verified. Never matches this launcher itself (its cmdline has none of these tokens).
for pid in $(ls /proc | grep -E "^[0-9]+$"); do
  [ "$pid" = "$$" ] && continue
  c=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null) || continue
  case "$c" in
    *nav2r_cloud_merge.py*|*pointcloud_to_laserscan_node*|*nav_safety.py*|*nav2_controller*controller_server*|*nav2r_goal_relay*|*nav2r_cap_floor*|*nav2r_click_goal*|*nav2_lifecycle_manager*)
      kill -9 "$pid" 2>/dev/null && echo "[sweep] killed stale $pid: ${c:0:90}";;
  esac
done
sleep 1.0


echo "[nav2r] real chain: PREFIX=$PREFIX map=$MAP_FRAME odom=$ODOM_FRAME base=$BASE_FRAME"
echo "[nav2r] caps lin=$NAV_LINEAR_CAP ang=$NAV_ANGULAR_CAP floor x=$LIN_FLOOR y=$LAT_FLOOR arrive=$ARRIVE_RADIUS scan=$SCAN_SOURCE mppi=$MPPI_YAML"

# ---- 1. (merged only) fuse velodyne + 5 body depth cams -> /nav2r_merged_cloud (spot/body) ----
#         Per-source z-crop happens INSIDE the node, so the downstream p2l band is wide-open.
if [ "$SCAN_SOURCE" = "merged" ]; then
  MERGED_CLOUD_TOPIC="$MERGE_CLOUD_TOPIC" CLOUD_TOPIC="$CLOUD_TOPIC" BASE_FRAME="$BASE_FRAME" \
    USE_SIM_TIME=false \
    start cloud_merge python3 /root/nav2r_cloud_merge.py
  sleep 1
fi

# ---- 2. <src> -> /scan (nav_safety front gate + MPPI obstacle_layer). 'none' = no producer
#         -> nav_safety fail-safe FREEZES all forward motion (standing test only). ----
#   velodyne : p2l on /velodyne_points, height band [P2L_MIN_H, P2L_MAX_H] in spot/body
#   merged   : p2l on /nav2r_merged_cloud, WIDE band (cropping already done per-source)
if [ "$SCAN_SOURCE" = "none" ]; then
  echo "[nav2r] SCAN_SOURCE=none -> NO /scan producer; nav_safety will freeze forward motion (fail-safe)"
else
  if [ "$SCAN_SOURCE" = "merged" ]; then
    P2L_CLOUD_IN="$MERGE_CLOUD_TOPIC"
    P2L_MIN_H=${P2L_MIN_H:--1.0}
    P2L_MAX_H=${P2L_MAX_H:-1.0}
  else   # velodyne (default)
    P2L_CLOUD_IN="$CLOUD_TOPIC"
    P2L_MIN_H=${P2L_MIN_H:--0.1}
    P2L_MAX_H=${P2L_MAX_H:-0.6}
  fi
  start p2l_scan ros2 run pointcloud_to_laserscan pointcloud_to_laserscan_node --ros-args \
    -p use_sim_time:=false \
    -p target_frame:="$BASE_FRAME" \
    -p transform_tolerance:=0.05 \
    -p min_height:="$P2L_MIN_H" \
    -p max_height:="$P2L_MAX_H" \
    -p angle_min:=-3.14159 \
    -p angle_max:=3.14159 \
    -p angle_increment:=0.0087 \
    -p scan_time:=0.1 \
    -p range_min:=0.4 \
    -p range_max:=${P2L_RANGE_MAX:-8.0} \
    -p use_inf:=true \
    -p inf_epsilon:=1.0 \
    -r cloud_in:="$P2L_CLOUD_IN" \
    -r scan:="$SCAN_TOPIC"
fi

# ---- 2. nav_safety: PROTECTED, sole /spot/cmd_vel owner. Only its topic/frame PARAMS are set
#         here -- no cap or logic edit. Consumes cap_floor's /cmu_cmd_vel. ----
start nav_safety python3 /root/nav_safety.py --ros-args \
  -p use_sim_time:=false \
  -p cmd_input_topic:="$CMU_CMD_TOPIC" \
  -p cmd_output_topic:="$CMD_OUT_TOPIC" \
  -p escape_mode_enabled:=true \
  -p escape_input_topic:=/cmu_escape_cmd_vel \
  -p escape_linear_cap:=0.1 \
  -p escape_distance_cap:=0.5 \
  -p escape_duration_cap:=10.0 \
  -p scan_topic:="$SCAN_TOPIC" \
  -p odom_topic:="$ODOM_TOPIC" \
  -p linear_cap:="$NAV_LINEAR_CAP" \
  -p angular_cap:="$NAV_ANGULAR_CAP"
sleep 2

# ---- 3. MPPI controller_server (nav2r_mppi.yaml) -> RAW cmd on /nav2r_ctrl_cmd ----
start controller_server ros2 run nav2_controller controller_server --ros-args \
  --params-file "$MPPI_YAML" -r cmd_vel:="$CTRL_CMD_TOPIC"
start lifecycle ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args \
  -p use_sim_time:=false -p autostart:=true \
  -p "node_names:=['controller_server']" -p bond_timeout:=0.0
sleep 5

# ---- 4. cap_floor: MPPI raw -> cap 0.30/0.4 + x/y floor -> /cmu_cmd_vel (nav_safety input) ----
IN_TOPIC="$CTRL_CMD_TOPIC" IN_TYPE=twist OUT_TOPIC="$CMU_CMD_TOPIC" \
  CAP_LIN="$CAP_LIN" CAP_ANG="$CAP_ANG" LIN_FLOOR="$LIN_FLOOR" LAT_FLOOR="$LAT_FLOOR" \
  USE_SIM_TIME=false LOG_DIR="$LOG_DIR" PREFIX="$PREFIX" \
  start cap_floor python3 /root/nav2r_cap_floor.py
sleep 1

# ---- 5. goal relay: /way_point -> A* on /map -> FollowPath to MPPI (settle/stop) ----
WAYPOINT_TOPIC=/way_point MAP_TOPIC=/map MAP_FRAME="$MAP_FRAME" \
  TARGET_FRAME="$ODOM_FRAME" BASE_FRAME="$BASE_FRAME" \
  SEED_PATH_TOPIC=/nav2x/seed_path ARRIVE_RADIUS="$ARRIVE_RADIUS" \
  USE_SIM_TIME=false LOG_DIR="$LOG_DIR" PREFIX="$PREFIX" \
  start goal_relay python3 /root/nav2r_goal_relay.py

# ---- 6. rviz click -> /way_point (manual goals for the first, explorer-less session) ----
CLICK_TOPIC=/clicked_point WAYPOINT_TOPIC=/way_point MAP_FRAME="$MAP_FRAME" USE_SIM_TIME=false \
  start click python3 /root/nav2r_click_goal.py

echo "[nav2r] real chain ALL UP. pidfile=$PIDFILE logs=$L.*.log seed_path=/nav2x/seed_path"
echo "[nav2r] place goals with rviz 'Publish Point'. Stop: bash /root/stop_nav2_real.sh $PREFIX"
