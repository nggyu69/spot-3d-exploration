#!/usr/bin/env bash
# CMU terrain-aware navigator — REAL Boston Dynamics Spot variant.
# Ported from the Webots sim launcher /root/run_cmu_nav.sh (md5 11dce68f094211b4e697253de914daa4).
#
# REAL-ROBOT DELTAS vs sim (see cmu_port_prep_report.md for rationale):
#   - use_sim_time:=false everywhere (real robot has no /clock).
#   - cloud  /velodyne_points        (raw VLP-16 ~11.8 Hz, frame spot/velodyne)   [sim: /Spot/Velodyne_Puck/point_cloud]
#   - odom   /spot/odometry          (frame spot/odom -> spot/body)               [sim: /Spot/odometry]
#   - world/target frame  spot/odom  (matches the odom message frame; bridge rejects
#                                     odom whose frame_id != TARGET_FRAME)         [sim: odom]
#   - final cmd  /spot/cmd_vel       (the driver's cmd input; /cmd_vel is unused)  [sim: /cmd_vel]
#   - CONSERVATIVE CLEARANCE: vehicleWidth 0.5, far_planner robot_dim 0.5          [sim: 0.4]
#   - terrain decayTime 15.0 / noDecayDis 1.5 kept as SIM-TUNED starting values (real
#     lidar min_range differs; see report — re-check after observing).
#   - explorer /way_point is in 'map'; the bridge TF-converts map->spot/odom (rtabmap).
#
# nav_safety.py is unchanged (sole /cmd_vel[->/spot/cmd_vel] owner, LOW caps). Only its
# topic/frame PARAMS are retargeted here — no cap or logic edit.
#
# This launcher starts ONLY the CMU chain (+ an optional velodyne->/scan node). It does
# NOT start / touch the already-running driver, rtabmap, or nvblox_live.
set -eo pipefail

source /opt/ros/humble/setup.bash
source /root/spot_ws/install/setup.bash
source /root/cmu_nav_ws/install/setup.bash
set -u

export ROS_DOMAIN_ID=0
export FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_largemsg.xml

# ---- REAL topic/frame retargeting for the bridge (all env-driven) ----
export CMU_USE_SIM_TIME=false
export CMU_TARGET_FRAME=spot/odom
export CMU_CLOUD_TOPIC=/velodyne_points
export CMU_ODOM_TOPIC=/spot/odometry
export CMU_WAYPOINT_TOPIC=/way_point
export CMU_SAFETY_OUTPUT_TOPIC=/spot/cmd_vel   # bridge watches the FINAL cmd here

# ---- escape / handoff tuning (unchanged from sim v7) ----
export CMU_YAW_BOUT_MAX=18.0
export CMU_STALL_DISPLACEMENT_WINDOW=30.0
export CMU_STALL_DISPLACEMENT_THRESHOLD=0.15
export CMU_STALL_GOAL_AGE=5.0
export CMU_STALL_COOLDOWN=30.0
export CMU_STALL_MAX_ESCAPES=4
export CMU_STALL_WINDOW=600.0
export CMU_STALL_REVERSE_SPEED=0.1
export CMU_STALL_REVERSE_DISTANCE=0.3
export CMU_STALL_YAW_SPEED=0.2
export CMU_STALL_YAW_MAX=18.0
export CMU_FAR_HANDOFF_TIMEOUT=10.0
export CMU_FAR_HANDOFF_MAX_REASSERTS=3
export CMU_FAR_HANDOFF_MIN_GOAL_DISTANCE=0.5
# Fallback-first handoff (real-terrain fix for FAR frequently failing to step):
# a NEW goal is fed straight to localPlanner at once (kills stale-goal walking
# and mid-path parking); FAR's stepped waypoints take over when produced. DEFAULT
# OFF here -- current FAR-first behavior unchanged; the launch command sets =1.
export CMU_FALLBACK_FIRST=${CMU_FALLBACK_FIRST:-0}

# ---- frames / topics used by the launched nodes ----
WORLD_FRAME=${WORLD_FRAME:-spot/odom}
CMD_OUT_TOPIC=${CMD_OUT_TOPIC:-/spot/cmd_vel}
ODOM_TOPIC=${ODOM_TOPIC:-/spot/odometry}
SCAN_TOPIC=${SCAN_TOPIC:-/scan}
CLOUD_TOPIC=${CLOUD_TOPIC:-/velodyne_points}
VEHICLE_WIDTH=${VEHICLE_WIDTH:-0.5}      # conservative real clearance (sim 0.4)
ROBOT_DIM=${ROBOT_DIM:-0.5}              # conservative real clearance (sim 0.4)
PF_MAXSPEED=${PF_MAXSPEED:-0.15}         # pathFollower maxSpeed/autonomySpeed cap (decimal;
                                         # nav_safety remains the final /spot/cmd_vel cap owner)

# SCAN_SOURCE: 'velodyne' launches pointcloud_to_laserscan (/velodyne_points -> /scan) so
# nav_safety's front gate has input. 'none' launches NO scan producer -> nav_safety then
# BLOCKS ALL forward motion (fail-safe freeze). Use 'none' only for Stage A standing tests.
SCAN_SOURCE=${SCAN_SOURCE:-velodyne}

LOG_DIR=${LOG_DIR:-${CMU_LOG_DIR:-/root/wgf_logs}}
PREFIX=${PREFIX:-${CMU_LOG_PREFIX:-real1}}
mkdir -p "$LOG_DIR"
PIDFILE="$LOG_DIR/${PREFIX}_cmu_pids.txt"
: > "$PIDFILE"

PIDS=()
record() { PIDS+=("$1"); echo "$2 $1" >> "$PIDFILE"; }
cleanup() {
  local pid
  trap - EXIT INT TERM
  for pid in "${PIDS[@]}"; do kill -INT "$pid" 2>/dev/null || true; done
  sleep 2
  for pid in "${PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

# ---- optional velodyne -> /scan for nav_safety's front gate (Stage B+) ----
if [ "$SCAN_SOURCE" = "velodyne" ]; then
  ros2 run pointcloud_to_laserscan pointcloud_to_laserscan_node --ros-args \
    -p use_sim_time:=false \
    -p target_frame:=spot/body \
    -p transform_tolerance:=0.05 \
    -p min_height:=-0.3 \
    -p max_height:=0.6 \
    -p angle_min:=-3.14159 \
    -p angle_max:=3.14159 \
    -p angle_increment:=0.0087 \
    -p scan_time:=0.1 \
    -p range_min:=0.4 \
    -p range_max:=20.0 \
    -p use_inf:=true \
    -p inf_epsilon:=1.0 \
    -r cloud_in:="$CLOUD_TOPIC" \
    -r scan:="$SCAN_TOPIC" \
    >"$LOG_DIR/${PREFIX}_p2l_scan.log" 2>&1 &
  record "$!" p2l_scan
fi

python3 /root/cmu_nav_bridge.py \
  >"$LOG_DIR/${PREFIX}_cmu_bridge.log" 2>&1 &
record "$!" bridge

python3 /root/nav_safety.py --ros-args \
  -p use_sim_time:=false \
  -p cmd_input_topic:=/cmu_cmd_vel \
  -p cmd_output_topic:="$CMD_OUT_TOPIC" \
  -p escape_mode_enabled:=true \
  -p escape_input_topic:=/cmu_escape_cmd_vel \
  -p escape_linear_cap:=0.1 \
  -p escape_distance_cap:=0.5 \
  -p escape_duration_cap:=10.0 \
  -p scan_topic:="$SCAN_TOPIC" \
  -p odom_topic:="$ODOM_TOPIC" \
  -p linear_cap:=0.15 \
  -p angular_cap:=0.4 \
  >"$LOG_DIR/${PREFIX}_cmu_safety.log" 2>&1 &
record "$!" nav_safety

/root/cmu_nav_ws/install/terrain_analysis/lib/terrain_analysis/terrainAnalysis --ros-args \
  -p use_sim_time:=false \
  -p scanVoxelSize:=0.05 \
  -p decayTime:=15.0 \
  -p noDecayDis:=1.5 \
  -p clearingDis:=8.0 \
  -p vehicleHeight:=0.7 \
  -p minRelZ:=-0.8 \
  -p maxRelZ:=1.2 \
  -p disRatioZ:=0.2 \
  >"$LOG_DIR/${PREFIX}_terrain_analysis.log" 2>&1 &
record "$!" terrain

/root/cmu_nav_ws/install/far_planner/lib/far_planner/far_planner --ros-args \
  -p use_sim_time:=false \
  -p world_frame:="$WORLD_FRAME" \
  -p robot_dim:="$ROBOT_DIM" \
  -p vehicle_height:=0.7 \
  -p local_planner_range:=3.0 \
  -p is_static_env:="${FAR_STATIC:-true}" \
  -p is_pub_boundary:=false \
  -p is_opencv_visual:=false \
  -r /odom_world:=/state_estimation \
  -r /terrain_cloud:=/cmu_terrain_map \
  -r /goal_point:=/cmu_far_goal \
  -r /way_point:=/cmu_far_way_point \
  >"$LOG_DIR/${PREFIX}_far_planner.log" 2>&1 &
record "$!" far_planner

/root/cmu_nav_ws/install/local_planner/lib/local_planner/localPlanner --ros-args \
  -p use_sim_time:=false \
  -p pathFolder:=/root/cmu_nav_ws/install/local_planner/share/local_planner/paths \
  -p vehicleLength:=1.1 \
  -p vehicleWidth:="$VEHICLE_WIDTH" \
  -p sensorOffsetX:=0.0 \
  -p sensorOffsetY:=0.0 \
  -p useTerrainAnalysis:=true \
  -p checkObstacle:=true \
  -p pathScale:=0.8 \
  -p minPathScale:=0.8 \
  -p pathScaleBySpeed:=false \
  -p minRelZ:=-0.8 \
  -p maxRelZ:=1.2 \
  -p maxSpeed:=0.15 \
  -p autonomyMode:=true \
  -p autonomySpeed:=0.15 \
  -r /way_point:=/cmu_way_point \
  >"$LOG_DIR/${PREFIX}_local_planner.log" 2>&1 &
record "$!" local_planner

/root/cmu_nav_ws/install/local_planner/lib/local_planner/pathFollower --ros-args \
  -p use_sim_time:=false \
  -p sensorOffsetX:=0.0 \
  -p sensorOffsetY:=0.0 \
  -p maxSpeed:="$PF_MAXSPEED" \
  -p autonomyMode:=true \
  -p autonomySpeed:="$PF_MAXSPEED" \
  -p lookAheadDis:=1.0 \
  -p yawRateGain:=2.5 \
  -p stopYawRateGain:=2.5 \
  -p maxYawRate:=22.0 \
  -p dirDiffThre:=0.30 \
  -p slowDwnDisThre:=1.5 \
  -r /cmd_vel:=/cmu_cmd_vel_stamped \
  >"$LOG_DIR/${PREFIX}_path_follower.log" 2>&1 &
record "$!" path_follower

echo "CMU REAL navigator started (world_frame=$WORLD_FRAME cmd_out=$CMD_OUT_TOPIC scan=$SCAN_SOURCE)"
echo "PIDs recorded in $PIDFILE:"
cat "$PIDFILE"
wait -n "${PIDS[@]}"
status=$?
echo "CMU REAL navigator child exited with status $status" >&2
exit "$status"
