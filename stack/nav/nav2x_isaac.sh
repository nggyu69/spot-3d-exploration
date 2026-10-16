#!/usr/bin/env bash
# nav2x_isaac.sh -- ISAAC SIM click-nav chain (S3). Variant of nav2x_spot3.sh; the protected
# files (nav_safety.py, nav_nvblox.rviz, ...) are RUN here, never edited.
#
# Chain (nav_safety is the SOLE /cmd_vel publisher):
#
#   /Spot/Velodyne_Puck/point_cloud --p2l--> /scan --> nav_safety front gate
#                                                 \-> MPPI obstacle_layer
#   rviz "Publish Point" -> /clicked_point --nav2x_click_goal--> /way_point
#   /way_point --nav2x_goal_relay2 (A* on nvblox /map)--> ONE FollowPath goal
#              --> MPPI controller_server --> /nav2x_ctrl_cmd
#              --> nav2r_cap_floor (cap + deadband floor) --> /cmu_cmd_vel
#              --> nav_safety --> /cmd_vel
#   /odom --odom_vel_shim--> /odom_vel  (nav_safety stuck watchdog + MPPI velocity feedback)
#
# vs nav2x_spot3.sh:
#   * no rtabmap, no nvblox, no explorer -- run_map_sim.sh (S2) owns all of those. This script
#     starts ONLY the nav chain, so the map survives a nav restart.
#   * /Spot/odometry -> /odom everywhere (nav_safety param, MPPI yaml).
#   * fastdds_udp_only.xml (cross-container DDS to isaac-sim).
#   * nav2x_click_goal.py IS started -- click-nav is the point of this stage.
#   * scan_timeout 1.0 -> 2.5: Isaac's lidar is ~1.9-2.7 Hz while walking (0.37-0.53 s/scan),
#     which leaves almost no margin under nav_safety's 1.0 s fail-safe; one dropped scan would
#     freeze forward motion.
#   * odom_vel_shim.py in front of nav_safety and MPPI. Isaac's /odom carries pose only --
#     twist.twist is identically zero -- so nav_safety's stuck watchdog aborted every goal
#     about every 6 s while the robot was walking fine, and MPPI planned every rollout from
#     rest. The shim differences the pose into a real body-frame twist on /odom_vel.
#     MEASURED: without it, goal 1 walked 1.64 m of a 4.47 m goal and stalled (7 STUCK events).
#   * nav2r_cap_floor.py inserted between MPPI and nav_safety, which the Webots chain does not
#     have but the hardware chain does -- the Isaac policy shares the real robot's low-command
#     deadband. See the note at step 3b.
#
# Run:   docker exec -e PREFIX=nav3a spot_container bash /root/nav2x_isaac.sh
# Stop:  bash /root/nav2x_stop.sh <PREFIX>
set -o pipefail
set +u
source /opt/ros/humble/setup.bash
source /root/spot_ws/install/setup.bash 2>/dev/null || true
set -u

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-/root/fastdds_udp_only.xml}

PREFIX=${PREFIX:-nav3a}
LOG_DIR=${LOG_DIR:-/root/nav2x_logs}
# SPEED CAP RAISED 0.30 -> 0.45, measured 2026-08-15. See LIN_FLOOR below for the data:
# the stage-1d policy's gait threshold is ~0.40 m/s, so the old 0.30 cap made it impossible
# for cap_floor to ever emit a command the robot would actually walk on.
NAV_LINEAR_CAP=${NAV_LINEAR_CAP:-0.45}
NAV_ANGULAR_CAP=${NAV_ANGULAR_CAP:-0.4}
ARRIVE_RADIUS=${ARRIVE_RADIUS:-0.35}
SCAN_TIMEOUT=${SCAN_TIMEOUT:-2.5}
# STUCK_TIMEOUT (nav_safety param; the protected file itself is untouched).
# MEASURED 2026-08-15: the stage-1d policy takes ~6 s to initiate a gait from rest at
# vx=0.25 (open loop, constant command: 1.656 m in 16 s = 0.103 m/s average against a
# 0.18 m/s steady-state, i.e. the first ~6 s produce no motion). nav_safety's default
# stuck_timeout is 6.0 s, so the watchdog fired at exactly the moment the robot was about
# to start walking: it cancelled the FollowPath goal, MPPI stopped, /cmd_vel went to zero,
# the gait reset, and the next attempt hit the same wall -- a start-stop loop that never
# covered the last metre of ANY goal.
# This was previously MASKED: odom_vel_shim.py differenced pose including gait bob, so a
# standing robot reported |v| above the 0.02 stuck threshold. With the driver's true twist
# (standing = 0.0001) the watchdog became correctly sensitive and exposed the real problem.
# 15 s leaves the watchdog its job (a genuinely wedged robot is still caught) while giving
# the gait more than twice the time it needs to start.
STUCK_TIMEOUT=${STUCK_TIMEOUT:-15.0}
MPPI_YAML=${MPPI_YAML:-/root/nav2x_isaac_mppi.yaml}
CTRL_CMD_TOPIC=${CTRL_CMD_TOPIC:-/nav2x_ctrl_cmd}       # RAW MPPI out, before cap_floor
CAPPED_CMD_TOPIC=${CAPPED_CMD_TOPIC:-/nav2x_capped_cmd} # cap_floor out, before gait_bias
# MEASURED linear floor: the stage-1d policy needs BOTH channels above a threshold.
# vx=0.15 with wz=0.06 still produced NO motion (MPPI's raw final-approach command was 0.078,
# which cap_floor lifted to 0.15 -- not enough); vx=0.25 with wz=0.04 walked at 0.18 m/s.
# 0.25 is therefore the working floor, just under the 0.30 cap.
# LIN_FLOOR RAISED 0.25 -> 0.40, measured 2026-08-15 on dune_world FLAT ground at
# (5.35, 1.08), open-loop constant command, 14 s per rung, wz held at 0.06:
#     vx 0.25 -> 0.050 m (0.003 m/s)   no gait
#     vx 0.30 -> 0.187 m (0.013 m/s)   no gait
#     vx 0.35 -> 0.064 m (0.005 m/s)   no gait
#     vx 0.40 -> 1.797 m (0.128 m/s)   WALKS
#     vx 0.45 -> 3.024 m (0.216 m/s)   walks well
# The gait threshold is between 0.35 and 0.40 -- NOT the 0.25 the S3 stage recorded. 0.25
# was marginal-by-luck on ramp_world near spawn (it managed 0.103 m/s there, against
# 0.216 m/s at 0.45) and it is flatly below threshold elsewhere. That is the real reason
# every goal died in its last metre: MPPI's final approach decays, cap_floor lifts it to
# LIN_FLOOR, and LIN_FLOOR itself was below the speed at which this policy walks at all.
# NOTE the cap, not just the floor, had to move: cap_floor cannot emit above NAV_LINEAR_CAP,
# so raising the cap to 0.40 while leaving the floor at 0.25 (the first A/B tried here)
# changes nothing about the final approach and fails identically.
LIN_FLOOR=${LIN_FLOOR:-0.40}
LAT_FLOOR=${LAT_FLOOR:-0.15}
# MEASURED yaw floor for the stage-1d gait: wz=0.00 -> 0.00-0.23 m per 12 s (no gait);
# wz=0.04 -> 2.13 m; wz=0.08 -> 2.02 m; wz=0.15 -> 1.07 m (turns too hard to make distance).
# 0.06 sits just above the proven-sufficient 0.04, so the injected weave is only ~+/-5 deg.
WZ_MIN=${WZ_MIN:-0.06}
WZ_HOLD_S=${WZ_HOLD_S:-1.5}  # sign hold; faster alternation averages to "straight" again
CLOUD_TOPIC=${CLOUD_TOPIC:-/Spot/Velodyne_Puck/point_cloud}
SCAN_TOPIC=${SCAN_TOPIC:-/scan}
MAP_FRAME=${MAP_FRAME:-map}
ODOM_FRAME=${ODOM_FRAME:-odom}
BASE_FRAME=${BASE_FRAME:-base_link}
RAW_ODOM_TOPIC=${RAW_ODOM_TOPIC:-/odom}
# ODOM SHIM RETIRED 2026-08-15. `spot_lidar_ros2.py` now publishes a real body-frame twist
# on /odom (verified walking: |v| mean 0.183 m/s, 655/662 samples non-zero; standing 0.0001),
# so odom_vel_shim.py -- which existed only to synthesise that twist -- is redundant. The
# in-source version is strictly better: same EMA (alpha 0.3), one fewer node, one fewer
# topic hop, and no chance of the shim and the driver disagreeing. Set USE_ODOM_SHIM=1 to
# bring the shim back (e.g. against an OLD sim binary whose /odom twist is still zero).
USE_ODOM_SHIM=${USE_ODOM_SHIM:-0}
if [ "$USE_ODOM_SHIM" = "1" ]; then
  ODOM_TOPIC=${ODOM_TOPIC:-/odom_vel}
else
  ODOM_TOPIC=${ODOM_TOPIC:-$RAW_ODOM_TOPIC}
fi
# p2l band, in BASE_FRAME. Same values as the hardware velodyne path.
P2L_MIN_H=${P2L_MIN_H:--0.1}
P2L_MAX_H=${P2L_MAX_H:-0.6}
# SELF-MARKING FIX (plan 9.11 ranked fix 3). The MPPI footprint is
# [[0.48,0.18],[0.48,-0.18],[-0.48,-0.18],[-0.48,0.18]] -- half-LENGTH 0.48 m. With
# range_min 0.40 m, any wall between 0.40 and 0.48 m returns a scan point that lands INSIDE
# the footprint rectangle, so the robot marks its own footprint LETHAL. With
# `CostCritic consider_footprint: true` a footprint already in collision invalidates all
# 2000 rollouts, MPPI aborts, and (pre-Fix-2) nothing ever resent the goal: permanent
# deadlock. MEASURED at the wedge: 34/119 footprint cells LETHAL in the local costmap while
# the underlying nvblox /map had only 6/119. 0.50 > 0.48 makes that geometrically
# impossible. Cost: a 10 cm blind ring, which is inside the footprint and therefore not
# usable clearance anyway.
P2L_RANGE_MIN=${P2L_RANGE_MIN:-0.50}
# SPEED CAP (plan 9.11 / dune stall). The stage-1d policy climbs dune flanks fine at 0.5+
# under teleop but stalls at the 0.25-0.30 nav cap on a pitched face. MPPI_VX_MAX patches
# the MPPI yaml's vx_max to match NAV_LINEAR_CAP so the whole cap chain moves together
# (MPPI sample space -> cap_floor cap -> nav_safety linear_cap); leaving them inconsistent
# means MPPI plans speeds that cap_floor then clips, which reads as a stall.
MPPI_VX_MAX=${MPPI_VX_MAX:-$NAV_LINEAR_CAP}

mkdir -p "$LOG_DIR"
PIDFILE="$LOG_DIR/${PREFIX}_spot_pids.txt"
: > "$PIDFILE"
L="$LOG_DIR/$PREFIX"

record(){ echo "$2 $1" >> "$PIDFILE"; echo "[nav2x_isaac] started $2 pid=$1"; }
start(){ local n="$1"; shift; setsid nohup "$@" >"$L.$n.log" 2>&1 & record "$!" "$n"; }

# ---- STALE-CHAIN SWEEP: multi-publisher leakage on /cmd_vel + /scan was the dominant
# hardware failure. Kill leftovers from ANY prior nav run by exact PID, cmdline-verified.
# Deliberately does NOT match nvblox / the static TF -- S2's mapper must survive this.
for pid in $(ls /proc | grep -E "^[0-9]+$"); do
  [ "$pid" = "$$" ] && continue
  c=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null) || continue
  case "$c" in
    *pointcloud_to_laserscan_node*|*nav_safety.py*|*nav2_controller*controller_server*|*nav2x_goal_relay2*|*nav2r_goal_relay*|*nav2x_click_goal*|*nav2r_click_goal*|*nav2_lifecycle_manager*|*nav2r_cap_floor*|*cmd_gait_bias.py*|*odom_vel_shim.py*|*drive_sim.py*|*nav_goal_test.py*|*nav2x_stall_escape.py*|*escape_yaw.py*)
      kill -9 "$pid" 2>/dev/null && echo "[sweep] killed stale $pid: ${c:0:90}";;
  esac
done
sleep 1.0

echo "[nav2x_isaac] PREFIX=$PREFIX map=$MAP_FRAME odom=$ODOM_FRAME base=$BASE_FRAME odom_topic=$ODOM_TOPIC"
echo "[nav2x_isaac] caps lin=$NAV_LINEAR_CAP ang=$NAV_ANGULAR_CAP arrive=$ARRIVE_RADIUS scan_timeout=$SCAN_TIMEOUT mppi=$MPPI_YAML"
echo "[nav2x_isaac] p2l range_min=$P2L_RANGE_MIN (footprint half-length 0.48) mppi_vx_max=$MPPI_VX_MAX lin_floor=$LIN_FLOOR"

# ---- MPPI yaml: patch vx_max to MPPI_VX_MAX into a per-PREFIX copy. The source yaml is
# never mutated, so an A/B is just a different MPPI_VX_MAX and the run is self-documenting.
RUN_YAML="$LOG_DIR/${PREFIX}_mppi.yaml"
sed -E "s/^([[:space:]]*)vx_max:[[:space:]]*[0-9.]+/\1vx_max: $MPPI_VX_MAX/" \
  "$MPPI_YAML" > "$RUN_YAML"
if ! grep -qE "^[[:space:]]*vx_max:[[:space:]]*$MPPI_VX_MAX[[:space:]]*$" "$RUN_YAML"; then
  echo "[nav2x_isaac] FATAL: vx_max patch failed in $RUN_YAML" >&2
  grep -nE "vx_max" "$RUN_YAML" >&2
  exit 1
fi
echo "[nav2x_isaac] run yaml=$RUN_YAML ($(grep -E '^[[:space:]]*vx_max:' "$RUN_YAML" | tr -d ' '))"
MPPI_YAML="$RUN_YAML"

# ---- 0. odom velocity shim -- OFF by default; the driver now fills the twist itself. ----
if [ "$USE_ODOM_SHIM" = "1" ]; then
  echo "[nav2x_isaac] odom shim ENABLED: $RAW_ODOM_TOPIC -> $ODOM_TOPIC"
  start odom_shim python3 /root/odom_vel_shim.py --ros-args \
    -p use_sim_time:=true \
    -p in_topic:="$RAW_ODOM_TOPIC" \
    -p out_topic:="$ODOM_TOPIC" \
    -p alpha:=0.3
  sleep 2
else
  echo "[nav2x_isaac] odom shim OFF -- consuming the driver's own twist on $ODOM_TOPIC"
fi

# ---- 1. /scan (nav_safety front gate AND MPPI obstacle_layer). Without it nav_safety's
# fail-safe freezes all forward motion by design. ----
start p2l_scan ros2 run pointcloud_to_laserscan pointcloud_to_laserscan_node --ros-args \
  -p use_sim_time:=true \
  -p target_frame:="$BASE_FRAME" \
  -p transform_tolerance:=0.05 \
  -p min_height:="$P2L_MIN_H" \
  -p max_height:="$P2L_MAX_H" \
  -p angle_min:=-3.14159 \
  -p angle_max:=3.14159 \
  -p angle_increment:=0.0087 \
  -p scan_time:=0.5 \
  -p range_min:="$P2L_RANGE_MIN" \
  -p range_max:=${P2L_RANGE_MAX:-8.0} \
  -p use_inf:=true \
  -p inf_epsilon:=1.0 \
  -r cloud_in:="$CLOUD_TOPIC" \
  -r scan:="$SCAN_TOPIC"
sleep 3

# ---- 2. nav_safety: PROTECTED file, SOLE /cmd_vel owner. Params only -- no logic edit. ----
start nav_safety python3 /root/nav_safety.py --ros-args \
  -p use_sim_time:=true \
  -p cmd_input_topic:=/cmu_cmd_vel \
  -p cmd_output_topic:=/cmd_vel \
  -p escape_mode_enabled:=true \
  -p escape_input_topic:=/cmu_escape_cmd_vel \
  -p escape_linear_cap:=0.1 \
  -p escape_distance_cap:=0.5 \
  -p escape_duration_cap:=10.0 \
  -p scan_topic:="$SCAN_TOPIC" \
  -p scan_timeout:="$SCAN_TIMEOUT" \
  -p stuck_timeout:="$STUCK_TIMEOUT" \
  -p odom_topic:="$ODOM_TOPIC" \
  -p linear_cap:="$NAV_LINEAR_CAP" \
  -p angular_cap:="$NAV_ANGULAR_CAP"
sleep 2

# ---- 3. MPPI controller_server -> RAW cmd on /nav2x_ctrl_cmd (cap_floor sits after it) ----
start controller_server ros2 run nav2_controller controller_server --ros-args \
  --params-file "$MPPI_YAML" -r cmd_vel:="$CTRL_CMD_TOPIC"
start lifecycle ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args \
  -p use_sim_time:=true -p autostart:=true \
  -p "node_names:=['controller_server']" -p bond_timeout:=0.0
sleep 6

# ---- 3b. cap_floor: MPPI raw -> cap + x/y floor -> /cmu_cmd_vel (nav_safety's input).
# The Isaac stage-1d policy has the same low-command deadband as the real robot: MEASURED,
# a commanded 0.078 m/s produced 0.001 m/s of actual motion, so MPPI's slow final approach
# stalled ~1.3 m short of every goal and nav_safety (correctly) called it stuck. cap_floor
# lifts small non-zero commands to LIN_FLOOR so they actually produce gait. ----
IN_TOPIC="$CTRL_CMD_TOPIC" IN_TYPE=twist OUT_TOPIC="$CAPPED_CMD_TOPIC" \
  CAP_LIN="$NAV_LINEAR_CAP" CAP_ANG="$NAV_ANGULAR_CAP" \
  LIN_FLOOR="$LIN_FLOOR" LAT_FLOOR="$LAT_FLOOR" \
  USE_SIM_TIME=true LOG_DIR="$LOG_DIR" PREFIX="$PREFIX" \
  start cap_floor python3 /root/nav2r_cap_floor.py
sleep 2

# ---- 3c. gait bias -> /cmu_cmd_vel. The stage-1d policy will not walk on a PURE-STRAIGHT
# command: MEASURED, vx=0.30 wz=0.00 for 12 s from standstill moved the robot 0.00 m, while
# vx=0.20 wz=0.15 moved it 1.07 m. It is the angular channel that gates the gait, so this
# node guarantees |wz| >= WZ_MIN whenever a linear command is active, alternating the sign to
# keep the injected yaw integral near zero. Without it MPPI stalls on every straight approach.
IN_TOPIC="$CAPPED_CMD_TOPIC" OUT_TOPIC=/cmu_cmd_vel \
  start gait_bias python3 /root/cmd_gait_bias.py --ros-args \
  -p use_sim_time:=true \
  -p in_topic:="$CAPPED_CMD_TOPIC" -p out_topic:=/cmu_cmd_vel \
  -p wz_min:="$WZ_MIN" -p hold_s:="$WZ_HOLD_S"
sleep 2

# ---- 4. goal relay: /way_point -> A* on nvblox /map -> ONE FollowPath goal (settle/stop) ----
WAYPOINT_TOPIC=/way_point MAP_TOPIC=/map MAP_FRAME="$MAP_FRAME" TARGET_FRAME="$ODOM_FRAME" \
  BASE_FRAME="$BASE_FRAME" SEED_PATH_TOPIC=/nav2x/seed_path ARRIVE_RADIUS="$ARRIVE_RADIUS" \
  LOG_DIR="$LOG_DIR" PREFIX="$PREFIX" USE_SIM_TIME=true \
  start goal_relay python3 /root/nav2x_goal_relay2.py
sleep 2

# ---- 4b. stall-escape watchdog -> /cmu_escape_cmd_vel ----------------------------------
# nav_safety's escape channel is enabled above and, until now, had ZERO producers in every
# nav2x chain -- the recovery path existed but could never fire. This node is the producer:
# it watches for (a) a linear command flowing with no odom motion, or (b) a FollowPath
# ABORT with the goal still outstanding, and answers with a bounded YAW burst. Yaw, not
# reverse: nav_safety hard-clamps escape_linear_cap to 0.1 m/s and the stage-1d policy needs
# ~0.25 m/s to gait at all, so a linear escape is physically inert here (MEASURED 9.11).
# Publishes only while escaping, so the idle publisher count on /cmu_escape_cmd_vel is 1
# with zero traffic.
LOG_DIR="$LOG_DIR" PREFIX="$PREFIX" \
  start stall_escape python3 /root/nav2x_stall_escape.py --ros-args \
  -p use_sim_time:=true \
  -p cmd_topic:=/cmu_cmd_vel \
  -p odom_topic:="$ODOM_TOPIC" \
  -p waypoint_topic:=/way_point \
  -p escape_topic:=/cmu_escape_cmd_vel \
  -p arrive_radius:="$ARRIVE_RADIUS" \
  -p stall_time:="${ESCAPE_STALL_TIME:-18.0}" \
  -p abort_grace:="${ESCAPE_ABORT_GRACE:-4.0}" \
  -p yaw_speed:="${ESCAPE_YAW_SPEED:-0.35}" \
  -p yaw_time:="${ESCAPE_YAW_TIME:-8.0}" \
  -p cooldown:="${ESCAPE_COOLDOWN:-30.0}"
sleep 2

# ---- 5. rviz "Publish Point" (/clicked_point) -> /way_point ----
CLICK_TOPIC=/clicked_point WAYPOINT_TOPIC=/way_point MAP_FRAME="$MAP_FRAME" \
  start click_goal python3 /root/nav2x_click_goal.py

echo "[nav2x_isaac] ALL UP. pidfile=$PIDFILE logs=$L.*.log seed_path=/nav2x/seed_path"
echo "[nav2x_isaac] click a goal with rviz 'Publish Point', or: ros2 topic pub --once /clicked_point geometry_msgs/msg/PointStamped '{header: {frame_id: map}, point: {x: X, y: Y, z: 0.0}}'"
