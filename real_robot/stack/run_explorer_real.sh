#!/usr/bin/env bash
# nvblox_explorer (visitmark3) — REAL Spot wrapper (Stage C only).
# Env/arg-only retarget of the explorer — NO code edit, WGF gates untouched.
# Runs the latch-fixed /root/nvblox_explorer_latchfix.py by default (same as the sim);
# EXPLORER_PY=/root/nvblox_explorer.py restores the old one.
#
# REAL DELTAS vs sim ep_launch32 invocation:
#   - use_sim_time:=false        (sim: true)
#   - base_frame:=spot/body      (sim: base_link)  -- real odom child frame
#   - world_frame stays 'map'    (nvblox_live target_frame:=map; the bridge TF-converts
#                                 the /way_point map->spot/odom for the CMU chain)
#   - frontier/surface topics are the nvblox_live defaults and already correct on real:
#       /nvblox_live/frontier_voxels , /nvblox_live/support_surface
#
# Publishes /way_point (PointStamped, frame 'map'). Consumed by cmu_nav_bridge.py.
# Does NOT touch the running driver/rtabmap/nvblox.
set -eo pipefail
source /opt/ros/humble/setup.bash
source /root/spot_ws/install/setup.bash
set -u

export ROS_DOMAIN_ID=0
export FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_largemsg.xml

LOG_DIR=${LOG_DIR:-/root/wgf_logs}
PREFIX=${PREFIX:-real1}
STRATEGY=${STRATEGY:-count_gain}
WORLD_FRAME=${WORLD_FRAME:-map}
BASE_FRAME=${BASE_FRAME:-spot/body}
ROBOT_SNAP_MAX=${ROBOT_SNAP_MAX:-4.0}
EXPLORER_PY=${EXPLORER_PY:-/root/nvblox_explorer_latchfix.py}
mkdir -p "$LOG_DIR"
PIDFILE="$LOG_DIR/${PREFIX}_explorer_pids.txt"
: > "$PIDFILE"

python3 "$EXPLORER_PY" --ros-args \
  -p use_sim_time:=false \
  -p strategy:="$STRATEGY" \
  -p world_frame:="$WORLD_FRAME" \
  -p base_frame:="$BASE_FRAME" \
  -p robot_snap_max:="$ROBOT_SNAP_MAX" \
  "$@" \
  >"$LOG_DIR/${PREFIX}_explorer.log" 2>&1 &
echo "explorer $!" >> "$PIDFILE"
echo "explorer started pid=$! (world=$WORLD_FRAME base=$BASE_FRAME strategy=$STRATEGY)"
cat "$PIDFILE"
wait
