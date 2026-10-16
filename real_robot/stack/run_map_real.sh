#!/usr/bin/env bash
# run_map_real.sh -- ONE command for the real-Spot mapping stack: rtabmap mapping launch
# (visual loop closures ON, rtabmap grids parked under /rtabmap/*) + cameras-only nvblox
# (proven real17-era noise params restored 2026-07-23 after the multi-publisher root cause
# was found; the aggressive noise bundle had pruned real sub-40cm features).
#
# Usage:   docker exec -it -e PREFIX=map1 spot_container bash /root/run_map_real.sh
# Close:   Ctrl-C here (kills BOTH mapping + nvblox cleanly), or: bash /root/stop_map_real.sh <PREFIX>
# Logs:    /root/nav2x_logs/<PREFIX>.mapping.log  +  <PREFIX>.nvblox.log
PREFIX=${PREFIX:-map1}
L=/root/nav2x_logs/$PREFIX
PIDFILE=/root/nav2x_logs/${PREFIX}_map_pids.txt
: > "$PIDFILE"

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-/root/fastdds_largemsg.xml}
source /opt/ros/humble/setup.bash
[ -f /root/spot_ws/install/setup.bash ] && source /root/spot_ws/install/setup.bash
set -u  # strict mode only AFTER ament sourcing (setup.bash trips on unbound vars)

# ---- nvblox tuning (proven values; override any via env) -------------------------------
FRONTIER_PERIOD=${FRONTIER_PERIOD:-1.0}
YAW_GATE_RADS=${YAW_GATE_RADS:-0.25}
TRANS_GATE_M=${TRANS_GATE_M:-0.05}
TRANS_GATE_MAX_SKIP_S=${TRANS_GATE_MAX_SKIP_S:-10.0}
OCCL_CULL=${OCCL_CULL:-true}
OCCL_ABOVE_M=${OCCL_ABOVE_M:-0.20}
OCCL_SIDE=${OCCL_SIDE:-1}
OCCL_BELOW_M=${OCCL_BELOW_M:-0.25}
LIDAR_Z_MIN_REL_BODY=${LIDAR_Z_MIN_REL_BODY:--0.3}
DEPTH_MIN_VALID_NEIGHBORS=${DEPTH_MIN_VALID_NEIGHBORS:-5}
DEPTH_CAM_MAX_RANGE=${DEPTH_CAM_MAX_RANGE:-2.5}
DESPECKLE_MAX_CLUSTER=${DESPECKLE_MAX_CLUSTER:-6}
DESPECKLE_PERIOD_S=${DESPECKLE_PERIOD_S:-5.0}
DEPTH_CAM_TOPICS=${DEPTH_CAM_TOPICS:-/spot/depth_registered/frontleft/image,/spot/depth_registered/frontright/image,/spot/depth_registered/left/image,/spot/depth_registered/right/image,/spot/depth_registered/back/image}
CM_BODY_ZLO=${CM_BODY_ZLO:--0.38}
CM_BODY_ZHI=${CM_BODY_ZHI:-0.12}
OBSTACLE_THRESH=${OBSTACLE_THRESH:-0.15}
# NVBLOX_VARIANT: "" (default) = protected run_nvblox_live_robot.sh with the body-relative
# costmap band; "v2" = run_nvblox_live_robot_v2.sh with the FLOOR-relative band (anchors the
# obstacle slice to the local support surface H(x,y); drift-immune + body-height-immune).
NVBLOX_VARIANT=${NVBLOX_VARIANT:-}
CM_FLOOR_ZLO=${CM_FLOOR_ZLO:-0.30}
CM_FLOOR_ZHI=${CM_FLOOR_ZHI:-0.80}
CM_H_MEDIAN_K=${CM_H_MEDIAN_K:-0}     # 1 = 3x3 median on support H (floor-leak outlier fix)
CM_DESPECKLE=${CM_DESPECKLE:-0}       # clear occupied 2D islands <= N cells in /map
export FRONTIER_PERIOD YAW_GATE_RADS TRANS_GATE_M TRANS_GATE_MAX_SKIP_S OCCL_CULL \
  OCCL_ABOVE_M OCCL_SIDE OCCL_BELOW_M LIDAR_Z_MIN_REL_BODY DEPTH_MIN_VALID_NEIGHBORS \
  DEPTH_CAM_MAX_RANGE DESPECKLE_MAX_CLUSTER DESPECKLE_PERIOD_S DEPTH_CAM_TOPICS

# ---- stale-map-stack sweep (mirror of the nav launcher's; multi-publisher lesson) ------
for pid in $(ls /proc | grep -E "^[0-9]+$"); do
  [ "$pid" = "$$" ] && continue
  c=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null) || continue
  case "$c" in
    *spot_nvblox_mapping.launch.py*|*nvblox_live.py*|*rtabmap*|*rgbd_sync*|*velodyne_driver*|*velodyne_transform*)
      kill -9 "$pid" 2>/dev/null && echo "[sweep] killed stale $pid: ${c:0:90}";;
  esac
done
sleep 1.0

PIDS=()
cleanup(){
  echo; echo "[run_map_real] stopping mapping + nvblox..."
  for p in "${PIDS[@]}"; do kill -TERM -- -"$p" 2>/dev/null; done
  sleep 3
  for p in "${PIDS[@]}"; do kill -KILL -- -"$p" 2>/dev/null; done
  echo "[run_map_real] done."
  exit 0
}
trap cleanup INT TERM

# ---- 1. mapping (rtabmap + velodyne + use_camera closures) -----------------------------
setsid ros2 launch /root/spot_nvblox_mapping.launch.py \
  odom_source:=rtabmap rtab_restart_map:=true nvblox_camera:=true use_camera:=true \
  run_nvblox:=false frontiers:=false rviz:=true use_sim_time:=false \
  > "$L.mapping.log" 2>&1 &
MAP_PID=$!
PIDS+=("$MAP_PID"); echo "mapping $MAP_PID" >> "$PIDFILE"
echo "[run_map_real] mapping launch pid=$MAP_PID (log $L.mapping.log)"

# ---- 2. wait for TF map->spot/body before nvblox ---------------------------------------
echo -n "[run_map_real] waiting for TF map->spot/body "
ok=""
for i in $(seq 1 30); do
  if timeout 3 ros2 run tf2_ros tf2_echo map spot/body 2>/dev/null | grep -q Translation; then ok=1; break; fi
  echo -n "."
  sleep 2
done
echo
[ -z "$ok" ] && { echo "[run_map_real] TF never appeared -- check driver/velodyne. Ctrl-C to abort or wait."; }

# ---- 3. nvblox (cameras + costmap band; body-relative default, floor-relative if VARIANT=v2)
if [ "$NVBLOX_VARIANT" = "v2" ]; then
  echo "[run_map_real] nvblox variant=v2 (FLOOR-relative costmap band [$CM_FLOOR_ZLO,$CM_FLOOR_ZHI])"
  setsid bash /root/run_nvblox_live_robot_v2.sh \
    -p cm_floor_relative:=true -p cm_floor_zlo:=${CM_FLOOR_ZLO} -p cm_floor_zhi:=${CM_FLOOR_ZHI} \
    -p cm_body_zlo:=${CM_BODY_ZLO} -p cm_body_zhi:=${CM_BODY_ZHI} \
    -p obstacle_thresh:=${OBSTACLE_THRESH} \
    -p cm_h_median_k:=${CM_H_MEDIAN_K} -p cm_despeckle_max_cluster:=${CM_DESPECKLE} \
    > "$L.nvblox.log" 2>&1 &
else
  setsid bash /root/run_nvblox_live_robot.sh \
    -p cm_body_relative:=true -p cm_body_zlo:=${CM_BODY_ZLO} -p cm_body_zhi:=${CM_BODY_ZHI} \
    -p obstacle_thresh:=${OBSTACLE_THRESH} \
    > "$L.nvblox.log" 2>&1 &
fi
NV_PID=$!
PIDS+=("$NV_PID"); echo "nvblox $NV_PID" >> "$PIDFILE"
echo "[run_map_real] nvblox pid=$NV_PID (log $L.nvblox.log)"
echo "[run_map_real] UP. Ctrl-C here to stop both. Verify: grep 'depth CAMERA fusion ON' $L.nvblox.log"

wait
