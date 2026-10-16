#!/usr/bin/env bash
# run_map_sim.sh -- ISAAC SIM variant of run_map_real.sh (S2 of the Isaac full-stack port).
# NEVER edit run_map_real.sh / run_nvblox_live_robot.sh / nvblox_live.py -- this is the variant.
#
# vs run_map_real.sh, three structural differences:
#   1. NO rtabmap. Isaac /odom is ground truth, so map->odom is a STATIC IDENTITY transform.
#      (Banked decision: rtabmap is not needed in sim; it also deletes the Webots
#      depth-cam-subscription-cycling hazard.)
#   2. CAMERAS-ONLY nvblox by default: cloud_topic:=/nolidar_disabled. Sim lidar corrupts the
#      TSDF under motion (banked Webots finding) -- the lidar is a /scan source for nav, NOT a
#      mapper input. MAP_LIDAR=1 re-enables it (see CREST FIXES below); default 0 is unchanged.
#   3. Cross-container DDS: FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml
#      (private /dev/shm blocks SHM between spot_container and isaac-sim), and use_sim_time
#      everywhere off Isaac's /clock.
#
# nvblox variant = v2 (FLOOR-relative costmap band). ramp_world is exactly its home turf: the
# band anchors to the local support surface H(x,y), so a ramp reads as traversable floor instead
# of a wall of occupied cells the way a fixed map-z band would.
#
# Usage:  docker exec -e PREFIX=s2map1 spot_container bash /root/run_map_sim.sh
# Stop:   bash /root/stop_map_sim.sh <PREFIX>
# Logs:   /root/nav2x_logs/<PREFIX>.nvblox.log  +  <PREFIX>.statictf.log
PREFIX=${PREFIX:-s2map1}
LOG_DIR=${LOG_DIR:-/root/nav2x_logs}
L=$LOG_DIR/$PREFIX
PIDFILE=$LOG_DIR/${PREFIX}_map_pids.txt
mkdir -p "$LOG_DIR" /root/nvblox_mesh
: > "$PIDFILE"

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-/root/fastdds_udp_only.xml}
source /opt/ros/humble/setup.bash
[ -f /root/spot_ws/install/setup.bash ] && source /root/spot_ws/install/setup.bash
set -u

# ---- Isaac frames / topics -------------------------------------------------------------
MAP_FRAME=${MAP_FRAME:-map}
ODOM_FRAME=${ODOM_FRAME:-odom}
BASE_FRAME=${BASE_FRAME:-base_link}
ODOM_TOPIC=${ODOM_TOPIC:-/odom}

# ---- nvblox tuning ---------------------------------------------------------------------
# Camera denoise + gate values are the demo10 (Webots-sim) set, which is the closest proven
# match to Isaac's rendered depth; the costmap band knobs are the proven hardware v2 set
# (OBSTACLE_THRESH=0.10 CM_H_MEDIAN_K=1 CM_DESPECKLE=6).
# depth_cam_min_range stays at the nvblox default 0.3 -- that is what filters the flank
# cameras' views of Spot's own legs (returns down to 0.065 m).
export USE_SIM_TIME=true
export DEPTH_CAM_TOPICS=${DEPTH_CAM_TOPICS:-/Spot/depth/front_left/image,/Spot/depth/front_right/image,/Spot/depth/left/image,/Spot/depth/right/image,/Spot/depth/back/image}
export DEPTH_CAM_MAX_RANGE=${DEPTH_CAM_MAX_RANGE:-3.0}
export DEPTH_MIN_VALID_NEIGHBORS=${DEPTH_MIN_VALID_NEIGHBORS:-3}
export DEPTH_EDGE_MAX_JUMP=${DEPTH_EDGE_MAX_JUMP:-0.15}
export YAW_GATE_RADS=${YAW_GATE_RADS:-0.25}
export YAW_GATE_ODOM_TOPIC=${YAW_GATE_ODOM_TOPIC:-$ODOM_TOPIC}
export TRANS_GATE_M=${TRANS_GATE_M:-0.05}
export TRANS_GATE_MAX_SKIP_S=${TRANS_GATE_MAX_SKIP_S:-10.0}
export OCCL_CULL=${OCCL_CULL:-true}
export OCCL_ABOVE_M=${OCCL_ABOVE_M:-0.20}
export OCCL_SIDE=${OCCL_SIDE:-1}
export OCCL_BELOW_M=${OCCL_BELOW_M:-0.25}
export DESPECKLE_MAX_CLUSTER=${DESPECKLE_MAX_CLUSTER:-6}
export DESPECKLE_PERIOD_S=${DESPECKLE_PERIOD_S:-5.0}
export FR_BASE_FRAME=${FR_BASE_FRAME:-$BASE_FRAME}
# MUST stay > 0 even though click-nav has no explorer: nvblox_live_v2 builds the support
# surface H(x,y) inside _publish_frontiers, and the FLOOR-relative costmap band reads it from
# self.support_surface_grid. With frontier_period=0 the support grid is never populated, the
# band silently falls back to a fixed z slice, and the log reads `known-floor=0/<n>`.
export FRONTIER_PERIOD=${FRONTIER_PERIOD:-1.0}

# ---- CREST FIXES (dune-crest UNKNOWN columns) -------------------------------------------
# A column only becomes FREE when the 0.30-0.80 m band ABOVE its own support surface is
# positively observed free. The five body cameras (3 m, mounted low, pitched down) look AT
# crest surfaces and never THROUGH the air above them, so crest columns stay UNKNOWN even
# though the 3D support surface maps them perfectly, and A* detours around traversable dunes.
# Three independent, default-OFF knobs (all three off => byte-for-byte the shipped behaviour):
#
#   MAP_LIDAR=1              re-enable the velodyne cloud as a mapper input. Lidar rays that
#                            graze over a crest and land beyond it are the only sensor that
#                            SWEEPS the air above a dune. ~2-3.6 Hz is plenty: the air is
#                            static, one clean pass classifies the column.
#   LIDAR_Z_MIN_REL_FLOOR    SURFACE-relative floor gate (the correct confinement on dunes):
#                            drop lidar points below H(x,y)+this, H = mapped support surface.
#                            A body-relative split rides up and down with the terrain and still
#                            admits far-field grazing returns that land UNDER the true ground
#                            (RViz: false voxels below the surface; measurably it sinks the
#                            support surface the costmap band anchors to). Columns with no
#                            support surface yet are untouched, so the lidar still reaches
#                            unexplored space.
#   LIDAR_Z_MIN_REL_BODY     hardware-style z-split: drop lidar points whose map-frame z is
#                            below body_z + this, so the cameras keep the floor and the lidar
#                            only contributes structure/air. NOTE for dune_world: nothing in
#                            that world stands above body height (dunes <= 0.31 m, boundary
#                            curb 0.40 m, body 0.51 m), so a POSITIVE split discards every
#                            return and the lidar contributes nothing. Use 0.0 (no split) or a
#                            negative value there; keep the positive hardware value indoors.
#   CM_FREE_IF_KNOWN_FLOOR=true   a column whose support surface is known and whose band holds
#                            no observed obstacle publishes FREE instead of UNKNOWN.
#   CM_H_MAX_K=1             crest-speckle guard: MAX+hole-fill the support height over a
#                            (2k+1)^2 window so steep crest cells (rejected by sf_compute's
#                            slope/rough gates) keep the floor-relative band instead of
#                            dropping to the BODY band, whose bottom (body_z-0.38 = 0.13 m)
#                            sits BELOW a dune crest and makes the crest mark itself occupied.
#   FR_SEAL_KNOWN_FLOOR=true  LAYER CONSISTENCY: the same known-floor rule applied to the
#                            FRONTIER layer. CM_FREE_IF_KNOWN_FLOOR alone makes /map and the
#                            frontier cloud disagree in the OPPOSITE direction -- /map calls a
#                            crest column free while the frontier layer still rings the crest
#                            with arcs, because the air above it is UNKNOWN and the free voxels
#                            beside it border that unknown. Those interior frontiers cannot be
#                            cleared by the body cameras at any pose, so the explorer chases
#                            goals it can never retire. With the seal on, an unknown voxel with
#                            mapped ground within FR_SEAL_DEPTH below it is not unexplored.
#   FR_SEAL_V2=true          REQUIRED whenever FR_SEAL_KNOWN_FLOOR=true. The v1 depth-only rule
#                            above is too broad: `occupied` includes ordinary swept FLOOR, and
#                            the low body cameras map the floor further out than they resolve
#                            the column above it, so the FORWARD FRONTIER RING at the sensor
#                            horizon already has mapped floor under it and v1 seals the ring
#                            itself. Measured (expsmall1, dune_world_small): frontier emission
#                            -96.8 %, WGF out=0, robot parked after 0.58 m at 22.5 % coverage,
#                            and the explorer's endgame latch permanently disabled because the
#                            residual is mixed rather than all-air. V2 keeps the identical
#                            vertical rule and adds a per-COLUMN gate -- seal only where the
#                            column is INTERIOR (every column within FR_SEAL_INTERIOR_R has
#                            mapped ground) OR a LOCAL-MAX CREST -- so interior unclearable air
#                            still dies while the forward ring survives.
#   FR_SEAL_INTERIOR_R=1.25  interiority radius (m). Must exceed the gap between "floor mapped"
#                            and "column resolved" at the horizon, and stay well under the 3 m
#                            camera range so interior regions still qualify.
#   FR_SEAL_RELIEF_MIN=0.15  local-max crest: minimum height above the window MINIMUM (m).
#                            Clears the measured support-surface noise band (RMS 0.058,
#                            p95 |e| 0.099 m). Raised to 1.5*fr_res internally if coarser.
#   FR_SEAL_RISE_TOL=0.10    local-max crest: maximum remaining rise above the column (m). THIS
#                            IS THE RAMP GUARD -- mid-ramp there is always more ramp higher up
#                            inside the window, so max-h exceeds this and mid-ramp NEVER seals
#                            (a bare "raised" test would seal the air over the ramp and kill the
#                            frontiers that carry the robot up it). A ramp's top landing does.
#   FR_SEAL_RELIEF_R=2.00    local-max crest window radius (m). Must exceed the widest dune
#                            half-footprint (dune_world_small AXIS_MAX = 2.00 m) or a broad
#                            mound reads as flat.
MAP_LIDAR=${MAP_LIDAR:-0}
LIDAR_CLOUD_TOPIC=${LIDAR_CLOUD_TOPIC:-/Spot/Velodyne_Puck/point_cloud}
export LIDAR_Z_MIN_REL_BODY=${LIDAR_Z_MIN_REL_BODY:-0.0}
export LIDAR_Z_MIN_REL_FLOOR=${LIDAR_Z_MIN_REL_FLOOR:-0.0}
LIDAR_MIN_RANGE=${LIDAR_MIN_RANGE:-0.9}
LIDAR_MAX_INTEG_DIST=${LIDAR_MAX_INTEG_DIST:-10.0}
CM_FREE_IF_KNOWN_FLOOR=${CM_FREE_IF_KNOWN_FLOOR:-false}
CM_H_MAX_K=${CM_H_MAX_K:-0}
FR_SEAL_KNOWN_FLOOR=${FR_SEAL_KNOWN_FLOOR:-false}
FR_SEAL_DEPTH=${FR_SEAL_DEPTH:-1.0}
FR_SEAL_V2=${FR_SEAL_V2:-false}
FR_SEAL_INTERIOR_R=${FR_SEAL_INTERIOR_R:-1.25}
FR_SEAL_RELIEF_MIN=${FR_SEAL_RELIEF_MIN:-0.15}
FR_SEAL_RISE_TOL=${FR_SEAL_RISE_TOL:-0.10}
FR_SEAL_RELIEF_R=${FR_SEAL_RELIEF_R:-2.00}

if [ "$MAP_LIDAR" = "1" ]; then
  # Isaac VLP-16: 1800 az x 16 beams, 30 deg VFOV -- matches the 28.8k-pt scan exactly.
  LIDAR_ARGS=(-p cloud_topic:="$LIDAR_CLOUD_TOPIC"
              -p na:=1800 -p ne:=16 -p vfov:=0.5236
              -p min_range:="$LIDAR_MIN_RANGE"
              -p lidar_max_integ_dist:="$LIDAR_MAX_INTEG_DIST"
              -p lidar_z_min_rel_body:="$LIDAR_Z_MIN_REL_BODY"
              -p lidar_z_min_rel_floor:="$LIDAR_Z_MIN_REL_FLOOR")
else
  LIDAR_ARGS=(-p cloud_topic:=/nolidar_disabled)
fi

CM_FLOOR_ZLO=${CM_FLOOR_ZLO:-0.30}
CM_FLOOR_ZHI=${CM_FLOOR_ZHI:-0.80}
CM_BODY_ZLO=${CM_BODY_ZLO:--0.38}
CM_BODY_ZHI=${CM_BODY_ZHI:-0.12}
OBSTACLE_THRESH=${OBSTACLE_THRESH:-0.10}
CM_H_MEDIAN_K=${CM_H_MEDIAN_K:-1}
CM_DESPECKLE=${CM_DESPECKLE:-6}
MAP_RES=${MAP_RES:-0.05}
COSTMAP_PERIOD=${COSTMAP_PERIOD:-2.0}

# ---- stale-map-stack sweep (multi-publisher lesson: /map must have EXACTLY one publisher) ----
for pid in $(ls /proc | grep -E "^[0-9]+$"); do
  [ "$pid" = "$$" ] && continue
  c=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null) || continue
  case "$c" in
    *spot_nvblox_mapping.launch.py*|*nvblox_live.py*|*nvblox_live_v2.py*|*rtabmap*|*rgbd_sync*|*static_transform_publisher*)
      kill -9 "$pid" 2>/dev/null && echo "[sweep] killed stale $pid: ${c:0:90}";;
  esac
done
sleep 1.0

# ---- 1. static identity map->odom (Isaac odom is ground truth; no SLAM in sim) ----------
setsid nohup ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 --qx 0 --qy 0 --qz 0 --qw 1 \
  --frame-id "$MAP_FRAME" --child-frame-id "$ODOM_FRAME" \
  --ros-args -p use_sim_time:=true \
  > "$L.statictf.log" 2>&1 &
TF_PID=$!
echo "statictf $TF_PID" >> "$PIDFILE"
echo "[run_map_sim] static map->odom pid=$TF_PID (log $L.statictf.log)"

# ---- 2. wait for TF map->base_link before nvblox ----------------------------------------
echo -n "[run_map_sim] waiting for TF $MAP_FRAME->$BASE_FRAME "
ok=""
for i in $(seq 1 20); do
  if timeout 3 ros2 run tf2_ros tf2_echo "$MAP_FRAME" "$BASE_FRAME" --ros-args -p use_sim_time:=true 2>/dev/null | grep -q Translation; then ok=1; break; fi
  echo -n "."
  sleep 2
done
echo
[ -z "$ok" ] && echo "[run_map_sim] WARNING: TF never appeared -- is the sim publishing /tf and /clock?"

# ---- 3. nvblox v2, CAMERAS-ONLY, floor-relative costmap band ----------------------------
setsid nohup bash /root/run_nvblox_live_robot_v2.sh \
  "${LIDAR_ARGS[@]}" \
  -p cm_free_if_known_floor:=${CM_FREE_IF_KNOWN_FLOOR} \
  -p cm_h_max_k:=${CM_H_MAX_K} \
  -p fr_seal_known_floor:=${FR_SEAL_KNOWN_FLOOR} \
  -p fr_seal_depth:=${FR_SEAL_DEPTH} \
  -p fr_seal_v2:=${FR_SEAL_V2} \
  -p fr_seal_interior_radius:=${FR_SEAL_INTERIOR_R} \
  -p fr_seal_relief_min:=${FR_SEAL_RELIEF_MIN} \
  -p fr_seal_rise_tol:=${FR_SEAL_RISE_TOL} \
  -p fr_seal_relief_radius:=${FR_SEAL_RELIEF_R} \
  -p target_frame:="$MAP_FRAME" \
  -p map_frame:="$MAP_FRAME" \
  -p map_res:="$MAP_RES" \
  -p costmap_period:="$COSTMAP_PERIOD" \
  -p esdf_period:=0.0 \
  -p cm_floor_relative:=true -p cm_floor_zlo:=${CM_FLOOR_ZLO} -p cm_floor_zhi:=${CM_FLOOR_ZHI} \
  -p cm_body_zlo:=${CM_BODY_ZLO} -p cm_body_zhi:=${CM_BODY_ZHI} \
  -p obstacle_thresh:=${OBSTACLE_THRESH} \
  -p cm_h_median_k:=${CM_H_MEDIAN_K} -p cm_despeckle_max_cluster:=${CM_DESPECKLE} \
  -p fr_base_frame:="$BASE_FRAME" \
  -p mesh_export_path:=/root/nvblox_mesh/isaac_current.ply \
  -p mesh_export_period:=15.0 \
  -p mesh_export_mode:=support_surface \
  > "$L.nvblox.log" 2>&1 &
NV_PID=$!
echo "nvblox $NV_PID" >> "$PIDFILE"
echo "[run_map_sim] nvblox pid=$NV_PID (log $L.nvblox.log)"
echo "[run_map_sim] crest flags: MAP_LIDAR=$MAP_LIDAR (z_split=$LIDAR_Z_MIN_REL_BODY) " \
     "CM_FREE_IF_KNOWN_FLOOR=$CM_FREE_IF_KNOWN_FLOOR CM_H_MAX_K=$CM_H_MAX_K " \
     "FR_SEAL_KNOWN_FLOOR=$FR_SEAL_KNOWN_FLOOR (depth=$FR_SEAL_DEPTH)"
echo "[run_map_sim] seal v2: FR_SEAL_V2=$FR_SEAL_V2 interior_r=$FR_SEAL_INTERIOR_R " \
     "relief_min=$FR_SEAL_RELIEF_MIN rise_tol=$FR_SEAL_RISE_TOL relief_r=$FR_SEAL_RELIEF_R"
if [ "$FR_SEAL_KNOWN_FLOOR" = "true" ] && [ "$FR_SEAL_V2" != "true" ]; then
  echo "[run_map_sim] WARNING: FR_SEAL_KNOWN_FLOOR=true with FR_SEAL_V2=false is the expsmall1" \
       "configuration -- the v1 depth-only rule seals the forward frontier ring and parks the robot."
fi
echo "[run_map_sim] UP. Verify: grep 'depth CAMERA fusion ON' $L.nvblox.log"
echo "[run_map_sim] pidfile=$PIDFILE"
