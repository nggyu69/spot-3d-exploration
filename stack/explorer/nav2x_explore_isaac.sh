#!/usr/bin/env bash
# nav2x_explore_isaac.sh -- S4 autonomous-exploration layer for the LIVE Isaac dune stack.
#
# Starts ONLY the explorer layer.  It does not touch the sim, the s2dune2 mapper, or the
# navFINAL nav chain; those must already be up (plan sec 10.9).
#
#     nvblox_explorer.py  --(/nav2x/explorer_way_point)-->  nav2x_explore_gate.py
#                         --(/way_point)-->  nav2x_goal_relay2.py (already running)
#
# nvblox_explorer.py is PROTECTED: it is configured here by ROS PARAMETERS ONLY.
# The WGF gates and wgf_validate.py are untouched -- wgf_validate is the acceptance
# instrument and is started here (VALIDATE=1) against the explorer's own goal stream.
#
# DUNE-WORLD PARAMETER RATIONALE (deviations from the nav2x7 / demo10 webots invocation
# in nav2x_spot3.sh are marked DEVIATION; everything else is that invocation verbatim):
#
#   proj_guard_min_unknown 6 -> 0   DEVIATION.  The "6" was tuned for a real room whose
#       explored floor is riddled with single-cell occlusion pockets, so a projection
#       had to prove real unknown mass.  dune_world is open ground mapped by 3 m depth
#       cameras: the frontier is a thin, clean shell at the sensor horizon, so a landing
#       column capped 2 m inward routinely carries <6 frontier voxels and the cluster
#       would be skipped every cycle.  0 keeps the guard that matters (reject a landing
#       tile with NO unknown at all / already visit-marked) without demanding mass an
#       open-terrain horizon cannot supply.
#   min_hold_s 8.0 -> 10.0          DEVIATION.  The stage-1d policy needs ~6 s to
#       initiate a gait from rest and then walks at 0.18-0.22 m/s (plan 10.6), so a 5 m
#       goal is a ~30 s commitment.  An 8 s hold barely outlasts gait initiation.
#   air_cull floor / 0.9            KEPT.  Inert-but-safe here: dune relief is
#       0.12-0.36 m (dune_world.py DUNE_H_MIN/MAX), far below the 0.9 m absolute band,
#       so no ground frontier is ever culled, while true air voxels above a crest still
#       are.  Column mode would be the wrong choice only on tall furniture, which this
#       world has none of.
#   step_max (0.15, default)        KEPT and checked: dune_world caps local slope at
#       MAX_SLOPE_DEG 18 deg = 0.325 m/m, i.e. 0.033 m across one 0.10 m WGF cell --
#       4.5x margin, so the geodesic flood crosses dunes rather than treating them as
#       cliffs.  This is why no WGF gate needed relaxing for this terrain.
#   stuck_timeout (25, default)     KEPT and now load-bearing: with the FAILED latch
#       held by nav2x_explore_gate.py, the explorer's blacklist is the ONLY give-up.
#
# Env: PREFIX RUN_CAP_MIN VALIDATE VALIDATE_DURATION EXPLORER_EXTRA MIN_HOLD_S
#      LOG_DIR STRATEGY
set -eo pipefail
source /opt/ros/humble/setup.bash
source /root/spot_ws/install/setup.bash 2>/dev/null || true
set -u

export ROS_DOMAIN_ID=0
export FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml

PREFIX="${PREFIX:-expdune1}"
LOG_DIR="${LOG_DIR:-/root/nav2x_logs}"
L="$LOG_DIR/$PREFIX"
PIDFILE="$LOG_DIR/${PREFIX}_spot_pids.txt"
mkdir -p "$LOG_DIR"

# ---- refuse to start on top of an existing explorer layer (no blind pattern kills) ----
STALE=0
for pat in nvblox_explorer.py nav2x_explore_gate.py wgf_validate.py nav2x_explore_metrics.py; do
  hits=$(ls -1 /proc 2>/dev/null | grep -E '^[0-9]+$' | while read -r p; do
    c=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null || true)
    case "$c" in *"$pat"*) echo "$p $c" ;; esac
  done)
  if [ -n "$hits" ]; then
    echo "[explore] STALE $pat already running:"; echo "$hits"; STALE=1
  fi
done
if [ "$STALE" = 1 ]; then
  echo "[explore] REFUSING to start a second explorer layer (multi-publisher leak, plan 9.9)."
  echo "[explore] stop it first:  bash /root/nav2x_explore_stop.sh <its-prefix>"
  exit 3
fi

: > "$PIDFILE"
start(){ # start <name> <cmd...>
  local name="$1"; shift
  setsid nohup "$@" >"$L.$name.log" 2>&1 &
  local pid=$!
  echo "$name $pid" >> "$PIDFILE"
  echo "[explore] $name pid=$pid -> $L.$name.log"
}

# ---- 1. the gate first, so no explorer goal is ever missed ----
start explore_gate python3 -u /root/nav2x_explore_gate.py --ros-args \
  -p use_sim_time:=true \
  -p in_topic:=/nav2x/explorer_way_point \
  -p out_topic:=/way_point \
  -p status_topic:=/nav2x/goal_status \
  -p same_eps:=0.15 \
  -p retry_after:="${GATE_RETRY_AFTER:-0.0}"
sleep 2

# ---- 2. passive episode recorder (subscribe-only; publishes nothing) ----
if [ "${METRICS:-1}" = 1 ]; then
  start metrics python3 -u /root/nav2x_explore_metrics.py --ros-args -p use_sim_time:=true -- \
    --out "$LOG_DIR/${PREFIX}_metrics.jsonl" --period "${METRICS_PERIOD:-30}"
  sleep 1
fi

# ---- 3. wgf_validate: independent acceptance instrument on the explorer's own stream ----
if [ "${VALIDATE:-1}" = 1 ]; then
  start wgfval python3 -u /root/wgf_validate.py --ros-args -p use_sim_time:=true -- \
    --base_frame base_link --world_frame map \
    --waypoint_topic /nav2x/explorer_way_point \
    --goal_candidates_topic /nvblox_explorer/goal_candidates \
    --robot_snap_max 4.0 \
    --duration "${VALIDATE_DURATION:-0}" \
    --out "$LOG_DIR/${PREFIX}_wgf_report.json"
  sleep 1
fi

# ---- 4. the explorer (PROTECTED file, parameters only) ----
start explorer python3 -u "${EXPLORER_PY:-/root/nvblox_explorer.py}" --ros-args \
  -p use_sim_time:=true \
  -p strategy:="${STRATEGY:-count_gain}" \
  -p world_frame:=map \
  -p base_frame:=base_link \
  -p waypoint_topic:=/nav2x/explorer_way_point \
  -p robot_snap_max:=4.0 \
  -p air_cull:=true \
  -p air_cull_mode:=floor \
  -p air_cull_z_rel:=0.9 \
  -p proj_guard:=true \
  -p proj_guard_min_unknown:="${PROJ_GUARD_MIN_UNKNOWN:-0}" \
  -p min_hold_s:="${MIN_HOLD_S:-10.0}" \
  -p max_proj_dist:=2.0 \
  -p proj_disk_r:=0.35 \
  -p proj_disk_min:=8 \
  -p gain_disk_r:=1.2 \
  ${EXPLORER_EXTRA:-}

# ---- 5. optional wall-clock run cap (sim runs ~0.4-0.6x wall; size accordingly) ----
if [ -n "${RUN_CAP_MIN:-}" ]; then
  setsid nohup bash -c "sleep $((RUN_CAP_MIN*60)); echo '[watchdog] RUN_CAP_MIN=$RUN_CAP_MIN reached'; LOG_DIR='$LOG_DIR' bash /root/nav2x_explore_stop.sh '$PREFIX'" \
    >"$L.watchdog.log" 2>&1 &
  echo "watchdog $!" > "$LOG_DIR/${PREFIX}_watchdog.pid"
  echo "[explore] run-cap watchdog armed (pid $!): auto-stop after ${RUN_CAP_MIN} wall min"
fi

sleep 3
echo "[explore] UP. prefix=$PREFIX pidfile=$PIDFILE"
cat "$PIDFILE"
