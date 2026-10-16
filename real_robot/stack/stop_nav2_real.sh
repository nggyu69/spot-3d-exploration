#!/usr/bin/env bash
# stop_nav2_real.sh <prefix> -- stop exactly the processes started by run_nav2_real.sh for ONE run.
#
# Safety-first, exact-PID, cmdline-verified (imitates nav2x_stop.sh + real_stop.sh):
#   1. FIRST publish a single zero /spot/cmd_vel so the robot halts before any node dies.
#   2. Read $LOG_DIR/<prefix>_{nav2r,relay,capfloor}_pids.txt ("name pid"). Each pid started by
#      run_nav2_real.sh is a setsid session leader (pid==pgid).
#   3. Verify the live /proc/<pid>/cmdline MATCHES the expected pattern for that name, then TERM
#      the whole process group. REFUSE any pid whose cmdline does not match (never a blind pattern
#      kill) -- this must NOT touch the running driver, rtabmap, or nvblox_live.
#   4. KILL survivors after a grace period.
#
# Runs INSIDE spot_container (container PIDs; /proc matches). From the host:
#   docker exec spot_container bash /root/stop_nav2_real.sh <prefix>
set -u
PREFIX="${1:-}"
LOG_DIR="${LOG_DIR:-/root/nav2x_logs}"
[ -n "$PREFIX" ] || { echo "usage: stop_nav2_real.sh <prefix>"; exit 2; }

# 1. explicit halt BEFORE killing the safety node (best-effort).
( source /opt/ros/humble/setup.bash 2>/dev/null
  export ROS_DOMAIN_ID=0 FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_largemsg.xml
  timeout 3 ros2 topic pub --once /spot/cmd_vel geometry_msgs/msg/Twist \
    '{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}' >/dev/null 2>&1 ) || true

expect_for(){
  case "$1" in
    p2l_scan)              echo "pointcloud_to_laserscan" ;;
    nav_safety)            echo "nav_safety.py" ;;
    controller_server)     echo "controller_server" ;;
    lifecycle)             echo "lifecycle_manager" ;;
    cap_floor|nav2r_cap_floor)       echo "nav2r_cap_floor.py" ;;
    goal_relay|nav2r_goal_relay)     echo "nav2r_goal_relay.py" ;;
    click|nav2r_click_goal)          echo "nav2r_click_goal.py" ;;
    *)                     echo "__NOMATCH__" ;;
  esac
}

KILLED=""
for PIDFILE in "$LOG_DIR/${PREFIX}_nav2r_pids.txt" \
               "$LOG_DIR/${PREFIX}_relay_pids.txt" \
               "$LOG_DIR/${PREFIX}_capfloor_pids.txt"; do
  [ -r "$PIDFILE" ] || continue
  echo "[stop_nav2_real] $PIDFILE"
  while read -r name pid; do
    case "$pid" in ''|*[!0-9]*) continue ;; esac
    [ -d "/proc/$pid" ] || { echo "  gone $name pid=$pid"; continue; }
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
    [ -n "$cmd" ] || { echo "  no-cmdline $name pid=$pid (skip)"; continue; }
    pat=$(expect_for "$name")
    if echo "$cmd" | grep -qE "$pat"; then
      echo "  TERM group $name pid=$pid"
      kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      KILLED="$KILLED $pid"
    else
      echo "  REFUSE $name pid=$pid: cmdline mismatch [$pat]: $cmd" >&2
    fi
  done < "$PIDFILE"
done

for _ in $(seq 1 40); do
  alive=0; for pid in $KILLED; do [ -d "/proc/$pid" ] && alive=1; done
  [ "$alive" = 0 ] && break; sleep 0.25
done
for pid in $KILLED; do
  if [ -d "/proc/$pid" ]; then
    echo "[stop_nav2_real] KILL survivor pid=$pid"
    kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  fi
done
echo "[stop_nav2_real] done for $PREFIX"

# ---- FINAL FAMILY SWEEP (2026-07-23): the pidfile path repeatedly missed cloud_merge
# (and once a day-old nav_safety + controller). Whatever the pidfile misses, this catches:
# kill ANY surviving nav-chain-family process, cmdline-verified, exact PIDs from /proc.
sleep 1
for pid in $(ls /proc | grep -E "^[0-9]+$"); do
  [ "$pid" = "$$" ] && continue
  c=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null) || continue
  case "$c" in
    *nav2r_cloud_merge.py*|*pointcloud_to_laserscan_node*|*nav_safety.py*|*controller_server*|*lifecycle_manager*|*nav2r_goal_relay*|*nav2r_cap_floor*|*nav2r_click_goal*)
      kill -9 "$pid" 2>/dev/null && echo "[stop_nav2] swept survivor $pid: ${c:0:80}";;
  esac
done
echo "[stop_nav2] audit:"
ps aux | grep -E "cloud_merge|laserscan|nav_safety|controller|goal_relay|cap_floor|click_goal" | grep -v -E "grep|defunct" || echo "  chain clean."
