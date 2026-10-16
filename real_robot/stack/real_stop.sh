#!/usr/bin/env bash
# Stop the CMU-real nav chain + explorer by EXACT PID (from the pidfiles the launchers
# write). NEVER uses pkill/pattern matching — it must not touch the running driver,
# rtabmap, or nvblox_live. First thing it does is publish a single zero /spot/cmd_vel.
#
# Usage: bash /root/real_stop.sh [PREFIX]   (PREFIX default: real1)
set -uo pipefail
PREFIX=${1:-real1}
LOG_DIR=${LOG_DIR:-/root/wgf_logs}

# Best-effort explicit halt before killing the safety node.
( source /opt/ros/humble/setup.bash 2>/dev/null
  export ROS_DOMAIN_ID=0 FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_largemsg.xml
  timeout 3 ros2 topic pub --once /spot/cmd_vel geometry_msgs/msg/Twist \
    '{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}' >/dev/null 2>&1 ) || true

stop_file() {
  local f="$1"
  [ -f "$f" ] || { echo "no pidfile $f"; return; }
  # SIGINT first (clean rclpy shutdown -> nav_safety.stop() flushes zeros), then SIGTERM.
  while read -r name pid; do
    [ -n "${pid:-}" ] || continue
    kill -INT "$pid" 2>/dev/null && echo "INT  $name $pid" || echo "gone $name $pid"
  done < "$f"
  sleep 2
  while read -r name pid; do
    [ -n "${pid:-}" ] || continue
    kill -TERM "$pid" 2>/dev/null && echo "TERM $name $pid" || true
  done < "$f"
}

stop_file "$LOG_DIR/${PREFIX}_cmu_pids.txt"
stop_file "$LOG_DIR/${PREFIX}_explorer_pids.txt"
echo "real_stop done for prefix=$PREFIX"
