#!/usr/bin/env bash
# stop_map_real.sh <PREFIX> -- stop the mapping+nvblox stack started by run_map_real.sh.
# Kills the recorded session groups (exact PIDs, cmdline-verified), then sweeps any
# survivors of the mapping family (the multi-publisher lesson: never trust one kill path).
set -u
PREFIX=${1:-map1}
PIDFILE=/root/nav2x_logs/${PREFIX}_map_pids.txt
if [ -f "$PIDFILE" ]; then
  while read -r name pid; do
    c=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null) || { echo "[stop_map] $name $pid already gone"; continue; }
    case "$c" in
      *launch*|*nvblox*|*bash*)
        kill -TERM -- -"$pid" 2>/dev/null && echo "[stop_map] TERM group $name $pid";;
      *) echo "[stop_map] REFUSE $pid: cmdline mismatch [$c]";;
    esac
  done < "$PIDFILE"
  sleep 3
  while read -r name pid; do kill -KILL -- -"$pid" 2>/dev/null; done < "$PIDFILE"
fi
sleep 1
for pid in $(ls /proc | grep -E "^[0-9]+$"); do
  c=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null) || continue
  case "$c" in
    *spot_nvblox_mapping.launch.py*|*nvblox_live.py*|*rtabmap*|*rgbd_sync*|*velodyne_driver*|*velodyne_transform*)
      kill -9 "$pid" 2>/dev/null && echo "[stop_map] swept survivor $pid: ${c:0:80}";;
  esac
done
echo "[stop_map] done. Audit:"
ps aux | grep -E "nvblox|rtabmap|velodyne" | grep -v -E "grep|defunct" || echo "  clean."
