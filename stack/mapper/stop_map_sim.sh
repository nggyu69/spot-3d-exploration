#!/usr/bin/env bash
# stop_map_sim.sh <PREFIX> -- tear down what run_map_sim.sh started, by exact recorded PID.
# Never pattern-kills: PIDs come from the launcher's pidfile and are cmdline-verified first.
PREFIX=${1:-${PREFIX:-s2map1}}
LOG_DIR=${LOG_DIR:-/root/nav2x_logs}
PIDFILE=$LOG_DIR/${PREFIX}_map_pids.txt
[ -f "$PIDFILE" ] || { echo "[stop_map_sim] no pidfile $PIDFILE"; exit 1; }
while read -r name pid; do
  [ -n "$pid" ] || continue
  [ -d "/proc/$pid" ] || { echo "[stop_map_sim] $name $pid already gone"; continue; }
  c=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null)
  echo "[stop_map_sim] TERM $name $pid: ${c:0:80}"
  kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
done < "$PIDFILE"
sleep 3
while read -r name pid; do
  [ -n "$pid" ] && [ -d "/proc/$pid" ] && { kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null; echo "[stop_map_sim] KILL $name $pid"; }
done < "$PIDFILE"
echo "[stop_map_sim] done ($PREFIX)"
