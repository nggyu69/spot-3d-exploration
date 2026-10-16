#!/usr/bin/env bash
# nav2x_stop.sh <prefix> -- stop exactly the processes started for one nav2x run in THIS container.
# Reads $LOG_DIR/<prefix>_{spot,sim}_pids.txt ("name pid"). Each pid is a setsid session leader
# (pid==pgid). Verifies the live cmdline matches the expected name, then TERMs the whole process
# group. REFUSES any pid whose cmdline does not match (never a blind pattern kill). KILLs survivors.
set -u
PREFIX="${1:-}"
LOG_DIR="${LOG_DIR:-/root/nav2x_logs}"
[ -n "$PREFIX" ] || { echo "usage: nav2x_stop.sh <prefix>"; exit 2; }

expect_for(){
  case "$1" in
    webots)            echo "run_maze_sim.sh|spot_launch.py|webots|xvfb" ;;
    rtabmap)           echo "run_rtabmap_webots.sh|rtabmap" ;;
    nvblox)            echo "run_nvblox_live.sh|nvblox_live.py" ;;
    explorer)          echo "nvblox_explorer" ;;
    nav_safety)        echo "nav_safety.py" ;;
    controller_server) echo "controller_server" ;;
    lifecycle)         echo "lifecycle_manager" ;;
    goal_relay|nav2x_goal_relay2) echo "ab_goal_relay.py|nav2x_goal_relay2.py" ;;
    forensics)         echo "nav2x_stop_forensics.py" ;;
    ledger)            echo "nav2x_goal_ledger.py" ;;
    airfog)            echo "nav2x_airfog.py" ;;
    wgfval)            echo "wgf_validate.py" ;;
    click)             echo "nav2x_click_goal.py" ;;
    rviz)              echo "rviz2" ;;
    # --- names used by nav2x_isaac.sh. Without these entries expect_for returned
    # __NOMATCH__ and the stop REFUSED them, so odom_shim / p2l_scan / cap_floor /
    # gait_bias / click_goal survived every "stop" and were only ever cleaned up by the
    # next launch's sweep -- exactly the multi-publisher leak class that 9.9 records.
    click_goal)        echo "nav2x_click_goal.py" ;;
    odom_shim)         echo "odom_vel_shim.py" ;;
    p2l_scan)          echo "pointcloud_to_laserscan_node" ;;
    cap_floor)         echo "nav2r_cap_floor.py" ;;
    gait_bias)         echo "cmd_gait_bias.py" ;;
    stall_escape)      echo "nav2x_stall_escape.py" ;;
    *)                 echo "__NOMATCH__" ;;
  esac
}

KILLED=""
for PIDFILE in "$LOG_DIR/${PREFIX}_spot_pids.txt" "$LOG_DIR/${PREFIX}_sim_pids.txt" "$LOG_DIR/${PREFIX}_relay_pids.txt"; do
  [ -r "$PIDFILE" ] || continue
  echo "[nav2x_stop] $PIDFILE"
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
    echo "[nav2x_stop] KILL survivor pid=$pid"
    kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  fi
done
echo "[nav2x_stop] done for $PREFIX"
