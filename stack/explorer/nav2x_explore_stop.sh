#!/usr/bin/env bash
# nav2x_explore_stop.sh <prefix> -- stop exactly the explorer layer started by
# nav2x_explore_isaac.sh, by EXACT recorded PID with a cmdline check.  Never a blind
# pattern kill (plan 9.9 / the pkill -f self-kill trap).  Leaves the sim, the mapper and
# the nav chain alone.
#
# Deliberately a separate file from nav2x_stop.sh: that script's md5 and expect_for table
# are part of the sec 10.1 nav close-out record and are not extended here.
#
# wgf_validate.py writes its JSON report on SIGINT/SIGTERM, so it is TERMed (not KILLed)
# and given time to flush before anything else is escalated.
set -u
PREFIX="${1:-}"
LOG_DIR="${LOG_DIR:-/root/nav2x_logs}"
[ -n "$PREFIX" ] || { echo "usage: nav2x_explore_stop.sh <prefix>"; exit 2; }
PIDFILE="$LOG_DIR/${PREFIX}_spot_pids.txt"
[ -r "$PIDFILE" ] || { echo "[explore_stop] no pidfile $PIDFILE"; exit 2; }

expect_for(){
  case "$1" in
    explorer)     echo "nvblox_explorer" ;;
    explore_gate) echo "nav2x_explore_gate.py" ;;
    wgfval)       echo "wgf_validate.py" ;;
    metrics)      echo "nav2x_explore_metrics.py" ;;
    *)            echo "__NOMATCH__" ;;
  esac
}
# wgf_validate.py and the metrics recorder write their reports from a `finally` reached
# by KeyboardInterrupt, so they get SIGINT; a plain SIGTERM would kill them before the
# JSON is flushed.
signal_for(){ case "$1" in wgfval|metrics) echo INT ;; *) echo TERM ;; esac; }

# Order matters: explorer first (stop producing goals), then the report writers (flush),
# then the gate (last /way_point hop before the relay).
ORDER="explorer wgfval metrics explore_gate"
KILLED=""
for want in $ORDER; do
  while read -r name pid; do
    [ "$name" = "$want" ] || continue
    case "$pid" in ''|*[!0-9]*) continue ;; esac
    [ -d "/proc/$pid" ] || { echo "  gone $name pid=$pid"; continue; }
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
    pat=$(expect_for "$name")
    sig=$(signal_for "$name")
    if [ -n "$cmd" ] && echo "$cmd" | grep -qE "$pat"; then
      echo "  $sig group $name pid=$pid"
      kill -"$sig" "-$pid" 2>/dev/null || kill -"$sig" "$pid" 2>/dev/null || true
      KILLED="$KILLED $pid"
      case "$name" in wgfval|metrics) sleep 4 ;; esac   # let the JSON reports flush
    else
      echo "  REFUSE $name pid=$pid: cmdline mismatch [$pat]: $cmd" >&2
    fi
  done < "$PIDFILE"
done

for _ in $(seq 1 60); do
  alive=0; for pid in $KILLED; do [ -d "/proc/$pid" ] && alive=1; done
  [ "$alive" = 0 ] && break; sleep 0.25
done
for pid in $KILLED; do
  if [ -d "/proc/$pid" ]; then
    echo "[explore_stop] KILL survivor pid=$pid"
    kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  fi
done

if [ -r "$LOG_DIR/${PREFIX}_watchdog.pid" ]; then
  wpid=$(awk '{print $2}' "$LOG_DIR/${PREFIX}_watchdog.pid")
  case "$wpid" in ''|*[!0-9]*) : ;; *) [ -d "/proc/$wpid" ] && { echo "  TERM watchdog pid=$wpid"; kill -TERM "-$wpid" 2>/dev/null || true; } ;; esac
fi

echo "[explore_stop] done for $PREFIX"
echo "[explore_stop] remaining explorer-layer processes (expect none):"
ls -1 /proc 2>/dev/null | grep -E '^[0-9]+$' | while read -r p; do
  c=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null || true)
  case "$c" in *nvblox_explorer*|*nav2x_explore_metrics*|*nav2x_explore_gate*|*wgf_validate*) echo "  STILL UP $p $c" ;; esac
done
