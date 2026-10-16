#!/bin/bash
# coreio_record.sh NAME [SECONDS] — record /velodyne_points FULLY on the Spot CORE I/O (no WiFi).
#
# Runs INSIDE the arm64 ros:humble+velodyne container, started with:
#   docker run -it --rm --network host --cap-add NET_RAW -v <coreio-bag-dir>:/bags coreio_velorec \
#       /opt/coreio/coreio_record.sh myrun 120
#
# Pipeline, all on the CORE I/O at the SOURCE rate (~749 pkt/s, ~10 Hz):
#   AF_PACKET passive tap of BD-owned UDP 2368  ->  re-inject 127.0.0.1:2370
#   ->  composed velodyne driver  ->  /velodyne_points  ->  ros2 bag record -> /bags/NAME
# The tap NEVER binds 2368, so BD's velodyne_service / GraphNav are untouched.
set -e
NAME="${1:?usage: coreio_record.sh NAME [SECONDS]}"
DUR="${2:-0}"
source /opt/ros/humble/setup.bash
OUT=/bags/${NAME}
[ -e "$OUT" ] && { echo "ERROR: $OUT already exists (pick another NAME or remove it)"; exit 1; }

cleanup() { kill "${LAUNCH:-0}" "${TAP:-0}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

echo ">> [1/3] passive AF_PACKET tap of UDP 2368 -> re-inject 127.0.0.1:2370 (does NOT bind 2368)"
python3 /opt/coreio/coreio_velodyne_forward.py --udp 127.0.0.1:2370 &
TAP=$!
sleep 2

echo ">> [2/3] velodyne composed driver on :2370 -> /velodyne_points"
ros2 launch /opt/coreio/velodyne_record.launch.py >/tmp/velo_launch.log 2>&1 &
LAUNCH=$!
sleep 4
ros2 topic list 2>/dev/null | grep -q /velodyne_points || { echo "WARN: /velodyne_points not up yet (see /tmp/velo_launch.log)"; }

echo ">> [3/3] recording to $OUT  (source rate, on the Spot).  $( [ "$DUR" != 0 ] && echo "stops after ${DUR}s" || echo "Ctrl-C to stop")"
if [ "$DUR" != "0" ]; then
  timeout "$DUR" ros2 bag record -o "$OUT" /velodyne_points || true
else
  ros2 bag record -o "$OUT" /velodyne_points
fi
echo ">> done. bag at $OUT  ( ros2 bag info $OUT )"
