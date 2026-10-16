#!/usr/bin/env bash
# run_isaac_stack_v6.sh -- launch the Isaac Sim 6.1 Spot sim driver (spot_lidar_ros2_v6.py)
# detached, in its own throwaway container. 6.1 counterpart of run_isaac_stack.sh (which
# stays the 5.1 launcher and is untouched).
#
#   ./run_isaac_stack_v6.sh              # launch (stage-1d policy, ramp_world, GUI on :1)
#   ./run_isaac_stack_v6.sh stop         # stop + remove the sim container
#   ./run_isaac_stack_v6.sh status       # show the sim container + latest log tail
#
# Everything is env-overridable, same knobs as the 5.1 launcher, e.g.
#   SPOT_ENV_USD=/isaac-sim/dune_world.usd SPOT_HEADLESS=1 ./run_isaac_stack_v6.sh
#
# REPO COPY: the original hard-coded the author's host paths. Here every host path is
# derived from the repo checkout or the environment:
#   REPO_ROOT        repo root (default: parent of this script's folder)
#   ASSETS_DIR       worlds/policies/lidar/fastdds files  (default: $REPO_ROOT/isaac_sim/assets)
#   ISAAC_CACHE_DIR  persistent Isaac shader/kit caches   (default: ~/.cache/spot-3d-exploration/isaac-sim-6)
#   LOG_DIR          sim logs + pid file                  (default: $REPO_ROOT/logs/isaac)
# Missing cache/log directories are created on first launch (the original exited instead).
#
# NOTES
#  * Unlike 5.1 (long-lived container, driver docker-cp'd in), each launch is a fresh
#    `docker run --rm` of nvcr.io/nvidia/isaac-sim:6.1.0. The driver files are bind-mounted
#    read-only from this folder, so the host copy IS what runs (SYNC_DRIVER is accepted for
#    compatibility and has nothing to do). Shader/kit caches persist under $ISAAC_CACHE_DIR.
#  * Every file in $ASSETS_DIR is bind-mounted read-only at /isaac-sim/<name>, so the 5.1
#    paths (/isaac-sim/policy_stage1d.pt, /isaac-sim/ramp_world.usd, /isaac-sim/dune_world.usd,
#    /isaac-sim/fastdds_udp_only.xml, /isaac-sim/Velodyne_VLP16.usd, ...) keep working.
#  * The image is rootless (UID 1234): cache and log dirs must be world-writable.
#  * ROS: 6.1's python.sh only adds the bundled ROS libs when ROS_DISTRO is unset, and then
#    picks jazzy on this Ubuntu 24.04 image. The stack is Humble, so ROS_DISTRO=humble and the
#    humble lib dir (moved from isaacsim.ros2.bridge to isaacsim.ros2.core in 6.x) are set here.
#  * FASTRTPS_DEFAULT_PROFILES_FILE must be the UDP-only profile on EVERY participant -- the
#    container has a private /dev/shm, so shared-memory transport silently drops all traffic
#    cross-container, including /clock.

set -euo pipefail

ISAAC_CONTAINER="${ISAAC_CONTAINER:-isaac6_stack}"
ISAAC_IMAGE="${ISAAC_IMAGE:-nvcr.io/nvidia/isaac-sim:6.1.0}"
SRC_DIR="${SRC_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_ROOT="${REPO_ROOT:-$(cd "$SRC_DIR/.." && pwd)}"
ISAAC_CACHE_DIR="${ISAAC_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/spot-3d-exploration/isaac-sim-6}"
ASSETS_DIR="${ASSETS_DIR:-$REPO_ROOT/isaac_sim/assets}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/logs/isaac}"
DRIVER="${DRIVER:-spot_lidar_ros2_v6.py}"
DRIVER_DEPS=(spot_policy_v51.py)

# --- sim configuration (all overridable from the environment) ---------------------------
SPOT_POLICY_PT="${SPOT_POLICY_PT:-/isaac-sim/policy_stage1d.pt}"
SPOT_ENV_USD="${SPOT_ENV_USD:-/isaac-sim/ramp_world.usd}"
SPOT_HEADLESS="${SPOT_HEADLESS:-0}"
SPOT_LIDAR_CONFIG="${SPOT_LIDAR_CONFIG:-Velodyne_VLP16}"
DISPLAY_VAL="${DISPLAY:-:1}"
ROS_DOMAIN_ID_VAL="${ROS_DOMAIN_ID:-0}"
RMW_VAL="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
FASTDDS_XML="${FASTDDS_XML:-/isaac-sim/fastdds_udp_only.xml}"
BRIDGE_LIB="/isaac-sim/exts/isaacsim.ros2.core/humble/lib"
SYNC_DRIVER="${SYNC_DRIVER:-1}"

# Depth-camera knobs (S1). Empty/unset values fall through to the driver's own defaults.
SPOT_DEPTH_CAMS="${SPOT_DEPTH_CAMS:-1}"
SPOT_DEPTH_RES="${SPOT_DEPTH_RES:-}"
SPOT_DEPTH_SKIP="${SPOT_DEPTH_SKIP:-}"
SPOT_DEPTH_HFOV="${SPOT_DEPTH_HFOV:-}"
SPOT_DEPTH_NS="${SPOT_DEPTH_NS:-}"

TS="$(date +%Y%m%d_%H%M%S)"
LOG_NAME="${LOG_NAME:-spot_stack_${TS}.log}"
PID_FILE="$LOG_DIR/${ISAAC_CONTAINER}.pid"

ACTION="${1:-run}"

container_running() {
  [ "$(docker inspect -f '{{.State.Running}}' "$ISAAC_CONTAINER" 2>/dev/null || true)" = "true" ]
}

case "$ACTION" in
  status)
    echo "== sim container $ISAAC_CONTAINER =="
    docker ps -a --filter "name=^${ISAAC_CONTAINER}\$" --format '{{.Names}}  {{.Status}}  {{.Image}}' || true
    [ -f "$PID_FILE" ] && { echo "== pid file $PID_FILE =="; cat "$PID_FILE"; }
    echo "== latest log =="
    latest="$(ls -t "$LOG_DIR"/spot_stack_*.log 2>/dev/null | head -1 || true)"
    [ -n "$latest" ] && { echo "$latest"; tail -25 "$latest"; }
    exit 0
    ;;
  stop)
    if docker inspect "$ISAAC_CONTAINER" >/dev/null 2>&1; then
      echo ">> stopping $ISAAC_CONTAINER"
      docker stop -t 20 "$ISAAC_CONTAINER" >/dev/null || true
      docker rm -f "$ISAAC_CONTAINER" >/dev/null 2>&1 || true
    else
      echo ">> $ISAAC_CONTAINER not running"
    fi
    rm -f "$PID_FILE"
    echo ">> stopped"
    exit 0
    ;;
  run) ;;
  *) echo "usage: $0 [run|stop|status]" >&2; exit 2 ;;
esac

# --- launch -----------------------------------------------------------------------------

if docker inspect "$ISAAC_CONTAINER" >/dev/null 2>&1; then
  echo ">> removing previous $ISAAC_CONTAINER"
  docker stop -t 20 "$ISAAC_CONTAINER" >/dev/null 2>&1 || true
  docker rm -f "$ISAAC_CONTAINER" >/dev/null 2>&1 || true
fi

mkdir -p "$LOG_DIR"
chmod 777 "$LOG_DIR" 2>/dev/null || true
# The image runs as UID 1234, so the cache dirs must be world-writable.
for d in cache/main cache/ov cache/glcache cache/pip cache/computecache cache/kit logs; do
  mkdir -p "$ISAAC_CACHE_DIR/$d"
  chmod 777 "$ISAAC_CACHE_DIR/$d" 2>/dev/null || true
done
[ -d "$ASSETS_DIR" ] || { echo "missing assets dir $ASSETS_DIR" >&2; exit 1; }

MOUNTS=(
  -v "$ISAAC_CACHE_DIR/cache/main:/isaac-sim/.cache:rw"
  -v "$ISAAC_CACHE_DIR/cache/ov:/isaac-sim/.cache/ov:rw"
  -v "$ISAAC_CACHE_DIR/cache/glcache:/isaac-sim/.cache/nvidia/GLCache:rw"
  -v "$ISAAC_CACHE_DIR/cache/pip:/isaac-sim/.cache/pip:rw"
  -v "$ISAAC_CACHE_DIR/cache/computecache:/isaac-sim/.nv/ComputeCache:rw"
  -v "$ISAAC_CACHE_DIR/cache/kit:/isaac-sim/kit/cache:rw"
  -v "$ISAAC_CACHE_DIR/logs:/isaac-sim/.nvidia-omniverse/logs:rw"
  -v "$LOG_DIR:/isaac-sim/stack_logs:rw"
  -v /tmp/.X11-unix:/tmp/.X11-unix
)
for f in "$ASSETS_DIR"/*; do
  [ -f "$f" ] && MOUNTS+=(-v "$f:/isaac-sim/$(basename "$f"):ro")
done
for f in "$DRIVER" "${DRIVER_DEPS[@]}"; do
  MOUNTS+=(-v "$SRC_DIR/$f:/isaac-sim/$f:ro")
done

echo ">> launching sim (Isaac Sim 6.1, container $ISAAC_CONTAINER)"
echo "   driver   : $SRC_DIR/$DRIVER  md5 $(md5sum "$SRC_DIR/$DRIVER" | awk '{print $1}')"
echo "   policy   : $SPOT_POLICY_PT"
echo "   world    : $SPOT_ENV_USD"
echo "   headless : $SPOT_HEADLESS   display: $DISPLAY_VAL"
echo "   lidar    : $SPOT_LIDAR_CONFIG"
echo "   depthcams: $SPOT_DEPTH_CAMS  res=${SPOT_DEPTH_RES:-<default>} skip=${SPOT_DEPTH_SKIP:-<default>}"
echo "   log      : $LOG_DIR/$LOG_NAME"

CID="$(docker run -d --rm --init --name "$ISAAC_CONTAINER" \
  --gpus all --network=host --entrypoint bash \
  "${MOUNTS[@]}" \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -e DISPLAY="$DISPLAY_VAL" \
  -e ROS_DISTRO=humble \
  -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID_VAL" \
  -e RMW_IMPLEMENTATION="$RMW_VAL" \
  -e FASTRTPS_DEFAULT_PROFILES_FILE="$FASTDDS_XML" \
  -e LD_LIBRARY_PATH="$BRIDGE_LIB" \
  -e SPOT_POLICY_PT="$SPOT_POLICY_PT" \
  -e SPOT_ENV_USD="$SPOT_ENV_USD" \
  -e SPOT_HEADLESS="$SPOT_HEADLESS" \
  -e SPOT_LIDAR_CONFIG="$SPOT_LIDAR_CONFIG" \
  -e SPOT_DEPTH_CAMS="$SPOT_DEPTH_CAMS" \
  -e SPOT_DEPTH_RES="$SPOT_DEPTH_RES" \
  -e SPOT_DEPTH_SKIP="$SPOT_DEPTH_SKIP" \
  -e SPOT_DEPTH_HFOV="$SPOT_DEPTH_HFOV" \
  -e SPOT_DEPTH_NS="$SPOT_DEPTH_NS" \
  -e SPOT_SPAWN_XYZ="${SPOT_SPAWN_XYZ:-}" \
  -e SPOT_SPAWN_YAW="${SPOT_SPAWN_YAW:-0.0}" \
  -e SPOT_ACTION_EMA="${SPOT_ACTION_EMA:-}" \
  -e SPOT_MAX_FRAMES="${SPOT_MAX_FRAMES:-0}" \
  -e SPOT_ODOM_VEL_ALPHA="${SPOT_ODOM_VEL_ALPHA:-0.3}" \
  -e SPOT_CAM_EYE="${SPOT_CAM_EYE:-}" \
  -e SPOT_ASSETS_ROOT="${SPOT_ASSETS_ROOT:-}" \
  -e LOG_NAME="$LOG_NAME" \
  -e DRIVER="$DRIVER" \
  "$ISAAC_IMAGE" \
  -c 'cd /isaac-sim && exec /isaac-sim/python.sh "/isaac-sim/$DRIVER" > "/isaac-sim/stack_logs/$LOG_NAME" 2>&1 < /dev/null')"

HOST_PID="$(docker inspect -f '{{.State.Pid}}' "$ISAAC_CONTAINER" 2>/dev/null || echo '?')"
printf 'container=%s\ncid=%s\nhost_pid=%s\nlog=%s\nstarted_epoch=%s\n' \
  "$ISAAC_CONTAINER" "$CID" "$HOST_PID" "$LOG_DIR/$LOG_NAME" "$(date +%s)" > "$PID_FILE"
echo ">> detached: container $ISAAC_CONTAINER (cid ${CID:0:12}, host pid $HOST_PID) -> $PID_FILE"
echo ">> follow with:  tail -f $LOG_DIR/$LOG_NAME"
echo ">> stop with:    $0 stop   (ISAAC_CONTAINER=$ISAAC_CONTAINER)"
echo ">> consumer-side checks (run inside spot_container):"
cat <<'EOF'
   docker exec -it spot_container bash -lc '
     source /opt/ros/humble/setup.bash
     export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS2CLI_DISABLE_DAEMON=1
     export FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml
     ros2 topic hz /Spot/Velodyne_Puck/point_cloud'
EOF
