#!/usr/bin/env bash
# Headless Isaac Lab v2.3.2 training container for the Spot rough-terrain policy.
#
# WHY A SEPARATE CONTAINER (and not the existing `isaac-sim` one):
#   `isaaclab.sh --install` pip-installs into Isaac Sim's kit python and can move
#   numpy/torch/warp underneath it. The `isaac-sim` container is load-bearing for the
#   working nvblox/TARE stack, holds spot_lidar_ros2.py + the VLP-16 config only in its
#   writable layer, and must never be recreated. So training gets its own container from
#   the SAME already-present image (0 extra GB of image), while sharing the host-side warm
#   shader/asset caches so we do not pay the ~50 min cold RTX shader compile again.
#
# Runs as root with HOME=/isaac-sim so that (a) pip can write into kit python and
# (b) the cache mounts still resolve to the real runtime HOME paths (the 2026-07-12 fix).
# Everything valuable (IsaacLab source, logs, checkpoints) lives on the HOST bind mount,
# so THIS container is disposable — unlike `isaac-sim`.
#
# Usage:
#   ./run_isaaclab_train.sh            # create (or start) the container
#   ./run_isaaclab_train.sh shell      # interactive shell inside it

set -euo pipefail

IMAGE="nvcr.io/nvidia/isaac-sim:5.1.0"
NAME="isaaclab_train"
CACHE="$HOME/docker/isaac-sim"
WS="$HOME/Code/Projects/master_project/spot_isaac_rl"

if [[ "${1:-}" == "shell" ]]; then
  exec docker exec -it "$NAME" bash
fi

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo ">> container '$NAME' exists; starting it"
  docker start "$NAME" >/dev/null
else
  echo ">> creating container '$NAME'"
  docker run -d --name "$NAME" \
    --gpus all \
    --user 0:0 -e HOME=/isaac-sim \
    -e "ACCEPT_EULA=Y" -e "PRIVACY_CONSENT=Y" \
    --network=host \
    --shm-size=8g \
    --device /dev/dri:/dev/dri \
    -v "$CACHE/cache/kit:/isaac-sim/kit/cache:rw" \
    -v "$CACHE/cache/ov:/isaac-sim/.cache/ov:rw" \
    -v "$CACHE/cache/pip:/isaac-sim/.cache/pip:rw" \
    -v "$CACHE/cache/glcache:/isaac-sim/.cache/nvidia/GLCache:rw" \
    -v "$CACHE/cache/computecache:/isaac-sim/.nv/ComputeCache:rw" \
    -v "$CACHE/logs:/isaac-sim/.nvidia-omniverse/logs:rw" \
    -v "$CACHE/data:/isaac-sim/.local/share/ov/data:rw" \
    -v "$CACHE/documents:/isaac-sim/Documents:rw" \
    -v "$WS:/workspace:rw" \
    --entrypoint bash \
    "$IMAGE" -c "sleep infinity"
fi

echo ">> ready:  docker exec -it $NAME bash"
