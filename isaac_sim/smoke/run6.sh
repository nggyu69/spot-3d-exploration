#!/bin/bash
# usage: run6.sh <cmd...>
#   isaac_sim/smoke/run6.sh /isaac-sim/python.sh /work/hello6.py --headless
#   isaac_sim/smoke/run6.sh /isaac-sim/python.sh /work/hello6.py --camera       # GUI on $DISPLAY + depth camera
# Expect "HELLO6 OK ..." at the end. REPO COPY: the original hard-coded the author's cache dir;
# it now shares ISAAC_CACHE_DIR with run_isaac_stack_v6.sh and mounts this folder at /work.
C="${ISAAC_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/spot-3d-exploration/isaac-sim-6}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for d in cache/main cache/ov cache/glcache cache/pip cache/computecache cache/kit logs; do
  mkdir -p "$C/$d"; chmod 777 "$C/$d" 2>/dev/null || true
done
exec docker run --name isaac6_test --rm --entrypoint bash --gpus all --network=host \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e DISPLAY="${DISPLAY:-:1}" \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v $C/cache/main:/isaac-sim/.cache:rw \
  -v $C/cache/ov:/isaac-sim/.cache/ov:rw \
  -v $C/cache/glcache:/isaac-sim/.cache/nvidia/GLCache:rw \
  -v $C/cache/pip:/isaac-sim/.cache/pip:rw \
  -v $C/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
  -v $C/cache/kit:/isaac-sim/kit/cache:rw \
  -v $C/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
  -v $HERE:/work:ro \
  nvcr.io/nvidia/isaac-sim:6.1.0 -c "$*"
