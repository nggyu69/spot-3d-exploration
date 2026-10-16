# Docker packaging

> **Status: written and statically checked against the original environment on 2026-10-16.
> Never built. Expect to fix small issues on first build.**
>
> Nothing in this folder has been built or run. Every file was checked line by line against the
> container the thesis results came from (`spot_container`) and against the repo's own launchers,
> read-only. What was checked, and what could not be, is listed at the end.

| file | what it is |
|---|---|
| `Dockerfile` | the ROS 2 Humble stack image `spot-3d-exploration/stack:latest` (mapper + nav + explorer + RViz + Spot driver), 3 stages |
| `Dockerfile.dockerignore` | allow-list build context (only what the Dockerfile copies) |
| `requirements-mapper.txt` | pinned mapper venv (`/root/nvblox_venv`, torch 2.9.1+cu128) |
| `requirements-spot-driver.txt` | pinned system-python packages for the Spot driver |
| `compose.yaml` | three services: `isaac` (Isaac Sim 6.1), `stack` (sim mode), `stack-real` (real robot) |

The Isaac Sim side needs no build: it is the public image `nvcr.io/nvidia/isaac-sim:6.1.0`
(no NGC login needed) with the repo's driver and assets mounted in.

## 1. Host prerequisites

| what | detail |
|---|---|
| GPU | NVIDIA RTX. Developed on an RTX 5070 Ti (Blackwell, `sm_120`, 16 GB); Isaac Sim and the mapper share it. |
| NVIDIA driver | **>= 595 works with Isaac Sim 6.1** (validated on 610.57.04). Isaac Sim 5.1 does not start on >= 595; this repo only uses 6.1. |
| Docker | Docker Engine with BuildKit, Docker Compose v2.24 or newer (the `env_file` `required:` key; developed with 5.5.0). |
| NVIDIA Container Toolkit | `--gpus all` must work. Compose requests the GPU with `deploy.resources.reservations.devices`. |
| CDI | **After every NVIDIA driver or kernel update** run `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` and restart the containers. Stale CDI symptom: `CUDA error 999` / "Failed to create any GPU devices" inside containers while `nvidia-smi` on the host works. |
| X display | An X server for the Isaac GUI and RViz. Export `DISPLAY` before `docker compose up` (default `:1`). `/tmp/.X11-unix` is bind-mounted; if windows do not open, `xhost +local:`. Headless sim: `SPOT_HEADLESS=1`. |
| Network | The build downloads from Docker Hub, packages.ros.org, NVIDIA's CUDA apt repo, PyPI, download.pytorch.org, GitHub (nvblox, spot_ros2, Boston Dynamics releases, nvblox's cmake dependencies) and gitlab.com (Eigen). The first sim launch downloads the stock Spot model from NVIDIA's public asset server. |

### Disk (estimate, not measured)

The image has never been built, so these are estimates from the installed sizes of the same
packages in `spot_container` (`du`, `dpkg-query`):

| part | approx. size |
|---|---|
| `ros:humble-ros-base-jammy` base | 0.8 GB |
| mapper venv (torch + CUDA 12.8 pip wheels 6 GB, open3d 1.1 GB, triton 0.6 GB, scipy, opencv, ...) | 8.6 GB |
| ROS/apt runtime layer (RViz, Nav2 controller, RTAB-Map, velodyne, Spot driver build deps) | 2.3 - 2.6 GB |
| Spot driver (bosdyn messages + C++ SDK + workspace + pip packages) | 0.7 GB |
| nvblox_torch (4 GPU architectures) + CUDA runtime/NPP libraries | 0.2 GB |
| **final image `spot-3d-exploration/stack:latest`** | **about 13 GB** |
| build cache of the `nvblox-build` stage (CUDA 12.8 compiler + dev libraries ~6 GB, build tree ~1 GB) | about 7 GB, reclaimable |
| `nvcr.io/nvidia/isaac-sim:6.1.0` (pulled on first `up`) | 21 GB |

Plan for about 21 GB free during the build plus 21 GB for Isaac Sim. After a successful build,
`docker builder prune` drops the build-stage cache. Building for one GPU architecture only
(`NVBLOX_CUDA_ARCHS=120`) makes the build faster and the nvblox libraries smaller.

## 2. Build

From the repo root:

```bash
docker compose -f docker/compose.yaml build stack
# one GPU architecture only, more parallel jobs (each nvcc job needs ~2-3 GB RAM):
NVBLOX_CUDA_ARCHS=120 BUILD_JOBS=8 docker compose -f docker/compose.yaml build stack
```

`NVBLOX_CUDA_ARCHS` defaults to `75;86;89;120` (Turing, Ampere, Ada, Blackwell). Find yours with
`nvidia-smi --query-gpu=compute_cap --format=csv` (8.6 -> `86`). nvblox (and its cmake
dependencies) is compiled from source; expect tens of minutes.

## 3. One-time host setup for the sim

Only needed for the compose `isaac` service; `isaac_sim/run_isaac_stack_v6.sh` creates these
itself. The Isaac image runs as UID 1234, so its cache and log directories must exist and be
world-writable before the first `up` (Docker would otherwise create them root-owned). Same
locations as the script, so the script and compose share the caches:

```bash
C=${ISAAC_CACHE_DIR:-$HOME/.cache/spot-3d-exploration/isaac-sim-6}
mkdir -p $C/cache/{main,ov,glcache,pip,computecache,kit} $C/logs logs/isaac
chmod 777 $C/cache/* $C/logs logs/isaac
```

## 4. Simulation run order

This follows `docs/SIM.md` (validated episode `expsmall4v6`). The docs write stack commands as
`docker exec spot_container ...`; with compose that is `docker compose -f docker/compose.yaml exec
stack ...` (or `exec stack-real ...` for the robot). The compose services deliberately have **no
`container_name`**: a fixed `spot_container` would clash with an existing container of that name,
and `stack` / `stack-real` share one image. Compose names them `spot-3d-exploration-stack-1` and
`spot-3d-exploration-stack-real-1`, so plain `docker exec spot-3d-exploration-stack-1 ...` also
works. Pick a fresh episode prefix per run (`ep1` below); logs land in `logs/stack/nav2x_logs/`
on the host.

```bash
export DISPLAY=:1                      # your X display
DC="docker compose -f docker/compose.yaml"

# 4.1 sim (Isaac Sim 6.1). The validated way is the repo launcher (container isaac6_stack,
#     teardown `isaac_sim/run_isaac_stack_v6.sh stop`). Knobs (shell env): SPOT_ENV_USD,
#     SPOT_POLICY_PT, SPOT_HEADLESS, SPOT_DEPTH_*, SPOT_SPAWN_*, ... (see the script header)
SPOT_ENV_USD=/isaac-sim/dune_world_small.usd isaac_sim/run_isaac_stack_v6.sh
#     Alternative, the compose service mirroring that script (same knobs, needs section 3 once;
#     never run both at the same time, it would be two simulators on one ROS domain):
#     SPOT_ENV_USD=/isaac-sim/dune_world_small.usd $DC up -d isaac
tail -f "$(ls -t logs/isaac/spot_stack_*.log | head -1)"   # ready at "[odom] twist_ok=" lines

# 4.2 stack container (idles; everything below runs inside it). The launchers source ROS
#     themselves; ad-hoc `bash -c` commands must source it (only interactive shells get it
#     from .bashrc).
$DC up -d stack
$DC exec stack bash -c 'source /opt/ros/humble/setup.bash && ros2 topic hz /Spot/Velodyne_Puck/point_cloud'   # consumer check, Ctrl-C

# 4.3 mapper
$DC exec -e PREFIX=ep1map -e MAP_LIDAR=0 -e FRONTIER_PERIOD=1.0 -e CM_FREE_IF_KNOWN_FLOOR=true \
  -e CM_H_MAX_K=1 -e FR_SEAL_KNOWN_FLOOR=true -e FR_SEAL_DEPTH=1.0 -e FR_SEAL_V2=true \
  -e FR_SEAL_INTERIOR_R=1.25 -e FR_SEAL_RELIEF_MIN=0.15 -e FR_SEAL_RISE_TOL=0.10 \
  -e FR_SEAL_RELIEF_R=2.00 stack bash /root/run_map_sim.sh
#     logs/stack/nav2x_logs/ep1map.nvblox.log must show "FRONTIER SEAL V2 ON",
#     "costmap CREST GUARD ON" and "depth CAMERA fusion ON: 5 cam(s)"

# 4.4 nav chain (manual goals work from here: RViz "Publish Point")
$DC exec -e PREFIX=ep1nav stack bash /root/nav2x_isaac.sh

# 4.5 RViz (viewer only)
$DC exec -d stack bash -c 'source /opt/ros/humble/setup.bash && \
  { setsid nohup rviz2 -d /root/nav_nvblox_small.rviz --ros-args -p use_sim_time:=true \
    > /root/nav2x_logs/ep1.rviz.log 2>&1 < /dev/null & echo "rviz $!" > /root/nav2x_logs/ep1_gui_pids.txt; }'

# 4.6 explorer (census first, see docs/SIM.md 3.5: no explorer layer may already be running)
$DC exec -e PREFIX=ep1 -e VALIDATE=1 -e RUN_CAP_MIN=90 -e EXPLORER_PY=/root/nvblox_explorer_latchfix.py \
  stack bash /root/nav2x_explore_isaac.sh
#     ep1.explorer.log must show "LATCHFIX VARIANT"; done at "EXPLORATION COMPLETE"
```

### Sim teardown

```bash
$DC exec stack bash /root/nav2x_explore_stop.sh ep1     # explorer first: flushes the wgf report + metrics
$DC exec stack bash /root/nav2x_stop.sh ep1nav
$DC exec stack bash /root/stop_map_sim.sh ep1map
$DC exec stack bash -c 'kill $(awk "/rviz/{print \$2}" /root/nav2x_logs/ep1_gui_pids.txt)'
isaac_sim/run_isaac_stack_v6.sh stop                    # if the sim was started by the script
$DC --profile sim down                                  # stops + removes stack (and isaac, if compose ran it)
```

Offline tests (no ROS needed): `$DC exec -e PYTHON=/root/nvblox_venv/bin/python stack bash
/root/run_tests.sh`. The mapper venv is used because `test_floor_band.py` has a numpy-vs-torch
parity check that fails under the system python, which has no torch.

`init: true` makes PID 1 reap stopped nodes, so the stop scripts should not report zombie
"KILL survivor" entries the way the original `sleep infinity` container did.

## 5. Real-robot run order

Follows `docs/REAL_ROBOT.md`, the last hardware-validated recipe (July 2026; nothing added since
has run on hardware). First `cp .env.example .env` at the repo root and fill in `SPOT_IP`,
`BOSDYN_CLIENT_USERNAME`, `BOSDYN_CLIENT_PASSWORD`; `stack-real` reads it (`env_file: ../.env`).
The image never contains credentials.

```bash
DC="docker compose -f docker/compose.yaml"

# 5.1 VLP-16 bypass: on the host / CORE I/O, exactly as docs/REAL_ROBOT.md step 1 (not in Docker)

# 5.2 stack container (driver, RTAB-Map, mapper, nav, explorer, RViz all run inside it)
$DC up -d stack-real

# 5.3 Spot driver (foreground terminal), then power + stand through the driver, not the tablet
R='source /opt/ros/humble/setup.bash && source /root/spot_ws/install/setup.bash'
$DC exec stack-real bash -c "$R && ros2 launch spot_driver spot_driver.launch.py \
  config_file:=/root/spot_ws/src/spot_ros2/spot_driver/config/spot_ros_config.yaml \
  publish_point_clouds:=False launch_rviz:=False depth_registered_mode:=from_nodelets"
$DC exec stack-real bash -c "$R && ros2 service call /spot/power_on std_srvs/srv/Trigger && \
  ros2 service call /spot/stand std_srvs/srv/Trigger"

# 5.4 mapping: RTAB-Map + cameras-only nvblox v2 (foreground; Ctrl-C stops both)
$DC exec -e PREFIX=map1 -e NVBLOX_VARIANT=v2 -e OBSTACLE_THRESH=0.10 -e CM_H_MEDIAN_K=1 \
  -e CM_DESPECKLE=6 stack-real bash /root/run_map_real.sh
#     TF gate before any goal: tf2_echo map spot/body and map spot/odom must both succeed

# 5.5 Nav2 chain, manual click goals first
$DC exec -e PREFIX=nav2r1 -e SCAN_SOURCE=merged stack-real bash /root/run_nav2_real.sh

# 5.6 explorer, only after the go/no-go gates in docs/reports/HARDWARE_PORT_CHECKLIST.md
$DC exec -e PREFIX=nav2r1 stack-real bash /root/run_explorer_real.sh \
  -p air_cull:=true -p air_cull_mode:=floor -p air_cull_z_rel:=0.9 \
  -p proj_guard:=true -p proj_guard_min_unknown:=4 -p min_hold_s:=60.0 \
  -p max_proj_dist:=2.0 -p proj_disk_r:=0.35 -p proj_disk_min:=4 \
  -p gain_disk_r:=1.2 -p nav_z_above:=0.6
```

### Real-robot teardown

```bash
$DC exec stack-real bash /root/stop_nav2_real.sh nav2r1   # FIRST: publishes a zero /spot/cmd_vel
$DC exec stack-real bash /root/real_stop.sh nav2r1        # explorer
$DC exec stack-real bash /root/stop_map_real.sh map1      # or Ctrl-C the mapping terminal
$DC exec stack-real bash -c "ps aux | grep -E 'nvblox|rtabmap|velodyne|controller|nav_safety|cloud_merge|laserscan|relay' | grep -v -E 'grep|defunct'"
# stop the driver (Ctrl-C its terminal), then
$DC --profile real down
```

## 6. Design notes

* **One image, two modes.** `stack` and `stack-real` run the same image; only environment
  differs. Every launcher hard-codes `/root/<file>`, so the image copies `stack/{mapper,nav,
  explorer,config,tests}/`, `real_robot/stack/` and `tools/` flat into `/root/`, unchanged.
* **FastDDS.** Containers have a private `/dev/shm`; FastDDS shared memory then silently
  delivers nothing across containers. The sim path (`isaac` + `stack`) therefore uses the
  UDP-only profile everywhere (`fastdds_udp_only.xml`, also the image default). The real path
  runs every participant in the one `stack-real` container and keeps the launchers' own default,
  the shared-memory large-message profile (`fastdds_largemsg.xml`), which carries full-density
  clouds without the UDP-loopback fragment loss; `ipc: host` gives it the host's `/dev/shm`
  like the validated container had (it bind-mounted the host `/dev`). Do not join the real graph
  from another container.
* **Profiles.** `isaac` + `stack` are profile `sim`, `stack-real` is profile `real`, so a bare
  `docker compose up` never starts the sim and the real stack together on ROS domain 0.
  Naming a service (`up -d isaac`) enables its profile automatically.
* **Logs.** Sim: `logs/isaac/`. Stack: `logs/stack/` and `logs/stack-real/` (written as root).
  All under the git-ignored `logs/`.
* **Live editing.** The launchers are baked into the image. To try a change without a rebuild,
  `docker compose cp <file> stack:/root/<file>` (lost when the container is removed).

## 7. What was verified (2026-10-16, read-only against `spot_container`)

* **Base.** `spot_container` is Ubuntu 22.04.5 + ROS Humble from the osrf `ros:humble` image
  chain (ros-core -> ros-base -> desktop -> desktop-full, from `docker history`). The image
  starts from `ros:humble-ros-base-jammy` and adds only what the launchers start (scanned every
  `ros2 run/launch`, `Node(package=...)`, launch includes, RViz plugin classes, Nav2 plugin names
  and python imports in `stack/` and `real_robot/stack/`).
* **apt.** Every package the Dockerfile names is installed in `spot_container`
  (`dpkg-query -W`) and has a jammy candidate (`apt-cache policy`).
* **Mapper venv.** All 97 pins equal `/root/nvblox_venv/bin/pip freeze` exactly; the 23 venv
  packages left out (nvblox_torch itself, its unused declared deps, build tools) are listed in
  the file. The mapper and every nvblox_torch module it reaches import only torch, numpy,
  scipy, cv2, matplotlib, open3d (AST import closure). open3d's pybind module needs libGL,
  libgomp, libX11 and libudev from the system (`readelf -d`), all installed by apt. The repo's
  `nvblox_live_v2.py` md5 equals the container's (`e6478e85...`).
* **nvblox.** `/root/nvblox` = `github.com/nvidia-isaac/nvblox` @ `62ff8b4f` with a clean
  `git status`, so there is no nvblox patch. Configure flags taken from its `CMakeCache.txt`
  (cmake 3.31.10, nvcc 12.8.93, Release, PyTorch wrapper on, renderer/tests/benchmarks off,
  static libs, system GTest; it was built for `sm_120` only). nvblox_torch was installed
  non-editable from the source tree; the installed `libnvblox_lib.so` needs `libcudart.so.12`,
  four NPP libraries and `libunwind.so.8`, all provided by the image. The CUDA toolkit there is
  NVIDIA's apt `cuda-toolkit-12-8`; nvcc is required, so the build stage installs the CUDA 12.8
  compiler and dev libraries from the same repo. torch's cmake config only links `cudart` from
  the toolkit, so the dev-library list is a safe superset.
* **Spot driver.** `/root/spot_ws/src/spot_ros2` = `github.com/bdaiinstitute/spot_ros2` @
  `37f99d22` (submodules `dc8762c6`, `079c78d8`, `c5d505c3`, clean). Its local diff is identical
  to `real_robot/spot_ros2/spot_ros2_local.patch`; its config equals
  `real_robot/spot_ros2/spot_ros_config.yaml` apart from the three removed credential lines. The
  python and C++ driver nodes read `SPOT_IP` / `BOSDYN_CLIENT_USERNAME` / `BOSDYN_CLIENT_PASSWORD`
  from the environment first. Boston Dynamics SDK 5.0.1 (pip + 12 bosdyn message debs +
  proto2ros + spot-cpp-sdk). All pins in `requirements-spot-driver.txt` equal the system
  `pip freeze`. `controllable` defaults to false, so `spot_ros2_control` is not needed.
* **spot_navigation / spot_mapping.** Install-only ament_cmake packages; every file their
  `CMakeLists.txt` installs exists in `real_robot/ros_ws/src/`.
* **Compose.** `docker compose -f docker/compose.yaml --profile sim --profile real config`
  parses and resolves every path. The `isaac` service mirrors `run_isaac_stack_v6.sh`
  (image, user, mounts, environment, entrypoint).

## 8. Assumptions not verified (check these on the first build)

1. **The bosdyn_msgs `.run` is a makeself archive** that unpacks with `--noexec --target` and
   contains the `.deb` files (upstream runs it with `--nox11`, a makeself flag). The Dockerfile
   fails loudly if no `.deb` is found. Its rosdep file is written by the Dockerfile from the
   copy in `spot_container`.
2. **Multi-architecture nvblox build.** The validated build targeted `sm_120` only; 4
   architectures have not been compiled. If it fails or runs out of memory, build with
   `NVBLOX_CUDA_ARCHS=<yours>` and fewer `BUILD_JOBS`.
3. **No GPU during the build.** The cmake configure is expected to work without one
   (architectures are given explicitly; CUDA stubs provide `libcuda.so`), but the validated
   build ran in a container that had a GPU.
4. **cv2 in the Spot driver** comes from apt `python3-opencv` 4.5.4 here; the validated container
   imported pip `opencv-python` 4.11.0.86.
5. **Newer ROS patch builds.** apt installs the current Humble packages (2026-04 builds); the
   validated container had 2026-02 builds of the same versions.
6. **Real-robot FastDDS with `ipc: host`** reproduces the validated shared `/dev/shm`; never run
   with Docker's default 64 MB `/dev/shm` (the large-message profile asks for a 128 MB segment).
7. **Image size** in section 1 is an estimate from installed package sizes, not a measured build.
8. **Upstream downloads still exist**: the pinned GitHub commits and releases, the PyPI/PyTorch
   wheels, nvblox's FetchContent tarballs (gflags, glog, sqlite, stdgpu, Eigen on gitlab.com).
9. **The real-robot path has not run since July 2026** on any setup (see docs/REAL_ROBOT.md).
