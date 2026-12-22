# Simulation: Isaac Sim 6.1 + ROS 2 Humble stack

This is the current, validated path. Episode `expsmall4v6` (2026-09-18, `dune_world_small`,
stage-1d policy) ran it end to end; the numbers to expect are in [Expected results](#expected-results).
Source recipe: `docs/reports/RUN_ISAAC6_STACK.md`.

## 1. Host requirements

| what | detail |
|---|---|
| OS | Linux x86_64. Developed on CachyOS (Arch), kernel 7.2. |
| GPU | NVIDIA RTX. Developed on an RTX 5070 Ti (Blackwell, `sm_120`). The stack image compiles nvblox for a list of CUDA architectures; check that yours is in it (`docker/`). |
| NVIDIA driver | **>= 595 works with Isaac Sim 6.1** (validated on 610.57.04). Isaac Sim 5.1 does NOT start on drivers >= 595 (RTX `librtx.scenedb` SIGSEGV at startup, a known 5.1 incompatibility), which is why the sim moved to 6.1. |
| Docker | Docker Engine + NVIDIA Container Toolkit, `--gpus all` working. |
| CDI | Docker resolves `--gpus` through CDI, and `/etc/cdi/nvidia.yaml` pins device majors that can change. **After every NVIDIA driver or kernel update run** `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` and restart the containers. Symptom when stale: `CUDA error 999` / "Failed to create any GPU devices" in the containers while `nvidia-smi` still works. |
| Display | An X server for the Isaac GUI and RViz (the launchers default to `DISPLAY=:1`; set `DISPLAY` to yours). `/tmp/.X11-unix` is bind-mounted. If windows fail to open, allow local containers with `xhost +local:`. Headless sim: `SPOT_HEADLESS=1`. |
| Disk | `nvcr.io/nvidia/isaac-sim:6.1.0` is ~21 GB (no NGC login needed). Plus the stack image (see `docker/`). |
| Network | First launch downloads the stock Spot model from NVIDIA's public asset server (`SPOT_ASSETS_ROOT`, default the Isaac 5.1 asset tree on `omniverse-content-production.s3-us-west-2.amazonaws.com`). A cold shader cache makes the first launch slow. |

Quick GPU + Isaac check before the full stack (expects `HELLO6 OK ...`):

```bash
docker pull nvcr.io/nvidia/isaac-sim:6.1.0
isaac_sim/smoke/run6.sh /isaac-sim/python.sh /work/hello6.py --headless
```

## 2. Start the stack container

Build the ROS 2 Humble stack image and start it (host networking, GPU, X access) with the
commands in `docker/README.md` §2-§4 (`docker/compose.yaml`, sim service `stack`). §4 there is
this same run order written as `docker compose` commands.

> The image was built and completed one episode with this run order on 2026-12-22 (see
> [Expected results](#5-expected-results)).

Inside the container every stack file lives flat in `/root/` (the image copies `stack/*/`,
`real_robot/stack/` and `tools/` there). The commands below are written as they ran during
development, in a container named `spot_container` (`docker exec spot_container <cmd>`). With the
stack image, use `docker exec 3d-exploration-stack <cmd>` or
`docker compose -f docker/compose.yaml exec stack <cmd>` instead. The launchers source ROS
themselves; for ad-hoc `ros2` commands in a non-interactive shell first run
`source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=0 FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml`.
Pick a fresh episode prefix `<p>` per run (e.g. `ep1`); logs land in `/root/nav2x_logs/<p>*.log`
inside the container (`logs/stack/nav2x_logs/` on the host with the compose setup).

## 3. Launch order

### 3.1 Sim (host)

```bash
cd isaac_sim
SPOT_ENV_USD=/isaac-sim/dune_world_small.usd ./run_isaac_stack_v6.sh     # GUI on $DISPLAY, stage-1d policy
tail -f "$(ls -t ../logs/isaac/spot_stack_*.log | head -1)"
# ready when the log shows "[odom] twist_ok=" lines
```

Every file in `isaac_sim/assets/` is mounted read-only at `/isaac-sim/<name>`, so worlds and
policies are selected by that path. Knobs (all env): `SPOT_POLICY_PT` (default
`/isaac-sim/policy_stage1d.pt`), `SPOT_ENV_USD` (default `/isaac-sim/ramp_world.usd`),
`SPOT_HEADLESS`, `SPOT_DEPTH_*`, `SPOT_SPAWN_XYZ`, `SPOT_SPAWN_YAW`, `SPOT_ACTION_EMA`,
`SPOT_MAX_FRAMES`, `ISAAC_CONTAINER` (default `isaac6_stack`), plus the repo-copy path knobs
`ASSETS_DIR`, `ISAAC_CACHE_DIR`, `LOG_DIR` (see the script header).

Consumer-side check from the stack container:

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS2CLI_DISABLE_DAEMON=1
export FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml
ros2 topic hz /Spot/Velodyne_Puck/point_cloud
```

### 3.2 Mapper (stack container)

```bash
PREFIX=<p>map MAP_LIDAR=0 FRONTIER_PERIOD=1.0 CM_FREE_IF_KNOWN_FLOOR=true CM_H_MAX_K=1 \
  FR_SEAL_KNOWN_FLOOR=true FR_SEAL_DEPTH=1.0 FR_SEAL_V2=true FR_SEAL_INTERIOR_R=1.25 \
  FR_SEAL_RELIEF_MIN=0.15 FR_SEAL_RISE_TOL=0.10 FR_SEAL_RELIEF_R=2.00 bash /root/run_map_sim.sh
```

`/root/nav2x_logs/<p>map.nvblox.log` must show `FRONTIER SEAL V2 ON`, `costmap CREST GUARD ON`
and `depth CAMERA fusion ON: 5 cam(s)`. The mapper md5 must be
`e6478e859bfe86fbdba9eeae017816f5` (`md5sum /root/nvblox_live_v2.py`).

What it starts: a static identity `map -> odom` (Isaac odom is ground truth, no SLAM in sim) and
`nvblox_live_v2.py` in its own venv, cameras-only, floor-relative costmap band, the three crest
fixes and frontier seal v2. Every flag is explained in the header of `stack/mapper/run_map_sim.sh`.

### 3.3 Nav chain (stack container)

```bash
PREFIX=<p>nav bash /root/nav2x_isaac.sh
```

Stock caps 0.45 m/s linear / 0.4 rad/s angular, `LIN_FLOOR` 0.40. **Never lower `LIN_FLOOR`**
(see `KNOWN_ISSUES.md`). At this point manual goals work: RViz "Publish Point" tool, or

```bash
ros2 topic pub --once /clicked_point geometry_msgs/msg/PointStamped \
  '{header: {frame_id: map}, point: {x: 2.0, y: 0.0, z: 0.0}}'
```

### 3.4 RViz (stack container, viewer only)

```bash
source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=0 FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml
setsid nohup env DISPLAY=:1 rviz2 -d /root/nav_nvblox_small.rviz --ros-args -p use_sim_time:=true \
  > /root/nav2x_logs/<p>.rviz.log 2>&1 < /dev/null &
echo "rviz $!" > /root/nav2x_logs/<p>_gui_pids.txt
```

### 3.5 Explorer (stack container)

Census first: the launcher's stale-process guard does not match the latchfix filename, so make
sure no explorer layer is already running.

```bash
for p in $(ls /proc | grep -E '^[0-9]+$'); do c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null) || continue
  case "$c" in *nvblox_explorer*|*nav2x_explore_gate*|*wgf_validate*|*nav2x_explore_metrics*) echo "FOUND $p $c";; esac; done
PREFIX=<p> VALIDATE=1 RUN_CAP_MIN=90 EXPLORER_PY=/root/nvblox_explorer_latchfix.py bash /root/nav2x_explore_isaac.sh
```

`/root/nav2x_logs/<p>.explorer.log` must show `LATCHFIX VARIANT`. `RUN_CAP_MIN=90` arms a
wall-clock watchdog that stops the explorer layer after 90 wall minutes. The episode is done when
the explorer log prints `EXPLORATION COMPLETE`. `EXPLORER_PY=/root/nvblox_explorer_gf.py` runs the
ground-frontier variant instead.

Publisher audit (udp_only profile): exactly 1 publisher on `/cmd_vel`, `/map`, `/scan`, `/odom`;
2 on `/way_point` (explore_gate + click_goal). `ros2 topic info -v <topic>` shows them.

## 4. Teardown

```bash
# stack container -- explorer first: it flushes the wgf report and the metrics
bash /root/nav2x_explore_stop.sh <p>
bash /root/nav2x_stop.sh <p>nav
bash /root/stop_map_sim.sh <p>map
# rviz: kill the exact PID from /root/nav2x_logs/<p>_gui_pids.txt (its cmdline must contain rviz2)
# host
isaac_sim/run_isaac_stack_v6.sh stop
```

If the container's PID 1 does not reap children (the original container ran `sleep infinity`),
stopped processes stay as zombie `/proc` entries and the stop scripts print "KILL survivor".
Check for state `Z`, not existence. The shutdown-time rclpy tracebacks (`rcl_shutdown already
called`, `ExternalShutdownException`) are normal.

## 5. Expected results

`expsmall4v6`, the 6.1 reference episode, n=1 (`docs/reports/expsmall4v6_vs_expsmall3.txt`; the
5.1 reference `expsmall3` ran the same stack config):

| metric | expsmall4v6 (Isaac 6.1) | expsmall3 (Isaac 5.1) |
|---|---|---|
| map completion (sim-s) | 210.7 | 252.1 |
| `EXPLORATION COMPLETE` latched (sim-s) | 660.0 | 739.8 |
| episode end (sim-s) | 870.7 | 1122.1 |
| goals accepted / arrived / abort / failed | 23 / 18 / 0 / 0 | 27 / 16 / 16 / 1 |
| stall escapes | 0 | 2 |
| goals after the latch | 0 | 0 |
| `wgf_validate` | 187/187, 0 fail | 301/301, 0 fail |
| support cells at end | 12,380 | 13,108 |
| path length (m) | 40.88 | 61.57 |
| TF errors / stuck events / scan timeouts | 0 / 0 / 0 | 0 / 1 / 0 |

The 5.6% lower support count on 6.1 is in the dune core the explorer never sent goals to (path
variance, one run each). Real-time factor was ~0.58 on 6.1 (`/clock` 37-38 Hz), so 870 sim-s is
roughly 25 wall minutes.

Two headless 6.1 episodes on 2026-12-22 compared the stack image with the original container
(same config, one run each). Both reached `EXPLORATION COMPLETE`, with more aborts than
`expsmall4v6`:

| metric | stack image | original container |
|---|---|---|
| goals accepted / arrived / abort / failed | 35 / 24 / 27 / 3 | 46 / 33 / 19 / 3 |
| stall escapes | 3 | 3 |
| `wgf_validate` | 356/356, 0 fail | 535/535, 0 fail |
| support cells at end | 13,460 | 13,719 |
| path length (m) | 66.5 | 108.1 |
| episode end (sim-s / wall-s) | 838 / 1666 | 783 / 3067 |

Summarise an episode afterwards (offline, no ROS):

```bash
python3 /root/nav2x_explore_report.py /root/nav2x_logs/<p>_metrics.jsonl --wgf /root/nav2x_logs/<p>_wgf_report.json
```

## 6. Isaac 6.1 behaviour vs 5.1 (all checked live in expsmall4v6)

* `/tf`: the 7 driver transforms arrive batched in ONE TFMessage per tick (~33-38 Hz) instead of
  7 publishers; the tree is identical; 0 extrapolation or lookup errors.
* Lidar: true per-rotation scans at 10 Hz sim time (~5.4 Hz wall, ~25-27k points) instead of
  5.1's 1.9-3.6 Hz wall, ~57k points. `nav_safety`'s 2.5 s scan timeout never fired.
* Depth cameras ~12 Hz wall each; the mapper received ~85 camera frames per sim-s.
* 6.1 turned `SpotFlatTerrainPolicy` into a stub that raises, so `isaac_sim/spot_policy_v51.py`
  vendors the 5.1 class unchanged; the lidar needs `Velodyne_VLP16_v6.usda` (the firing-rate
  attribute was renamed in 6.x).
* The 6.1 image is rootless (UID 1234): the cache and log directories must be world-writable
  (the launcher creates them that way).

## 7. Worlds

| world | asset | generator | notes |
|---|---|---|---|
| `dune_world_small` | `isaac_sim/assets/dune_world_small.usd` | `isaac_sim/worlds/dune_world_small.py` | 14x10 m walled arena, flat west pad + one dune field (7 mounds, 0.10-0.36 m), 0.40 m walls. The fast-iteration world (~10-15 sim-min episodes). Ground truth `dune_small_ztrue.{npy,json}`. Report: `docs/reports/dune_world_small_report.md`. |
| `dune_world` | `isaac_sim/assets/dune_world.usd` | `isaac_sim/worlds/dune_world.py` | 24x24 m, central plaza, dune field 0.10-0.35 m, max slope 15.8 deg. Ground truth `dune_ztrue.npy`. Report: `docs/reports/dune_world_report.md`. |
| `ramp_world` | `isaac_sim/assets/ramp_world.usd` | `isaac_sim/worlds/ramp_world.py` | two-level ramp/stairs test stage (12 deg RampC). Launcher default world. `docs/reports/ramp_world_README.md`. |
| `rrl2026_maze_s{1,2,3}` | `isaac_sim/assets/rrl2026_maze_s<seed>.usd` (+ `.json` ground truth) | `isaac_sim/worlds/rrl2026_maze.py` | RoboCup Rescue 2026 "Search & Map" maze: 11x4 grid of 1.2192 m cells (13.4x4.9 m) with an irregular outline, 2.2 m OSB walls (<= 50 panels = the league's 25 L walls), 2 rooms with "+" step-over boards, 10 cells with 10 cm diagonal boards, 10 split-cylinder fiducials (1 m / 2 m), 2 entrances, 2.5 cm floor tiles, 2.5 m apron inside a 2.6 m courtyard wall. Spawns west of entrance 0 facing +x (`SpawnMarker`, yaw 0). The official 2026 wall layout is unpublished, so layouts are seeded; `--tarp` adds the blackout roof at 2.2 m. The JSON holds walls, entrances, fiducial positions and the spawn pose (the rules score maps in a start-pose frame). |
| `rrl2026_course_m{1,2,3}` | `isaac_sim/assets/rrl2026_course_m<seed>.usd` (+ `.json`) | `isaac_sim/worlds/rrl2026_course.py` (composes `rrl2026_lanes.py`, `rrl2026_access.py`, `rrl2026_maze.py`, shared `rrl_common.py`) | Full RoboCup Rescue 2026 arena in the hall frame (origin hall SW corner, 39.1x36.1 m, 3.2 m hall wall), rebuilt from the league's SketchUp model: six terrain lanes (shifty gravel as static rough relief, diagonal K-rails, half-cubic stepfields, 15 deg pitch/roll ramps with static slip disks, center in alleys, pallets & pipes) with 15 deg opposing tilted floors, 90 cm railings, pinch points, negotiate bars and belay gantries as modelled; push/pull door (leaf fixed open, `DOOR_OPEN` in `rrl2026_access.py`); stairs (5 x 0.203 m) + 0.30 m pallet climb to a 1.027 m landing with a drive-through crouch space; avoid path (19 slatted pallets, gates 0.906 m); maze seed `m<seed>` at its hall position (Avoid parts inside the maze rectangle dropped). Team tables/people omitted. Spawn on open floor (29, 12) facing +x; every lane end zone is in the JSON `spawn_points` for `SPOT_SPAWN_XYZ`/`SPOT_SPAWN_YAW`. Ground truth: `tools/rrl_ground_truth.py`. |

The generators are deterministic. They were run with the Isaac Sim 5.1 container's python
(`./python.sh /isaac-sim/<generator>.py`, which writes the USD next to the script); they have not
been re-run under 6.1. Without `pxr`, `python3 <generator>.py --report` (dune worlds) or
`--print-plan` prints the geometry/layout only. `rrl2026_maze.py` is newer: it runs with any
`pxr` (host `usd-core` works) and writes straight into `isaac_sim/assets/`
(`--seeds N ...`, `--preview DIR` for top-down PNGs); its stages were load-tested in 6.1.

## 8. Tests and analysis tools

```bash
bash stack/tests/run_tests.sh        # 8 offline suites, ~6 s, no ROS; python with numpy + scipy + torch
# inside the stack image (only the nvblox venv has torch):
docker compose -f docker/compose.yaml exec -e PYTHON=/root/nvblox_venv/bin/python stack bash /root/run_tests.sh
```

`tools/` holds the episode analysis scripts (`crest_probe*.py` score `/map` + support surface
against the world ground truth; `digest.py`, `compare_runs.py`, `analyze_ab.py`,
`crest_map_defect.py` read archived episode logs from `$EPISODE_ARCHIVE/<prefix>/`;
`nav2x_goal_place_probe.py`, `nav2x_cand_place_probe.py`, `nav2x_footprint_watch.py` are
subscribe-only live probes). Each has a usage header.

`tools/rrl_ground_truth.py <world>.usd` samples every collider of an authored world and writes
ground truth into `isaac_sim/assets/ground_truth/`: an ASCII PLY reference cloud (the format the
2026 rules score maps against; `--start-frame spawn|x,y,yaw` puts it in the rules' start-pose
frame, `--crop` + `--tag` cut e.g. the maze out of the course), a top-down height map `.npy`
(geometry above `--z-cap` 1.5 m ignored), a ROS map_server occupancy `.pgm/.yaml` (occupied where
the 3x3 height range exceeds `--step` 0.20 m) and a preview PNG. Course ~17 s, maze ~3 s.
