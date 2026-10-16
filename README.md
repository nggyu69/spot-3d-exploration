# spot-3d-exploration

Autonomous 3D exploration of unstructured terrain with a Boston Dynamics Spot: a GPU TSDF map
(nvblox, five body depth cameras), a 3D frontier explorer, and a Nav2 MPPI navigation chain, on
ROS 2 Humble. It runs against **Isaac Sim 6.1** (Spot walking on dunes and ramps with a custom
rough-terrain RL policy) and, as of July 2026, ran on the **real robot**.

| path | status |
|---|---|
| Simulation (Isaac Sim 6.1 + stack) | **validated 2026-09-18** (`expsmall4v6`: map complete at 210.7 sim-s, `EXPLORATION COMPLETE` at 660.0 sim-s, explorer acceptance check 187/187, 0 aborted goals) |
| Real robot (Spot + VLP-16 + CORE I/O) | **last validated on hardware 2026-07**; the robot is gone, so it cannot be re-tested. Mapping was user-verified; the Nav2 chain ran but never passed all its hardware gates. See `docs/REAL_ROBOT.md`. |
| RL policy training (Isaac Lab 2.3.2) | optional; trained on Isaac Sim 5.1, which does not run on NVIDIA drivers >= 595. The trained policies are included. |

## How it works

```
                 Isaac Sim 6.1  (or the real Spot driver + VLP-16 + RTAB-Map)
   5 depth cams, lidar, /odom, /tf, /clock              ▲ /cmd_vel
            │                                           │
            ▼                                           │
   nvblox_live_v2.py ──/map──► nav2x_goal_relay2.py ──► MPPI controller_server
   (cameras-only TSDF,  │       (A* -> one FollowPath)        │
    floor-relative      │              ▲ /way_point           ▼
    costmap band)       │       nav2x_explore_gate.py    cap_floor -> gait_bias -> nav_safety
            │           │              ▲                 (deadband lift, yaw dither,
            └─3D frontiers + support surface             speed caps, scan gate, escape)
                        ▼              │
                 nvblox_explorer_latchfix.py  (3D frontier clusters, WGF goal gates, endgame latch)
   lidar -> pointcloud_to_laserscan -> /scan (safety gate + MPPI local costmap)
```

Full description, topics, frames and design decisions: `docs/ARCHITECTURE.md`.

## Repository layout

```
isaac_sim/      Isaac Sim 6.1 driver, launcher, vendored 5.1 policy wrapper, world generators, assets/
stack/          ROS 2 Humble stack, copied flat into /root/ of the stack container
  mapper/ nav/ explorer/ config/ tests/
real_robot/     real-robot launchers (stack/), our ROS packages (ros_ws/), spot_ros2 patch,
                CORE I/O forwarder (coreio/), laptop receiver (host/), legacy CMU chain
training/       Isaac Lab patch, per-stage configs, exported policies, checkpoint, scripts
tools/          episode analysis and live probe scripts
docker/         stack image build
docs/           SIM, REAL_ROBOT, TRAINING, ARCHITECTURE, KNOWN_ISSUES, FILE_MANIFEST, reports/
```

## Quick start: simulation

Host needs: Linux, an NVIDIA RTX GPU, driver >= 595 (Isaac Sim 6.1), Docker with the NVIDIA
Container Toolkit, an X display. After **every** driver or kernel update:
`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` (stale CDI = `CUDA error 999`).

```bash
# 0. images
docker pull nvcr.io/nvidia/isaac-sim:6.1.0
#    build + start the stack container: docker/README.md §2-§4 (compose service "stack")

# 1. sim (host)
SPOT_ENV_USD=/isaac-sim/dune_world_small.usd isaac_sim/run_isaac_stack_v6.sh
#    wait for "[odom] twist_ok=" in logs/isaac/spot_stack_*.log

# 2-4. stack (inside the stack container: docker compose -f docker/compose.yaml exec stack bash), prefix ep1
PREFIX=ep1map MAP_LIDAR=0 FRONTIER_PERIOD=1.0 CM_FREE_IF_KNOWN_FLOOR=true CM_H_MAX_K=1 \
  FR_SEAL_KNOWN_FLOOR=true FR_SEAL_DEPTH=1.0 FR_SEAL_V2=true FR_SEAL_INTERIOR_R=1.25 \
  FR_SEAL_RELIEF_MIN=0.15 FR_SEAL_RISE_TOL=0.10 FR_SEAL_RELIEF_R=2.00 bash /root/run_map_sim.sh
PREFIX=ep1nav bash /root/nav2x_isaac.sh
PREFIX=ep1 VALIDATE=1 RUN_CAP_MIN=90 EXPLORER_PY=/root/nvblox_explorer_latchfix.py bash /root/nav2x_explore_isaac.sh

# teardown: explorer, nav, mapper, then the sim
bash /root/nav2x_explore_stop.sh ep1; bash /root/nav2x_stop.sh ep1nav; bash /root/stop_map_sim.sh ep1map
isaac_sim/run_isaac_stack_v6.sh stop
```

Step-by-step with the log lines to check, RViz, and expected results: `docs/SIM.md`.

> **Stack image status:** the Dockerfile was written and statically checked against the original
> environment but has never been built (the authors' machine lacked disk space). Expect small
> fixes on first build. Commands: `docker/README.md`. The validated runs used the original
> hand-built container, whose contents the Dockerfile reproduces.

## Quick start: real robot

Last validated on hardware in July 2026. Copy `.env.example` to `.env` and fill in the robot
address and credentials (never commit them). Bring-up: VLP-16 forwarder on the CORE I/O + SSH
tunnel + laptop receiver, `spot_ros2` driver, `run_map_real.sh` (RTAB-Map + nvblox v2),
`run_nav2_real.sh`, then the explorer after the go/no-go gates. Exact commands: `docs/REAL_ROBOT.md`.

## Tests

```bash
bash stack/tests/run_tests.sh     # 8 offline suites (mapper band/seal/crest logic, explorer AST
                                  # invariants, latchfix, stall escape, explore gate); no ROS needed,
                                  # python with numpy + scipy + torch (PYTHON= to choose one)
```

## Must-know rules

`LIN_FLOOR` 0.40 never lower; `FRONTIER_PERIOD` 1.0 (must be > 0); UDP-only FastDDS between the
Isaac and stack containers; exactly one publisher on `/cmd_vel`, `/map`, `/scan`, `/odom`; eight
protected files stay byte-identical. Details and the open limitations (2.5D ramp preference,
missing FAILED -> blacklist hook, ...): `docs/KNOWN_ISSUES.md`.

## Provenance

Assembled 2026-10-16 from the files the stack container and the Isaac launcher actually ran.
Runtime files are byte-identical to the deployed copies except a short list changed only for
path portability or credential removal; `docs/FILE_MANIFEST.md` has the md5 of every file and the
list of changes. Third-party code is referenced by upstream URL and commit, not vendored:
nvblox (`nvidia-isaac/nvblox` @ `62ff8b4f`), spot_ros2 (`bdaiinstitute/spot_ros2` @ `37f99d22`),
Isaac Lab (`isaac-sim/IsaacLab` @ `v2.3.2`).
