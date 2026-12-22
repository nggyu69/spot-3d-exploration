# Architecture

The system explores unknown 3D terrain with a Boston Dynamics Spot. A GPU TSDF mapper (nvblox)
fuses five body depth cameras into a 3D map, a 2D occupancy grid and a 3D frontier cloud. A 3D
frontier explorer picks goals, a small A* relay turns each goal into one path, and a Nav2 MPPI
controller follows it through a chain of command filters to the robot.

The same ROS 2 Humble stack runs against two robot backends:

* **Simulation**: Isaac Sim 6.1 runs Spot with a custom rough-terrain RL walking policy, a VLP-16
  lidar and five depth cameras, and publishes ground-truth odometry and `/clock`.
* **Real robot**: the Boston Dynamics `spot_ros2` driver, the robot's VLP-16 streamed raw through
  the CORE I/O payload, and RTAB-Map for loop-closed `map -> spot/odom`.

## Containers and processes

```
 HOST ───────────────────────────────────────────────────────────────────────────────────
  docker: isaac6_stack  (nvcr.io/nvidia/isaac-sim:6.1.0, one `docker run --rm` per launch)
     isaac_sim/spot_lidar_ros2_v6.py  + spot_policy_v51.py + assets/ (world USD, policy .pt)
       pub  /clock /tf /odom /Spot/Velodyne_Puck/point_cloud
            /Spot/depth/{front_left,front_right,left,right,back}/{image,camera_info}
       sub  /cmd_vel
                    │  DDS over UDP only (fastdds_udp_only.xml), ROS_DOMAIN_ID=0, --network=host
                    ▼
  docker: spot_container  (ROS 2 Humble stack image, see docker/)
     mapper    run_map_sim.sh -> static map->odom + run_nvblox_live_robot_v2.sh -> nvblox_live_v2.py
     nav       nav2x_isaac.sh -> p2l /scan, nav_safety, MPPI controller_server, cap_floor,
                                 gait_bias, goal_relay2, stall_escape, click_goal
     explorer  nav2x_explore_isaac.sh -> explore_gate, metrics, wgf_validate, nvblox_explorer(_latchfix)
     viewer    rviz2 -d /root/nav_nvblox_small.rviz
```

On the real robot the Isaac container is replaced by the robot: `spot_ros2` (in the stack
container), the VLP-16 forwarder on the CORE I/O plus an SSH tunnel, and a receiver on the
laptop host (see `REAL_ROBOT.md`).

## Data flow (simulation, the validated configuration)

```
 depth cams x5 ──► nvblox_live_v2.py (cameras-only TSDF, floor-relative costmap band,
 /tf, /odom          crest fixes, frontier seal v2)
                      ├─► /map                          (OccupancyGrid, transient-local; SOLE publisher)
                      ├─► /nvblox_live/frontier_voxels  (3D frontier cloud)
                      └─► /nvblox_live/support_surface  (walkable support surface H(x,y))
                                   │
 nvblox_explorer_latchfix.py ◄─────┘  (3D frontier clustering, WGF goal gates, endgame latch)
   └─► /nav2x/explorer_way_point ─► nav2x_explore_gate.py ─► /way_point
                                    (drops re-sends of a FAILED goal)      │
 rviz "Publish Point" ─► /clicked_point ─► nav2x_click_goal.py ─► /way_point (manual goals)
                                                                           ▼
 nav2x_goal_relay2.py: A* on /map ─► ONE nav2 FollowPath goal ─► controller_server (MPPI)
   pub /nav2x/seed_path, /nav2x/goal_status                         │ /nav2x_ctrl_cmd
                                                                    ▼
 nav2r_cap_floor.py  (cap 0.45 m/s, lift small commands to LIN_FLOOR 0.40) ─► /nav2x_capped_cmd
 cmd_gait_bias.py    (guarantee |wz| >= 0.06 while moving; the policy gates on yaw)  ─► /cmu_cmd_vel
 nav2x_stall_escape.py (yaw burst on stall or FollowPath abort)                     ─► /cmu_escape_cmd_vel
 nav_safety.py       (PROTECTED; sole /cmd_vel publisher; caps, /scan front gate,
                      stuck watchdog, escape channel)                               ─► /cmd_vel ─► sim
 lidar ─► pointcloud_to_laserscan ─► /scan ─► nav_safety front gate + MPPI local costmap obstacle layer
```

Single-publisher rule: exactly 1 publisher on `/cmd_vel`, `/map`, `/scan`, `/odom`, and 2 on
`/way_point` (explore_gate + click_goal). Every launcher sweeps stale processes of its own family
before starting, because duplicate publishers were the dominant failure on hardware.

## Frames

| | simulation | real robot |
|---|---|---|
| map | `map` (static identity `map -> odom`; Isaac odom is ground truth) | `map` (RTAB-Map publishes `map -> spot/odom`) |
| odom | `odom` | `spot/odom` |
| body | `base_link` | `spot/body` |
| lidar | `velodyne` | `spot/velodyne` (static mount from the launch file) |
| odom topic | `/odom` | `/spot/odometry` |
| robot cmd | `/cmd_vel` | `/spot/cmd_vel` |
| lidar cloud | `/Spot/Velodyne_Puck/point_cloud` | `/velodyne_points` |
| depth images | `/Spot/depth/<cam>/image` (32FC1) | `/spot/depth_registered/<cam>/image` |

## Repository map

| path | runs where | contents |
|---|---|---|
| `isaac_sim/` | host + Isaac container | 6.1 driver, vendored 5.1 policy wrapper, launcher, world generators, `assets/` |
| `stack/mapper/` | stack container `/root/` | nvblox mapper (v2 + protected v1), its launchers |
| `stack/nav/` | stack container `/root/` | sim nav chain launcher/stop, MPPI yaml, every nav node |
| `stack/explorer/` | stack container `/root/` | explorer (protected original + latchfix and ground-frontier variants), gate, validator, metrics |
| `stack/config/` | stack container `/root/` | FastDDS profiles, RViz configs |
| `stack/tests/` | any python with numpy + scipy + torch | offline unit + AST suites, `run_tests.sh` |
| `real_robot/stack/` | stack container `/root/` | real-robot mapping/nav/explorer launchers and nodes |
| `real_robot/ros_ws/src/` | stack container `/root/spot_ws/src/` | our ROS packages `spot_navigation`, `spot_mapping` |
| `real_robot/spot_ros2/` | stack container | local patch + redacted driver config for upstream `spot_ros2` |
| `real_robot/coreio/`, `real_robot/host/` | robot CORE I/O, laptop host | raw VLP-16 forwarder / receiver |
| `real_robot/legacy_cmu/` | not deployed | protected CMU-chain files kept byte-identical (rollback chain, needs `cmu_ws`, not shipped) |
| `training/` | Isaac Lab 2.3.2 container | patch for the custom env, per-stage configs, exported policies, checkpoint, scripts |
| `tools/` | stack container `/root/` or host | episode analysis and live probes |
| `docker/` | host | stack image build (Dockerfile etc.) |
| `docs/reports/` | | copies of the internal reports these docs cite |

The stack scripts hard-code `/root/<file>` paths. The repo keeps the files byte-identical to what
ran and groups them in subfolders; the image build flattens `stack/*/`, `real_robot/stack/` and
`tools/` into `/root/`. `docs/FILE_MANIFEST.md` lists the md5 of every file and which ones were
changed for the repo (path portability, credential removal, and the real explorer wrapper's
default switched to the latchfix variant).

## Protected files

Eight files were frozen during the project and must stay byte-identical; every later change was
made in a variant or wrapper instead (`docs/reports/isaac_stack_integration_plan.md` §2.4,
`docs/reports/HARDWARE_PORT_CHECKLIST.md` §8):

| file | md5 | used by |
|---|---|---|
| `stack/mapper/nvblox_live.py` | `f1e072896b0d151586c2d3540ed96c7b` | real mapping (default variant); v2 is a superset |
| `stack/mapper/run_nvblox_live_robot.sh` | `b5650685439c31086598da0c5080f7cb` | real mapping (default variant) |
| `stack/nav/nav_safety.py` | `84d3b2041f059f8950cf625be7aef6d7` | sim + real nav chain |
| `stack/explorer/nvblox_explorer.py` | `d0fa3efd28940a37ae8344a7e0cdfcd2` | AST-suite baseline; the sim runs and the real wrapper use the latchfix variant |
| `stack/config/nav_nvblox.rviz` | `6aeba25892cc05b5e4938c1990787c8e` | real mapping launch RViz |
| `real_robot/legacy_cmu/cmu_nav_bridge.py` | `af5597619928932b711ffa1b53180a29` | CMU rollback chain only |
| `real_robot/legacy_cmu/run_cmu_nav_real.sh` | `5ca0d0a658594cd7f1d9f5ff1d55183f` | CMU rollback chain only |
| `real_robot/legacy_cmu/stop_forensics.py` | `08a66717e858ca30e763839b6057c2a1` | CMU rollback chain only |

`wgf_validate.py` (the explorer acceptance instrument) and the WGF goal gates inside the explorer
are also locked: the AST suites in `stack/tests/` check that the gates are unchanged.

## Key design decisions (with the evidence)

* **Cameras-only nvblox.** On the real robot, cams-only gave 99.6% floor coverage with 3 holes vs
  88.9% / 46 holes with lidar+cams fused (`docs/reports/sessions/2026-07-21_realbot-port-and-night-tuning.md`). The lidar feeds `/scan`
  and (real robot) RTAB-Map, not the TSDF.
* **Floor-relative costmap band** (`nvblox_live_v2.py`, `cm_floor_relative`): obstacles are cells
  with mass 0.30-0.80 m above the local support surface H(x,y), so odom z drift, body height and
  ramps do not flood the floor (`isaac_stack_integration_plan.md` §2.1, §9.8).
* **Nav2 MPPI with a mini-global A* relay instead of a Nav2 planner/BT.** Only
  `controller_server` runs; the relay sends one FollowPath per goal (plan §2.2). In the Webots
  A/B, MPPI cut the CMU pathFollower's weave from 7.41 to 0.44 heading flips/m with zero
  stop-go (`docs/reports/nav2_ab_report.md`, `docs/reports/sessions/2026-07-23_*`).
* **Command chain built around the walking policy's deadband** (§9.3, §10.6): the stage-1d policy
  does not gait below ~0.40 m/s forward or with zero yaw rate, so `nav2r_cap_floor.py` lifts small
  commands and `cmd_gait_bias.py` injects a small alternating yaw.
* **Recovery**: `nav2x_stall_escape.py` is the only producer on nav_safety's escape channel
  (§10.3); the relay latches `GOAL FAILED` after 5 aborts (§10.4); the explore gate keeps the
  explorer's 1 Hz re-publish from being read as a human retry (§11.2).
