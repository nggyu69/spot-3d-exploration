# Isaac Sim full-stack integration plan (lidar + 5 depth cams + nvblox map + click-nav)

Read-only recon, 2026-07-29. Target: port the Webots/hardware perception+navigation stack onto
Isaac Sim, running the stage-1d RL locomotion policy, so the thesis can conclude in sim.
Order of business: **sensors -> map -> click-nav (user-confirmed) -> explorer tuning.**

Nothing was edited, launched or killed to produce this document.

---

## 0. Headline

The port is **much smaller than it looks**, for one reason: the Webots harness was already written
against the *Isaac* topic and frame names. `run_rtabmap_webots.sh` consumes
`/Spot/Velodyne_Puck/point_cloud` with `frame_id:=base_link, odom_frame_id:=odom, map_frame_id:=map` —
which is exactly what `spot_lidar_ros2.py` publishes today. The nav2x chain runs on
`map/odom/base_link` and `/map` + `/way_point` + `/follow_path`, all of which are frame-agnostic.

What is genuinely missing is **five depth cameras on the Isaac Spot** (they do not exist in any form),
a **`/scan` producer**, and a **`map->odom` link**. Everything else is env-var plumbing.

---

## 1. Inventory — Isaac side

### 1.1 Host: `/home/nggyu69/Code/Projects/master_project/spot_isaac/`
(`~/spot_isaac` is a symlink to this; `run_isaac_spot.sh` uses the symlink path as `$SRC`.)

| File | Role | Status for this work |
|---|---|---|
| `spot_lidar_ros2.py` (22.7 KB, 458 lines, mod 2026-07-26) | **THE sim driver.** Spot + RL policy + RTX lidar + ROS2 graph | primary edit target (needs cameras) |
| `spot_lidar_ros2.py.pre-ema` | backup before the EMA action filter | reference |
| `run_isaac_spot.sh` (6.1 KB) | container create + `docker cp` + detached headless launch | reuse; **stale blocker comment** (driver issue is fixed) |
| `ramp_world.py` / `ramp_world.usd` (16 KB) / `ramp_world_README.md` | two-level ramp stage, Phase 2.1 | candidate world |
| `dune_world.py` / `dune_world.usd` (4.7 MB) | rolling-dune rough terrain | candidate world |
| `fastdds_udp_only.xml` | UDP-only FastDDS profile (16 MB socket buffers, `useBuiltinTransports=false`) | **required on every participant** |
| `isaac_explore.rviz` | RViz config: `/map`, `/nvblox_live/mesh`, `/nvblox_live/mesh_cloud`, `/registered_scan`, `/way_point_filtered`, `/plan` | TARE-era; supersede with a nav2x-style config |
| `run_tare_nav2_isaac.sh`, `run_tare_nav2_t2.sh`, `tare_watchdog_isaac.sh`, `tare_waypoint_guard.py`, `start_tare_cmu_pipeline.sh`, `stop_tare_cmu_pipeline.sh`, `cmu_local_planner.launch`, `cmu_perception_conn_ramp.launch`, `RUN_TARE_CMU_PIPELINE.md` | **M3 TARE/CMU-era glue — dead branch** (superseded by nav2x) | mine for 3 patterns only (see §1.2) |
| `m1_*.sh/py`, `m3_*.sh/py`, `t1/t2/t5/t7_watch.sh`, `map_probe.py`, `terrain_confirm.sh` | milestone watchers/probes | reusable validation-gate templates |
| `run_surrogate_direct_ascent.sh` | shows the `SPOT_ENV_USD=/isaac-sim/ramp_world.usd` launch pattern | template for the new run script |
| `Velodyne_VLP16.json` | 16-beam RTX lidar profile, copied into the sensors ext | already registered |
| `spot_dl.usd` (2.2 MB) | downloaded Spot asset | — |

There is **no** old TCP relay and **no** cloud-converter glue left in this directory — the socket
relay belonged to the GBPlanner3 branch and is not present here.

### 1.2 What is worth salvaging from the dead TARE branch
`run_tare_nav2_isaac.sh` (also in `spot_container:/root/`) is obsolete as a whole, but it encodes
three Isaac-specific facts that were paid for once and should not be rediscovered:

1. **Static identity `map -> odom`.** `ros2 run tf2_ros static_transform_publisher --frame-id map
   --child-frame-id odom ... -p use_sim_time:=true`. Isaac odometry is ground truth, so this
   replaces rtabmap entirely.
2. **`FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml`** on every consumer — its header
   states plainly: *"force UDP-only or NO data flows — even `/clock`."*
3. **Isaac sensor naming differs from Webots**: lidar frame `velodyne` (Webots: `Velodyne_Puck`),
   odom on `/odom` (Webots: `/Spot/odometry`), and **no `stand_up` service** — the RL policy walks
   straight off `/cmd_vel`.

### 1.3 Container `isaac-sim` (image `isaac-sim:warm-2026-07-12`, up 2 days, `--network=host`)

`/isaac-sim` is **NOT bind-mounted** — only the cache dirs are. Every script change must be
`docker cp`-ed in, and the container must never be `docker rm`-ed (the writable layer holds
`spot_lidar_ros2.py`, the policies, and the worlds).

Present in `/isaac-sim/`: `spot_lidar_ros2.py`, `ramp_world.{py,usd}`, `dune_world.{py,usd}`,
`fastdds_udp_only.xml`, `Velodyne_VLP16.{json,usd}`, `vehicle_surrogate_lidar_ros2.py` (surrogate
vehicle, dead branch), and the policies:

```
/isaac-sim/policy_stage1d.pt            775442  Jul 26 23:12   <-- current
/isaac-sim/policy_stage1c.pt            775442  Jul 26 11:59
/isaac-sim/spot_rough_stage1b_policy.pt 775442  Jul 25 20:14
/isaac-sim/spot_rough_stage1_policy.pt  775442  Jul 25 18:03
```
Source of truth for stage-1d:
`~/Code/Projects/master_project/spot_isaac_rl/IsaacLab/logs/rsl_rl/spot_rough_omni/2026-07-26_22-16-14_stage1d/exported/policy.pt`

**No sim is running right now** (all `python.sh` PIDs are defunct; `spot_container` has zero ROS
nodes up). Latest run logs: `spot_stage1c_dune.log` (Jul 28), `spot_stage1d_ramp.log` (Jul 26).

**There is no launch wrapper for the stage-1c/1d runs.** `SPOT_POLICY_PT` appears only inside
`spot_lidar_ros2.py` itself — the recent runs were launched by hand with an inline
`docker exec -d ... SPOT_POLICY_PT=... SPOT_ENV_USD=... ./python.sh ...`. A checked-in run script
is the first small deliverable.

### 1.4 What `spot_lidar_ros2.py` publishes today

ROS2 OmniGraph at `/ROS_Spot`, nodes: `OnPlaybackTick`, `ROS2Context`, `IsaacReadSimulationTime`,
`ROS2SubscribeTwist`, `ROS2PublishClock`, 2x `ROS2PublishRawTransformTree`, `ROS2PublishOdometry`,
`ROS2RtxLidarHelper`.

| Direction | Topic | Type | Frame | Notes |
|---|---|---|---|---|
| pub | `/Spot/Velodyne_Puck/point_cloud` | `PointCloud2` | `velodyne` | `ROS2RtxLidarHelper`, `type=point_cloud`, `fullScan=True` |
| pub | `/clock` | `Clock` | — | from `IsaacReadSimulationTime` |
| pub | `/tf` | `TFMessage` | `odom -> base_link` | raw tree, updated from body pose each physics step |
| pub | `/tf` | `TFMessage` | `base_link -> velodyne` | raw tree, static `[0, 0, 0.3]`, identity rotation |
| pub | `/odom` | `Odometry` | `odom` / child `base_link` | ground truth, incl. body-frame linear + angular vel |
| **sub** | `/cmd_vel` | `Twist` | — | `linear.x`, `linear.y`, `angular.z` -> policy `base_command` |

**No cameras of any kind.** The only camera call is `set_camera_view(...)` on
`/OmniverseKit_Persp`, i.e. the GUI viewport.

Prims: `/World/Spot` (robot), `/World/Spot/body`, `/World/Spot/body/lidar` (Xform, +0.3 m),
`/World/Spot/body/lidar/sensor` (OmniLidar, references `Velodyne_VLP16.usd`),
`/World/Env` (env stage), `/World/GuiDomeLight`.

Env knobs: `SPOT_HEADLESS`, `SPOT_MAX_FRAMES`, `SPOT_LIDAR_CONFIG`, `SPOT_LIDAR_USD`,
`SPOT_LIDAR_TOPIC`, `SPOT_LIDAR_FRAME`, `SPOT_CMD_VEL_TOPIC`, `SPOT_BASE_FRAME`, `SPOT_ODOM_FRAME`,
`SPOT_ENV_USD`, `SPOT_SPAWN_XYZ`, `SPOT_SPAWN_YAW`, `SPOT_LIN_SCALE`, `SPOT_ANG_SCALE`,
`SPOT_POLICY_PT`, `SPOT_ACTION_EMA`, `SPOT_CAM_EYE`.

Lidar: the true 16-beam `Velodyne_VLP16.usd` is present and **is** being picked up
(`"VLP-16 OmniLidar referenced from ..."` in the Jul-28 log), so the dense ~456k-point default is
no longer in play. Only the very old Jul-12 log shows the fallback.

### 1.5 Worlds

Both `ramp_world.usd` and `dune_world.usd` are fully static colliders — `UsdPhysics.CollisionAPI`
on every non-marker gprim, `MeshCollisionAPI` with `approximation="none"` (exact triangle mesh),
asserted by their own self-validation. Visual meshes exist too, so **RTX lidar and RTX depth
cameras both have geometry to render against**. Each world defines a `SpawnMarker` prim that
`spot_lidar_ros2.py` reads for the spawn pose.

For mapping, `ramp_world` is the better first target: bounded, two-level, has walls to build a
costmap from, and its README documents the geometry. `dune_world` is open rolling terrain — poor
for a first `/map` sanity check (few vertical returns) and better kept for gait/explorer work.

---

## 2. Inventory — `spot_container` side

Humble; `--network=host`; nav2 is complete (`nav2_mppi_controller` + `libmppi_controller.so`
present, plus `nav2_smac_planner`, `nav2_navfn_planner`, `nav2_controller`, `nav2_lifecycle_manager`).
`rtabmap*` present. `pointcloud_to_laserscan` and `depthimage_to_laserscan` present.
Overlays: `/root/spot_ws` (`spot_ros2`, `spot_navigation`, `spot_mapping`, `m-explore-ros2`),
`cmu_ws`, `cmu_nav_ws`, `ros2_ws`, `lio_ws`, `mesh_nav_ws`.

### 2.1 The mapper

`nvblox_live.py` (88 KB, 1585 lines) — **PROTECTED, do not edit.** Configured entirely by **ROS
parameters** (not env vars); 76 of them. `nvblox_live_v2.py` (102 KB) is the same file plus 5
floor-relative costmap knobs: `cm_floor_relative`, `cm_floor_zlo`, `cm_floor_zhi`, `cm_h_median_k`,
`cm_despeckle_max_cluster`. Nothing was dropped between v1 and v2.

Parameters that matter for the port (defaults shown):

```
cloud_topic            /Spot/Velodyne_Puck/point_cloud   <-- already the Isaac topic
target_frame           odom          map is integrated in this frame
map_frame              map           frame_id stamped on the published OccupancyGrid
map_topic              /map
fr_base_frame          spot/body     robot body frame for floor/frontier reasoning
depth_cam_topics       ''            COMMA-SEPARATED STRING, no brackets
depth_scale            0.001         16UC1 mm; ignored for 32FC1 (metres)
depth_cam_min_range    0.3
depth_cam_max_range    3.0
depth_cam_crop_ceiling True
depth_edge_max_jump    0.15
depth_min_valid_neighbors 3
depth_bilateral_sigma  0.0
lidar_z_min_rel_body   0.0
costmap_period / frontier_period / esdf_period / mesh_period
```
Publishes: `~/mesh_cloud`, `~/mesh` (Marker), `~/esdf_cloud`, `<map_topic>` (OccupancyGrid,
latched/transient-local), `<frontier_topic>`, `~/support_surface`.
Subscribes: `cloud_topic` (PointCloud2), N x depth `Image`, and a yaw-gate `Odometry` topic.

**It requires `camera_info` per depth camera** (intrinsics-driven Image->XYZ) and TF from
`target_frame` to each camera's optical frame.

Launchers:
- `run_nvblox_live_robot.sh` (5.2 KB) — hardware: `cloud_topic:=/velodyne_points`,
  `target_frame:=map`, `fr_base_frame:=spot/body`, `voxel:=0.05`, `costmap_period:=2.0`,
  `map_res:=0.05`, honours `USE_SIM_TIME` and `DEPTH_CAM_TOPICS` env vars. **PROTECTED.**
- `run_nvblox_live_robot_v2.sh` — the v2 variant (not inspected in detail; same shape).
- `run_nvblox_live.sh` — the sim-side launcher the Webots harness calls.
- `run_map_real.sh` (5.6 KB) — hardware bring-up: stale-process sweep, then
  `spot_nvblox_mapping.launch.py` (`odom_source:=rtabmap`, `use_camera:=true`, `use_sim_time:=false`),
  waits for TF `map -> spot/body`, then starts nvblox. Hardware depth topics default to
  `/spot/depth_registered/{frontleft,frontright,left,right,back}/image`.

### 2.2 The nav chain (Webots `nav2x`, the thing to port)

`nav2x_spot3.sh` (the A*+costmap harness, `nav2x7` era) starts, in order:

| # | Node | Key settings |
|---|---|---|
| 1 | `run_rtabmap_webots.sh` | lidar-ICP SLAM; `scan_cloud:=/Spot/Velodyne_Puck/point_cloud`, `frame_id:=base_link`, `odom_frame_id:=odom`, `map_frame_id:=map`, `use_sim_time:=true`, `RGBD/CreateOccupancyGrid false`. **Its only job here is `map -> odom`.** |
| 2 | `run_nvblox_live.sh` | `cloud_topic:=/nolidar_disabled` (**cameras-only**), `depth_cam_topics:=/Spot/depth/{front_left,front_right,left,right,back}/image`, `yaw_gate_rads:=0.25`, `yaw_gate_odom_topic:=/Spot/odometry`, `trans_gate_m:=0.05`, `occl_cull:=true`, `fr_base_frame:=base_link`, `costmap_period`, `map_res:=0.10`, mesh export |
| 3 | `nvblox_explorer.py` | `use_sim_time:=true`, `world_frame:=map`, `base_frame:=base_link`, `strategy:=count_gain`, air-cull + proj-guard. Skippable via `SKIP_EXPLORER=1` -> **manual `/way_point` mode**, which is exactly the click-nav configuration |
| 4 | `nav_safety.py` | `cmd_input_topic:=/cmu_cmd_vel` -> `cmd_output_topic:=/cmd_vel`, `scan_topic:=/scan`, `odom_topic:=/Spot/odometry`, `linear_cap`, `angular_cap`, escape mode. **PROTECTED.** Sole owner of `/cmd_vel` |
| 5 | `nav2_controller controller_server` | `--params-file $MPPI_YAML -r cmd_vel:=/cmu_cmd_vel` |
| 6 | `nav2_lifecycle_manager` | `node_names:=['controller_server']` only, `autostart:=true`, `bond_timeout:=0.0`. **No planner_server, no bt_navigator, no global costmap** |
| 7 | `nav2x_goal_relay2.py` | `WAYPOINT_TOPIC=/way_point MAP_TOPIC=/map MAP_FRAME=map TARGET_FRAME=odom BASE_FRAME=base_link SEED_PATH_TOPIC=/nav2x/seed_path ARRIVE_RADIUS` |

`nav2x_goal_relay2.py` (402 lines) is the mini-global: subscribes `/way_point` (PointStamped) and
`/map` (OccupancyGrid), runs **A\*** on the grid in the `map` frame, publishes the plan on
`/nav2x/seed_path` for RViz, transforms it `map -> odom`, and sends it as **ONE `FollowPath` goal
whose end is the actual goal**, preempting on each new goal. Anti-churn: re-send only on goal
change, or after `MIN_RESEND_DT` (2.0 s) when the replan diverges (`DIVERGE_M` 0.3) or the robot
drifts off the sent path (`DRIFT_M` 0.3). Also: `OCC_THRESH` 50, `INFLATE_CELLS` 2, `SNAP_CELLS` 6.

**Click goal:** `nav2x_click_goal.py` (sim, `use_sim_time` hardcoded True) and `nav2r_click_goal.py`
(hardware, `USE_SIM_TIME` env, default false). Both subscribe **`/clicked_point`** — RViz's
**"Publish Point"** toolbar tool, *not* the 2D-Goal-Pose tool — and republish to `/way_point` in the
`map` frame, TF-transforming if the click arrives in another frame. Env: `CLICK_TOPIC`,
`WAYPOINT_TOPIC`, `MAP_FRAME`.

`nav2x_mppi2.yaml`:
- `controller_server`: `use_sim_time: True`, `controller_frequency: 20.0`, `odom_topic: /Spot/odometry`,
  goal tolerance xy 0.35 / yaw 3.15 (i.e. yaw ignored), `failure_tolerance: 0.5`.
- `FollowPath` = `nav2_mppi_controller::MPPIController`, `motion_model: "Omni"`, `vx_max 0.30`,
  `vx_min -0.15`, `vy_max 0.2`, `wz_max 0.4`, 56 steps x 0.05 s, batch 2000. Critics: Constraint,
  Cost (`consider_footprint: true`), Goal, GoalAngle, PathAlign (weight 16), PathFollow (10),
  PathAngle, PreferForward. Note the upstream misspelling `AckermannConstrains` is preserved —
  leave it.
- `local_costmap` only: rolling 6x6 m @ 0.05, `global_frame: odom`, `robot_base_frame: base_link`,
  footprint `[[0.48,0.18],[0.48,-0.18],[-0.48,-0.18],[-0.48,0.18]]`, plugins
  `static_layer` (from **`/map`**, `map_subscribe_transient_local: True`) + `obstacle_layer`
  (source **`/scan`**, LaserScan, `observation_persistence: 3.0`) + `inflation_layer` (0.40 / 3.0).

### 2.3 The hardware chain (`nav2r_*`) — what it adds over Webots

`run_nav2_real.sh` (9 KB) documents the real-robot topology and, critically, **how `/scan` is
produced**, which Webots got for free:

```
/velodyne_points --> pointcloud_to_laserscan --> /scan --> nav_safety front gate
                                                       --> MPPI obstacle_layer
```
with `SCAN_SOURCE` selectable: `velodyne` (lidar only), a merged variant via `nav2r_cloud_merge.py`
(velodyne + 5 depth cams -> one instantaneous cloud in `spot/body` -> `/scan`; odom-drift-immune,
catches low obstacles the VLP-16's ~1.9 m near-blind disk misses), or `none` (standing test — with
no `/scan` producer **`nav_safety` fail-safe freezes all forward motion**).

It also carries a **stale-publisher sweep** by cmdline pattern before starting, after a session
where 5 merge instances plus a day-1 `pointcloud_to_laserscan` were co-publishing `/scan` and
producing phantom obstacles. Reuse that sweep verbatim in the Isaac variant.

Other hardware files in `/root/`: `nav2r_goal_relay.py` (17.5 KB), `nav2r_cap_floor.py`,
`nav2r_forensics.py`, `nav2r_ledger.py`, `nav2r_click_goal.py`, `nav2r_cloud_merge.py`,
`nav2r_mppi.yaml`, `stop_nav2_real.sh`, `nvblox_live_v2.py`, `fastdds_udp_only.xml`,
`fastdds_largemsg.xml`.

`nav_safety.py` parameter defaults: `cmd_input_topic '/nav_cmd_vel'`, `cmd_output_topic '/cmd_vel'`,
`scan_topic '/scan'`, `odom_topic '/Spot/odometry'`, `linear_cap 0.15` (env `NAV_LIN_CAP` overrides),
`angular_cap 0.4`, `front_gate 0.5`, `scan_timeout 1.0`, `stuck_timeout 6.0`, `command_timeout 0.6`.

### 2.4 The 8 PROTECTED files (never edit; wrap or vary)
`nvblox_live.py`, `run_nvblox_live_robot.sh`, `cmu_nav_bridge.py`, `run_cmu_nav_real.sh`,
`nav_safety.py`, `nvblox_explorer.py`, `nav_nvblox.rviz`, `stop_forensics.py`.

---

## 3. Frame and topic reconciliation

### 3.1 Frames

| Frame | Isaac today | Webots harness | Hardware | Verdict |
|---|---|---|---|---|
| world | *(none)* | `map` (rtabmap) | `map` (rtabmap) | **gap** — add static identity `map->odom` |
| odom | `odom` (ground truth) | `odom` | `odom` | match |
| body | `base_link` | `base_link` | `spot/body` | Isaac matches **Webots**; use Webots values, not hardware ones |
| lidar | `velodyne` | `Velodyne_Puck` | `spot/velodyne` | Isaac name is fine; nothing downstream hardcodes it |
| cameras | *(none)* | 5 Webots RangeFinder frames | 5 BD cam frames | **gap** |

The full Isaac TF tree after the port must be:
`map -(static identity)-> odom -(ground truth)-> base_link -> {velodyne, 5 camera optical frames}`.

### 3.2 Topics

| Consumer expects | Isaac publishes | Action |
|---|---|---|
| `/Spot/Velodyne_Puck/point_cloud` | same | none |
| `/clock` | `/clock` | set `use_sim_time:=true` on **every** node |
| `/cmd_vel` (Twist in) | `/cmd_vel` | none — `nav_safety` is the sole writer |
| `/Spot/odometry` (MPPI `odom_topic`, `nav_safety`, nvblox yaw gate) | `/odom` | set the three params to `/odom` (cleanest), or remap in the sim driver |
| `/scan` (nav_safety gate + obstacle_layer) | — | **gap** — run `pointcloud_to_laserscan` off the lidar cloud |
| `/Spot/depth/{front_left,front_right,left,right,back}/image` + `camera_info` | — | **gap** — create 5 RTX cameras |
| `/map` (OccupancyGrid, transient-local) | — | produced by nvblox once cameras exist |

---

## 4. Gap list

**G1 — Five body depth cameras (the only real engineering).** `spot_lidar_ros2.py` creates zero
cameras. Needed under `/World/Spot/body`: 5 `Camera` prims, each with a render product and an
`isaacsim.ros2.bridge.ROS2CameraHelper` publishing `type=depth` **and** a second helper publishing
`camera_info`, plus TF `base_link -> <cam>_optical`. Isaac's depth output is `32FC1` in metres,
which `nvblox_live.py` already handles (the Webots RangeFinders were 32FC1 too) — so **do not** set
`depth_scale`. Layout mirroring Webots/real Spot: front-left and front-right angled down and
forward, left and right on the flanks, back to the rear. Exact Webots extrinsics were not
recoverable from disk in this pass; propose deriving them from the Spot USD body dimensions and
tuning against a floor-coverage check rather than guessing numbers into the code.
Keep resolution low (e.g. 320x240) and use the helper's frame-skip — 5 RTX cameras plus an RTX
lidar on a 12 GB laptop GPU is the main throughput risk.

**G2 — No `map -> odom`.** Use the proven static identity publisher from `run_tare_nav2_isaac.sh`.
Isaac odom is ground truth, so **rtabmap is not needed in sim** — this deletes a whole subsystem
(and with it the Webots depth-cam-subscription-cycling hazard). Keep rtabmap as a fallback only if
a later stage wants loop-closure realism.

**G3 — No `/scan`.** Run `pointcloud_to_laserscan` on `/Spot/Velodyne_Puck/point_cloud`
(target frame `base_link`), copying the parameter block from `run_nav2_real.sh` lines ~116-131.
Without it `nav_safety` freezes forward motion by design, and the MPPI obstacle layer is blind.
The `nav2r_cloud_merge.py` merged-cloud variant is a later refinement, not needed for click-nav.

**G4 — Odometry topic name.** Three consumers hardcode `/Spot/odometry`: `nav2x_mppi2.yaml`
(`odom_topic`), `nav_safety.py` (`-p odom_topic`), and the nvblox yaw gate
(`-p yaw_gate_odom_topic`). Point all three at `/odom`. `nav_safety.py` is PROTECTED but takes it
as a parameter, so this is a launch-line change only.

**G5 — Sim time everywhere.** `/clock` is published. Every node needs `use_sim_time:=true`:
nvblox (`USE_SIM_TIME` env in its launcher), explorer, `nav_safety`, `controller_server` (already
`True` in the yaml), lifecycle manager, goal relay, click-goal (`nav2x_click_goal.py` hardcodes
True — good), the static TF publisher, and `pointcloud_to_laserscan`. A single node on wall clock
will silently stall TF lookups.

**G6 — FastDDS profile conflict.** The Isaac container needs `fastdds_udp_only.xml`
(private `/dev/shm` blocks cross-container SHM). But `run_map_real.sh`, `nav2x_spot3.sh` and
`run_rtabmap_webots.sh` all default `FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_largemsg.xml`.
Every sim-variant launcher must export `/root/fastdds_udp_only.xml` instead.
**Caveat worth measuring at S1:** udp_only sets `maxMessageSize 65500` with 16 MB socket buffers and
no SHM, and a VLP-16 `PointCloud2` is roughly 0.5 MB per scan — this is exactly the loopback
large-message drop regime. Verify host `net.core.rmem_max` is at least 16 MB and check
`ros2 topic hz` **on the consumer side**, not the publisher's.

**G7 — No run wrapper for the current sim configuration.** `SPOT_POLICY_PT` and `SPOT_ENV_USD` are
being passed by hand. Ship a `run_isaac_spot_stack.sh` in `spot_isaac/` that copies the driver in
and launches with `SPOT_POLICY_PT=/isaac-sim/policy_stage1d.pt`, `SPOT_ENV_USD=/isaac-sim/ramp_world.usd`,
the humble bridge `LD_LIBRARY_PATH`, `ROS_DOMAIN_ID=0`, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`.
Also strip the stale "HARD BLOCKER / downgrade the driver" banner from `run_isaac_spot.sh` — the
driver issue was fixed by the 590.48.01 downgrade and the comment will mislead the next reader.

**G8 — RViz click path.** `isaac_explore.rviz` is TARE-era. Need a config with `/map`,
`/nav2x/seed_path`, TF, the lidar cloud, the nvblox mesh cloud, and the **Publish Point** tool
active (goals enter on `/clicked_point`, not `/goal_pose`). `nav_nvblox.rviz` is PROTECTED — copy
it to a new name rather than editing.

**G9 — Frame/param sweep for the sim variants.** `fr_base_frame` must be `base_link` (Webots
value), not `spot/body` (hardware value). `target_frame` `odom`, `map_frame` `map`.

**G10 — World choice.** `ramp_world.usd` for the first mapping and click-nav integration
(bounded, has walls, documented). `dune_world.usd` is open terrain — keep it for gait and later
explorer work.

---

## 5. Staged plan

Each stage has a **gate** that must pass before the next starts. Every stage ends with a
**publisher audit** (`ros2 topic info -v` on `/cmd_vel`, `/scan`, `/map`) — the multi-publisher
leak has bitten this project repeatedly, most expensively as phantom obstacles from five
co-publishing `/scan` producers.

### S0 — Baseline restart (no new code except the wrapper)
Write `spot_isaac/run_isaac_spot_stack.sh` (G7), `docker cp` the driver, launch with stage-1d on
`ramp_world`. From `spot_container` with `fastdds_udp_only.xml`, verify the existing four outputs.

**Gate S0:** `ros2 topic hz /Spot/Velodyne_Puck/point_cloud` steady (measured in `spot_container`);
`/clock` advancing; `tf2_echo odom base_link` moving under a manual `/cmd_vel` publish;
`/odom` non-zero. Confirms G6 large-message health before anything depends on it.
*Reuses:* `run_isaac_spot.sh` launch stanza, `run_surrogate_direct_ascent.sh` env pattern.

### S1 — Sensors: 5 depth cameras (G1)
Add camera creation + `ROS2CameraHelper` depth and camera_info publishers + camera TF to
`spot_lidar_ros2.py` (back it up as `.pre-depthcams` first, matching the project's convention).
Publish under the Webots names so nothing downstream changes:
`/Spot/depth/{front_left,front_right,left,right,back}/image` and matching `.../camera_info`.

**Gate S1:** all 5 depth `Image` topics **and** all 5 `camera_info` topics present; `ros2 topic hz`
>= 5 Hz each **while teleop-walking** (not just standing); `tf2_echo base_link <cam>_optical`
resolves for all 5; sim step rate has not collapsed (compare frame-time in the log against S0).
If throughput is the binding constraint, drop resolution before dropping cameras.
*New:* camera block in the driver, `run_isaac_spot_stack.sh` update. *Reuses:* nothing.

### S2 — Mapping: cameras-only nvblox (G2, G3, G4, G5, G6, G9)
Start, in order: static identity `map->odom`; `pointcloud_to_laserscan` -> `/scan`; then a new
`run_map_isaac.sh` (a **variant** of `run_map_real.sh`, which is not protected but is hardware-shaped)
calling the PROTECTED `run_nvblox_live_robot.sh` with `USE_SIM_TIME=true`,
`cloud_topic:=/nolidar_disabled`, the 5 depth topics, `target_frame:=odom`, `map_frame:=map`,
`fr_base_frame:=base_link`, `yaw_gate_odom_topic:=/odom`, `costmap_period:=2.0`, `map_res:=0.05`.
Drive a short teleop loop.

**Gate S2:** nvblox log shows `depth CAMERA fusion ON`; `/map` publishing as transient-local with a
`map` frame_id; free-cell count grows monotonically over a ~2-minute loop; walls of `ramp_world`
appear as occupied and the floor as free; **no lidar points in the TSDF** (cameras-only holds);
`floor_quality_check.py` (`realbot_port/`) or `nav2x_mapprobe.py` gives a clean floor.
*Reuses:* `run_nvblox_live_robot.sh` (protected, unmodified), `nav2x_mapprobe.py`,
`nav2x_costmapcheck.py`, `floor_quality_check.py`. *New:* `run_map_isaac.sh`, the static TF and
p2l stanzas (lifted from `run_tare_nav2_isaac.sh` and `run_nav2_real.sh` respectively).

### S3 — Click-nav: MPPI on a clicked goal — **the user-confirmation milestone**
New `nav2x_isaac.sh`, structurally `nav2x_spot3.sh` with `SKIP_EXPLORER=1`, minus rtabmap, plus the
S2 pieces: `nav_safety.py` (`cmd_input_topic:=/cmu_cmd_vel`, `cmd_output_topic:=/cmd_vel`,
`scan_topic:=/scan`, `odom_topic:=/odom`, caps 0.30/0.4) -> `controller_server`
(`--params-file` a new `nav2x_isaac_mppi.yaml` = `nav2x_mppi2.yaml` with `odom_topic: /odom`,
`-r cmd_vel:=/cmu_cmd_vel`) -> `nav2_lifecycle_manager` (controller_server only) ->
`nav2x_goal_relay2.py` (`TARGET_FRAME=odom BASE_FRAME=base_link MAP_FRAME=map`) ->
`nav2x_click_goal.py`. RViz with the new config (G8).

**Gate S3:** click a reachable point with **Publish Point**; `/nav2x/seed_path` appears in RViz as
an A\* path around obstacles; the robot drives it and settle-stops inside `ARRIVE_RADIUS` (0.35 m);
`/cmd_vel` has exactly **one** publisher (`nav_safety`) throughout; no oscillation between
`nav_safety` and MPPI; repeat for 4 goals including one requiring a turn > 90 degrees. Then hand to
the user for confirmation.
*Reuses:* `nav2x_goal_relay2.py`, `nav2x_click_goal.py`, `nav_safety.py` (protected),
`nav2x_stop.sh` / `nav2x_stop_forensics.py` for teardown. *New:* `nav2x_isaac.sh`,
`nav2x_isaac_mppi.yaml`, `nav2x_isaac.rviz`.

### S4 — Explorer (only after the user confirms S3)
Drop `SKIP_EXPLORER=1` and add `nvblox_explorer.py` (PROTECTED) with `world_frame:=map`,
`base_frame:=base_link`, `use_sim_time:=true`, plus `frontier_period:=1.0` on nvblox. Then tune.
**Gate S4:** goals are outward (not the robot's own position), coverage grows, `wgf_validate.py`
clean. Benchmarks from Webots (support 15,750 / walkable 14,024) are **not** comparable across a
different world — set a fresh `ramp_world` baseline instead of chasing the old numbers.

---

## 6. Risks

1. **RTX throughput (highest).** 5 depth cameras + 1 RTX lidar on a 12 GB Blackwell laptop GPU.
   Mitigation: low resolution, frame-skip on the camera helpers, measure sim step rate at S1 before
   building on it. This is the risk most likely to force a design change.
2. **UDP-only vs. large messages (G6).** The two known-good configurations conflict: cross-container
   needs udp_only, big clouds historically needed the SHM profile. The udp_only profile's 16 MB
   buffers are the intended mitigation but were validated for the M1-era lidar, not for 5 camera
   streams on top. Measure consumer-side `hz`, and if depth images drop, reduce resolution before
   touching the transport.
3. **Sim lidar corrupts the TSDF under motion.** Standing rule from Webots: cameras-only nvblox.
   Isaac's RTX lidar is a different sensor model and *might* behave, but do not test that during
   bring-up — keep `cloud_topic:=/nolidar_disabled` through S3 and revisit only as a deliberate
   experiment.
4. **Multi-publisher leakage.** Endemic to this project (phantom `/scan` obstacles; nvblox must be
   the sole `/map` publisher for Nav2). Every stage gate includes a publisher audit, and every
   launcher must carry the cmdline-pattern sweep from `run_nav2_real.sh`.
5. **`pkill -f` self-kill.** Any teardown script that greps its own cmdline kills its own shell and
   leaves stale output — the documented cause of at least one misdiagnosis. Run stop scripts from a
   **file** (as `teardown_m3.sh` and `reseed_tare.sh` already do), never inline in `bash -lc`.
6. **`/isaac-sim` is not bind-mounted.** Never `docker rm` the `isaac-sim` container; every driver
   change is a `docker cp`. A recreated container also pays a ~50-minute cold shader compile.
7. **Sustained yaw destabilised the gait (> 20 s)** under the old stock policy. Stage-1d may differ,
   but the MPPI config already caps `wz_max` at 0.4 and ignores goal yaw (`yaw_goal_tolerance: 3.15`),
   which structurally avoids the long-spin case. Watch for it at S3 rather than assuming it is gone.
8. **Stale documentation.** `run_isaac_spot.sh` still carries a large "HARD BLOCKER — downgrade the
   driver" banner that no longer applies; `isaac_explore.rviz` and the whole `run_tare_nav2_*` family
   describe the abandoned TARE branch. Fix the banner early so the next agent is not misled.

---

## 7. Recommended start

**S0, then S1.** The first implementation agent should own `spot_lidar_ros2.py` end to end: write
the run wrapper (G7), re-establish the baseline (S0 gate), then add the 5 depth cameras with
`camera_info` and TF (S1 gate). That single file is the entire critical path — S2 and S3 are
configuration of components that already exist and are already proven, and neither can start until
depth topics are live.

Two decisions to bank before writing code: **no rtabmap in sim** (static identity `map->odom`), and
**`ramp_world` as the integration world**.

---

## 8. S0 / S1 results — implemented and measured, 2026-07-29

Owner: Isaac-side sensor agent. Sim left **running and healthy** on the final S1 config for the
S2 agent to take over. Nothing was `docker rm`-ed; `/isaac-sim` writable layer intact.

### 8.1 What was built

| File | Host | Container | md5 (identical both sides) |
|---|---|---|---|
| `run_isaac_stack.sh` **(new, G7)** | `~/Code/Projects/master_project/spot_isaac/` | `/isaac-sim/` | `3064d1566a674a255d79c3adac979eb9` |
| `spot_lidar_ros2.py` **(edited, G1)** | same dir | `/isaac-sim/` | `c726f2a554db543dc4d81a0d7f36fbd5` |
| `spot_lidar_ros2.py.pre-cams` (backup) | same dir | `/isaac-sim/` | `7935d75e14259ac878a6cf76a555d6f1` |

`run_isaac_stack.sh [run|stop|status]` closes G7. It docker-cp's the driver in, sweeps stale sim
processes **by verified PID**, and launches detached with `SPOT_POLICY_PT=/isaac-sim/policy_stage1d.pt`,
`SPOT_ENV_USD=/isaac-sim/ramp_world.usd`, `DISPLAY=:1`, `SPOT_HEADLESS=0`,
`SPOT_LIDAR_CONFIG=Velodyne_VLP16`, `ROS_DOMAIN_ID=0`, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`,
`FASTRTPS_DEFAULT_PROFILES_FILE=/isaac-sim/fastdds_udp_only.xml`, humble bridge on
`LD_LIBRARY_PATH`, logging to `/isaac-sim/spot_stack_<ts>.log`. All parameters are env-overridable.

**Reusable trick for the self-kill trap (risk 5):** every in-container step runs as
`docker exec -i <c> bash -s <<'EOF'`. The container shell's argv is literally `bash -s`, so a
`/proc/*/cmdline` scan for the driver name cannot match the scanning shell. No `pkill -f` anywhere.
(Corollary learned the hard way: **`bash -s` without `-i` silently does nothing** — stdin never
reaches the container and the command reports a false negative.)

### 8.2 Depth camera implementation

Five `UsdGeom.Camera` prims under `/World/Spot/body/depth_<name>`, each with its own render product,
a `ROS2CameraHelper` (`type=depth`), a `ROS2CameraInfoHelper`, and a `ROS2PublishRawTransformTree`
for `base_link -> <name>_optical`. Output is **`32FC1` in metres** — `depth_scale` must stay unset
downstream, exactly as with the Webots RangeFinders.

Frame convention: the TF carries the ROS optical rotation (`+Z` view direction, `+X` image-right,
`+Y` image-down), and the camera *prim* carries that same rotation composed with a 180 deg roll
about X, because USD cameras look down local `-Z` with `+Y` up. Verified offline (view direction,
down-vector and level-horizon assertions on all five) before launch.

**Extrinsics** (`base_link`, X forward / Y left / Z up; measured back out of `tf2_echo`):

| cam | translation (m) | yaw (deg) | pitch down (deg) | `base_link -> <cam>_optical` RPY (deg) |
|---|---|---|---|---|
| `front_left`  | `[ 0.440,  0.075, 0.020]` | +30 | 30 | `[-120,  0,  -60]` |
| `front_right` | `[ 0.440, -0.075, 0.020]` | -30 | 30 | `[-120,  0, -120]` |
| `left`        | `[ 0.030,  0.110, 0.020]` | +90 | 25 | `[-115,  0,    0]` |
| `right`       | `[ 0.030, -0.110, 0.020]` | -90 | 25 | `[-115,  0, -180]` |
| `back`        | `[-0.440,  0.000, 0.020]` | 180 | 25 | `[-115,  0,   90]` |

The real robot's front pair is additionally rolled ~90 deg (portrait). That is deliberately **not**
reproduced: it buys nothing for TSDF fusion and makes the TF/coverage check harder to read.

**Optics:** 320x240, HFOV 87.0 deg, VFOV 70.9 deg, `fx = fy = 168.60`, `cx = 160`, `cy = 120`,
`plumb_bob` (zero coefficients), clipping range 0.05 - 12 m (straddles nvblox's
`depth_cam_min_range` 0.3 / `depth_cam_max_range` 3.0 so the clip never truncates a usable return).

**New env knobs:** `SPOT_DEPTH_CAMS` (1), `SPOT_DEPTH_RES` (`320x240`), `SPOT_DEPTH_SKIP` (2),
`SPOT_DEPTH_HFOV` (87.0), `SPOT_DEPTH_NS` (`/Spot/depth`).

### 8.3 The string S2 needs

```
DEPTH_CAM_TOPICS=/Spot/depth/front_left/image,/Spot/depth/front_right/image,/Spot/depth/left/image,/Spot/depth/right/image,/Spot/depth/back/image
```

`camera_info` is the sibling topic in each case (`/Spot/depth/<cam>/camera_info`); optical frames are
`<cam>_optical`. The driver prints this exact string as `DEPTH_CAM_TOPICS=` on every boot.

### 8.4 Measured rates (all consumer-side, in `spot_container`, udp_only profile)

| Signal | S0 baseline (no cams) | S1 final, standing | S1 final, walking |
|---|---|---|---|
| `/clock` (= render step rate) | **45.4 Hz** | 29.3 Hz | 30.6 Hz |
| `/odom` | 45.0 Hz | — | — |
| `/tf` | 95.7 Hz (2 tf) | — | ~300 Hz (7 tf) |
| lidar `point_cloud` | **3.59 Hz**, 0.69 MB/msg, 2.47 MB/s | — | **1.9 - 2.7 Hz** |
| 5x depth `image` | n/a | — | **8.43 - 9.02 Hz** |
| 5x `camera_info` | n/a | — | **8.34 - 8.57 Hz** |

Resolution A/B (both walking), which is why 320x240 is the shipped default:

| config | `/clock` | depth hz | lidar hz | VFOV |
|---|---|---|---|---|
| 424x240, skip 3 | 24.9 Hz | 5.23 - 6.41 | 1.82 | 56.5 deg |
| **320x240, skip 2** | **30.6 - 34.2 Hz** | **8.4 - 11.6** | **1.9 - 2.7** | **70.9 deg** |

320x240 wins on every axis at once: fewer pixels, higher render rate, double the depth-rate margin,
*and* a wider vertical field — which is the entire reason these cameras exist (filling the VLP-16's
~1.9 m near-blind floor disk). Run-to-run variance on `/clock` is real (30.6 vs 34.2 across two runs
of the same config); treat these as ranges, not constants.

### 8.5 Gates

**S0 — PASS.** All four baseline outputs alive cross-container. `/clock` 45.4 Hz advancing; `/odom`
45.0 Hz with non-zero pose; TF `odom->base_link` and `base_link->velodyne` both resolve; lidar
3.59 Hz steady. Drive test: 15 s at `linear.x 0.5` walked **4.51 m** (0.30 m/s effective — the gait,
not the sim, is the limit), then stopped dead on an explicit zero Twist.

**S1 — PASS.** All 5 depth `Image` **and** all 5 `camera_info` topics present and **>= 8.3 Hz while
walking** (gate was >= 5 Hz), measured with a subscriber attached during a continuous circle
(`linear.x 0.35`, `angular.z ±0.12`). All five `base_link -> <cam>_optical` TFs resolve, and the full
`odom -> base_link -> back_optical` chain resolves. Payload verified: `32FC1`, 240x320, `step 1280`
(= 4 B/px), `frame_id` matching the camera, values in metres (median 0.99 - 1.27 m, min 0.07 - 0.47,
max at the 12 m far clip, 91 - 100 % valid pixels). Render rate did **not** collapse — it fell from
45.4 to ~30 Hz (real-time factor ~0.5), which is a real cost but leaves the sim comfortably usable.

**Publisher audit:** `/cmd_vel` 0 (nothing driving), `/odom` 1, `/clock` 1, lidar 1, each depth image
1, `/tf` 7 — the 7 raw-transform OmniGraph nodes (`odom->base_link`, `base_link->velodyne`, 5 cams),
all from the single sim process. No leakage. Zero `Traceback`/`[Error]` lines in the boot log.

### 8.6 Notes and cautions for S2

1. **Lidar rate is the real casualty.** 3.59 Hz standing at S0 -> 1.9 - 2.7 Hz walking with cameras.
   Since `/scan` (G3) is derived from this cloud and feeds *both* `nav_safety`'s front gate and the
   MPPI obstacle layer, S3 will be reacting to obstacles at ~2 Hz. Set
   `observation_persistence` generously and expect the front gate to feel sluggish. If it bites,
   the lever is `SPOT_DEPTH_RES` (or `SPOT_DEPTH_CAMS=0` to isolate).
2. **The 3.59 Hz baseline is a source rate, not packet loss.** The VLP-16 profile asks for
   `scanRateBaseHz 10.0`, but intervals were tight and unimodal (min 0.229 / max 0.316 / std 0.019 s)
   with every message a complete 28.8k-point scan at a constant 0.69 MB — a dropping UDP path would
   show multi-modal gaps at multiples of the base period. The RTX full-scan assembly is the limit.
   **G6's large-message risk did not materialise**, despite host `net.core.rmem_max` being
   **4 MB, not the 16 MB the udp_only profile requests** (the kernel silently caps it). Worth
   re-checking if S2 adds load; raising it needs root.
3. **The flank cameras see Spot's own legs.** `left`/`right` sit at x=0.03, mid-body, where the legs
   swing; minimum returns of 0.065 / 0.096 m are the robot itself. nvblox's `depth_cam_min_range`
   0.3 filters most of it, but returns in 0.3 - 0.6 m may still be leg. Same situation as the real
   robot and Webots. If the TSDF grows a phantom column at the robot, this is the first suspect.
4. **`use_sim_time:=true` everywhere still applies (G5).** All measurements above were taken with it.
5. The `/tf` publisher count is now 7, not 2. Any future audit that asserts "2 publishers on /tf" is
   stale.

## 9. S2 / S3 results — implemented and measured, 2026-07-29

Owner: mapping + click-nav agent. The Isaac sim was **never restarted** — the whole stage ran
against the S1 session (`spot_lidar_ros2.py` PID 345848 in `isaac-sim`). All nodes below live in
`spot_container`. No protected file was edited.

### 9.1 The headline

S2 **PASSES**. S3 **PASSES**, but only after three sim-specific defects were found and worked
around — none of which existed on hardware or in Webots, and two of which are properties of the
Isaac side rather than of the nav stack:

| # | Defect | Effect if unfixed | Fix (all new files, nothing protected touched) |
|---|---|---|---|
| 1 | `frontier_period=0` also disables the **support surface** | floor-relative costmap band silently falls back to a fixed z slice (`known-floor=0/18705`); ramps would read wrong | `FRONTIER_PERIOD=1.0` in `run_map_sim.sh` |
| 2 | Isaac `/odom` `twist.twist` is **identically zero** | `nav_safety` stuck watchdog aborts EVERY goal ~every 6 s; MPPI plans every rollout from rest | `odom_vel_shim.py` -> `/odom_vel` |
| 3 | stage-1d policy will not walk on a **pure-straight** or **slow** command | robot stalls ~1.2 m short of every goal | `cmd_gait_bias.py` (yaw floor) + `nav2r_cap_floor` (linear floor 0.25) |

### 9.2 Defect 2 — Isaac `/odom` carries no velocity (Isaac-side bug, worth fixing at source)

`spot_lidar_ros2.py` **does** compute body-frame velocities (lines ~553-577) and calls
`self._odom_lin.set(...)` / `self._odom_ang.set(...)`. But that whole block sits inside a
`try: ... except: pass`, and `self._prev_pos = pos` is the LAST statement in the `try`. If any
statement in the velocity/quaternion section raises even once, `_prev_pos` is never assigned, so
it stays `None` forever, the velocity branch is never entered again, and `twist.twist` stays at
its zero default — while pose keeps publishing correctly, because those `set()` calls happen
*before* the throwing line. That is exactly the observed signature: perfect pose, permanently
zero twist.

Two consumers read that field and both fail silently on it:
* `nav_safety.py:126` — `_odom_speed = hypot(twist.linear.x, twist.linear.y)`. Reading ~0 while
  commanding motion trips the stuck watchdog: **7 STUCK events, goal 1 walked 1.64 m of 4.47 m**.
* `controller_server` `odom_topic` — MPPI's current-velocity feedback.

`odom_vel_shim.py` republishes `/odom` as `/odom_vel` with a pose-differenced, body-frame twist
(EMA alpha 0.3). Disabling the watchdog was rejected: it is a real safety function, and with the
shim it correctly reported 0 stuck events across all passing goals. **Recommend fixing
`spot_lidar_ros2.py` at source** (narrow the `except`, or move `_prev_pos = pos` out of the
`try`) and then deleting the shim.

### 9.3 Defect 3 — the stage-1d policy is gated on the ANGULAR channel

This is the load-bearing discovery of the stage, and it is a property of the trained policy.
Open-loop `/cmd_vel` measurements (`drive_sim.py`, 12 s per segment, `LIN_SCALE=ANG_SCALE=1.0`):

| commanded vx | commanded wz | displacement / 12 s | effective |
|---|---|---|---|
| 0.30 | 0.00 | **0.00 m** (from standstill) | no gait at all |
| 0.06 / 0.10 / 0.14 / 0.18 | 0.00 | 0.00 / 0.02 / 0.03 / 0.03 m | no gait |
| 0.25 | 0.00 | 0.22 m | 0.02 m/s |
| 0.20 | 0.00 | 0.23 m (already walking) | 0.02 m/s |
| 0.20 | 0.15 | **1.07 m** | walks, but turns hard |
| **0.25** | **0.04** | **2.13 m** | **0.18 m/s** |
| 0.25 | 0.08 | 2.02 m | 0.17 m/s |

So the linear magnitude alone never initiates a gait — **a non-zero yaw command does**, and
`wz` as small as 0.04 rad/s suffices. Both channels have a floor: `vx=0.15, wz=0.06` still
produced no motion, so a linear floor is needed as well.

This is why the very first teleop segment of the S2 loop (`vx=0.30, wz=0`, 17 s) moved the robot
zero metres while every later segment worked — each later segment followed a yaw command.

Fix = two nodes in series between MPPI and `nav_safety`:
* `nav2r_cap_floor.py` (existing hardware file, unmodified) with `LIN_FLOOR=0.25` — MPPI's raw
  final-approach command was 0.078 m/s, below the walking threshold.
* `cmd_gait_bias.py` (new) — guarantees `|wz| >= 0.06` whenever a linear command is active,
  alternating sign every 1.5 s and steering the *integral* of injected yaw back to zero so the
  robot weaves gently (~±5°) instead of spiralling. Measured residual injected yaw: −0.01 rad.

**Cost:** weave. `yaw_flips/m` is 2.5-5.6 versus 0.35-0.44 for the hardware MPPI A/B. The
dither is the dominant contributor (a flip every 1.5 s at 0.28 m/s is ~2.4 flips/m on its own).
Tuning lever if this matters: raise `WZ_HOLD_S` (fewer, larger excursions) or lower `WZ_MIN`
toward the measured-sufficient 0.04.

### 9.4 What runs where

Mapping (`run_map_sim.sh`, PREFIX `s2map1`), started first and left running:

| node | what |
|---|---|
| `static_transform_publisher` | identity `map -> odom`, `use_sim_time:=true`. No rtabmap in sim. |
| `run_nvblox_live_robot_v2.sh` -> `nvblox_live_v2.py` | CAMERAS-ONLY (`cloud_topic:=/nolidar_disabled`), 5 depth cams, floor-relative band |

Nav chain (`nav2x_isaac.sh`, PREFIX `nav3e` — the live one). `nav_safety` is the sole `/cmd_vel` publisher:

```
/Spot/Velodyne_Puck/point_cloud --p2l--> /scan --> nav_safety front gate
                                              \-> MPPI obstacle_layer
/odom --odom_vel_shim--> /odom_vel  (nav_safety watchdog + MPPI velocity feedback)
rviz "Publish Point" -> /clicked_point --nav2x_click_goal--> /way_point
/way_point --nav2x_goal_relay2 (A* on nvblox /map)--> ONE FollowPath goal
   --> MPPI controller_server --> /nav2x_ctrl_cmd
   --> nav2r_cap_floor  (cap 0.30/0.4, floor x 0.25 / y 0.15) --> /nav2x_capped_cmd
   --> cmd_gait_bias    (|wz| >= 0.06 when moving)            --> /cmu_cmd_vel
   --> nav_safety       (PROTECTED, sole owner)               --> /cmd_vel
```

### 9.5 Files created (all in `spot_container:/root/`, none protected)

| file | role |
|---|---|
| `run_map_sim.sh` | S2 mapper launcher (variant of `run_map_real.sh`) |
| `stop_map_sim.sh` | tears down S2 by exact recorded PID |
| `nav2x_isaac.sh` | S3 nav chain (variant of `nav2x_spot3.sh`) |
| `nav2x_isaac_mppi.yaml` | variant of `nav2x_mppi2.yaml`: `odom_topic: /odom_vel`, `observation_persistence` 3.0 -> 6.0 |
| `odom_vel_shim.py` | fills the missing odom twist |
| `cmd_gait_bias.py` | angular floor for the gait |
| `nav_nvblox_isaac.rviz` | user click interface (variant of PROTECTED `nav_nvblox.rviz`) |
| `drive_sim.py`, `nav_goal_test.py`, `map_render_sim.py` | measurement harnesses |

### 9.6 S2 gate — PASS

| check | result |
|---|---|
| camera fusion active | `depth CAMERA fusion ON: 5 cam(s)`, all 5 sensors built 320x240 fx=fy=168.6 |
| no lidar in TSDF | `topic=/nolidar_disabled`; mesh frames counted are `(N cam)` only |
| `/map` transient-local, ONE publisher | Durability TRANSIENT_LOCAL, `Publisher count: 1`, frame `map` |
| occupancy grows with coverage | 145x225 (18,705 cells) -> 305x249 (75,945); occ 1,219 -> 5,128; free 4,068 -> 40,194 |
| walls occupied | west courtyard wall x≈−16.3 and south wall y≈−16.3 render as continuous occupied lines |
| floor clean | **speckle cells (clusters of 1-6) = 0, i.e. 0.0% of occupied**; only 2 clusters, both >20 cells; churn 0.4% over 8 s |
| no phantom column at robot | occupancy 0.0% within 0.3 m, 0.0% within 0.6 m, 0.0% within 1.5 m of base_link |
| support surface present | `known-floor` 0 -> 48,444/75,945 once `FRONTIER_PERIOD=1.0` |

The only non-wall cluster in the early map was the authored `/World/SpawnMarker` sphere at
(−10, −11) — a real rendered prim with no collider, correctly mapped.

### 9.7 S3 gate — PASS

All goals published as `/clicked_point` in the `map` frame, i.e. exactly the user's RViz path.
`ARRIVE_RADIUS` / `xy_goal_tolerance` = 0.35 m.

Per-goal results. Goals 1a/1b are the diagnostic history that produced the fixes; the gate is
the final configuration (rows marked PASS below the rule).

| # | from | to | straight | walked | time | final err | flips/m | result |
|---|---|---|---|---|---|---|---|---|
| 1a | (−15.26, −13.34) | (−11.0, −12.0) | 4.47 m | 1.64 m | DNF | — | — | **FAIL** — 7 STUCK, zero odom twist |
| 1b | (−14.78, −13.14) | (−11.0, −12.0) | 3.95 m | 2.91 m | DNF | 1.27 m | — | **FAIL** — shim fixed STUCK, gait deadband stalled it |
| — | | | | | | | | *cap_floor 0.25 + gait_bias 0.06 added* |
| 1 | (−11.65, −10.93) | (−11.0, −12.0) | 1.25 m | 1.03 m | 5.6 s | **0.28 m** | 1.95 | **PASS** |
| A | (−11.07, −11.73) | (−6.0, −12.0) | 5.08 m | 5.02 m | 18.0 s | **0.27 m** | 5.58 | **PASS** (99% path efficiency) |
| B | (−6.26, −12.06) | (−9.0, −8.0) | 4.90 m | 5.21 m | 20.5 s | **0.24 m** | 2.50 | **PASS** — required a >90° turn |
| — | | | | | | | | *GoalCritic threshold 1.0 -> 0.4* |
| C | (−1.77, −8.96) | (3.5, −9.0) | 5.27 m | 5.84 m | 23.5 s | **0.27 m** | 5.82 | **PASS** |
| D | (3.38, −9.25) | (7.5, −7.6) | 4.44 m | 7.15 m | 25.6 s | **0.29 m** | 3.36 | **PASS** — routed around the RampC bay wall |
| E | (9.39, −8.42) | (6.2, −7.0) | 3.50 m | 4.27 m | 16.4 s | **0.33 m** | 0.94 | **PASS** |
| F | (6.11, −7.31) | (13.0, −7.0) | 6.89 m | — | DNF | — | — | **ramp climb NOT demonstrated** — see 9.8 |

6/6 non-ramp goals arrived inside the 0.35 m tolerance, **0 nav_safety STUCK events and 0 safety
stops** across all of them. (The live chain's log does contain 7 STUCK events; every one falls
between goal arrivals, during the two failed ramp-climb attempts where the robot was genuinely
pinned against the RampC curb — `cmd=0.300, odom=0.002`. Those are correct detections, not false
positives.) Speed 0.21-0.28 m/s (the 0.30 cap). No cmd flip-flopping beyond the
deliberate gait dither.

Two goals failed *before* the GoalCritic retune and are worth recording as the failure mode:
(−3.0, −7.5) was **inside** the lower building's south wall (the robot correctly circled at
1.24 m and never entered), and (−1.0, −9.5) deadlocked at 0.88 m — MPPI decelerated below
cap_floor's 0.02 epsilon, the robot could not creep, MPPI's progress_checker aborted the
FollowPath goal, and the relay's anti-churn did not re-send. Lowering
`GoalCritic.threshold_to_consider` 1.0 -> 0.4 keeps the command above the walking threshold all
the way into tolerance and fixed it.

### 9.8 Ramp: surface PASSES, autonomous climb NOT demonstrated

**The S2 ramp criterion passes.** `/map` sampled along the RampC centreline (y = −7.0; the
authored ramp is 12°, foot at x = 8.24, width 1.6 m), across ±0.3 m of width:

| x | 6.0-11.0 | 11.5-12.0 | 12.5+ |
|---|---|---|---|
| `/map` cell | **0 (FREE), 13/13 cells free** | 100 (occupied) | −1 (unobserved) |

So the ramp **surface reads as traversable floor, not as a wall** — which is exactly the job of
the floor-relative band, and the reason the v2 variant was chosen. The occupied band at
x = 11.5-12.0 is the landing pedestal rail at the crest.

The support surface confirms it is reconstructed at true *rising* height (475 points in the
corridor `|y+7| < 0.8`):

| x band | n | support z mean |
|---|---|---|
| 8-9 | 151 | 0.18 m |
| 9-10 | 120 | 0.31 m |
| 10-11 | 97 | 0.48 m |
| 11-12 | 27 | 0.63 m |

~0.15 m rise per metre of x, consistent with a 12° maximum incline carrying 1.0 m
slope-to-flat blends at foot and crest.

**But the robot did not climb it.** Given a goal at (13.0, −7.0) beyond the crest, it reached
the ramp corridor and then routed *around* the ramp on the flat — first to the south
(y = −8.42), then on a second attempt from a centred start to the north (y = −5.58) — ending at
z = 0.507 m, i.e. still at ground level, both times.

This is a **2.5D limitation, not a mapping failure**, and it matches the banked TARE finding.
`/map` is a single 2D occupancy grid: the ramp is free, and so is the flat ground beside it, so
A\* and MPPI have no reason to prefer the ramp — nothing in the costmap encodes that going
around does not gain height. Climbing needs either a goal the planner can only reach *via* the
ramp (i.e. the surrounding flat must be non-free), or height-aware planning. Recommend treating
autonomous ramp ascent as an S4+ item, not a click-nav one.

### 9.9 Known artifacts and cautions for S4

* **Weave.** `yaw_flips/m` 0.94-5.82 vs 0.35-0.44 for the hardware MPPI A/B. The gait dither is
  the dominant contributor (a sign flip every `WZ_HOLD_S`=1.5 s at ~0.28 m/s is ~2.4 flips/m by
  itself). Levers: raise `WZ_HOLD_S`, or lower `WZ_MIN` toward the measured-sufficient 0.04.
* **The sim clock runs slower than wall clock.** All `drive_sim.py` / `nav_goal_test.py`
  durations are SIM seconds; a 65 sim-second script took >140 wall seconds. Size wall-clock
  `timeout`s at roughly 2.5x the sim budget.
* **Goal publishing races DDS discovery.** A fresh publisher on `/clicked_point` must wait for
  `get_subscription_count() > 0` before publishing, or `nav2x_click_goal` never sees the goal
  and the relay silently keeps its previous one. RViz keeps a long-lived publisher so the user
  is not affected; automated harnesses are.
* **Sweep patterns must list every new node.** `cmd_gait_bias.py` was missing from the
  stale-chain sweep and three instances accumulated on `/cmu_cmd_vel` across restarts — the
  classic multi-publisher leak. Fixed; re-audit publisher counts after every restart.
* `/scan` is **2.09 Hz** (max gap 0.53 s). `nav_safety scan_timeout` is raised to 2.5 s and the
  MPPI obstacle layer's `observation_persistence` to 6.0 s to match.
* The `/World/SpawnMarker` sphere at (−10, −11) is mapped as an obstacle. It is a real rendered
  prim with **no collider**, so nav will avoid something the robot could physically walk through.

### 9.10 Left running at hand-off (all in `spot_container`; sim untouched in `isaac-sim`)

| PID | node | role |
|---|---|---|
| 2222 | `static_transform_publisher` | identity `map -> odom` |
| 2242 | `nvblox_live_v2.py` (venv) | cameras-only mapper, `/map` |
| 9030 | `odom_vel_shim.py` | `/odom` -> `/odom_vel` |
| 9048 | `pointcloud_to_laserscan_node` | lidar -> `/scan` |
| 9062 | `nav_safety.py` | PROTECTED, sole `/cmd_vel` publisher |
| 9077 | `controller_server` | MPPI -> `/nav2x_ctrl_cmd` |
| 9078 | `lifecycle_manager` | activates `controller_server` |
| 9112 | `nav2r_cap_floor.py` | cap + linear floor |
| 9121 | `cmd_gait_bias.py` | angular floor |
| 9133 | `nav2x_goal_relay2.py` | `/way_point` -> A\* -> FollowPath |
| 9143 | `nav2x_click_goal.py` | `/clicked_point` -> `/way_point` |

Publisher audit at hand-off, all **exactly 1**: `/cmd_vel`, `/map`, `/scan`, `/cmu_cmd_vel`,
`/nav2x_capped_cmd`, `/nav2x_ctrl_cmd`, `/odom_vel`, `/way_point`, `/nav2x/seed_path`.
Robot idle and settled at (11.63, −5.40).

**User's RViz one-liner** (host X on `:1`; RViz is deliberately NOT left running):

```bash
docker exec -it -e DISPLAY=:1 -e ROS_DOMAIN_ID=0 \
  -e FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml spot_container \
  bash -lc 'source /opt/ros/humble/setup.bash && rviz2 -d /root/nav_nvblox_isaac.rviz --ros-args -p use_sim_time:=true'
```

Click goals with the **"Publish Point"** toolbar tool (NOT "2D Goal Pose" — the chain listens on
`/clicked_point`). Restart commands if anything needs bouncing:

```bash
# mapper (leaves nav alone)
docker exec -e PREFIX=s2map1 spot_container bash /root/run_map_sim.sh
docker exec spot_container bash /root/stop_map_sim.sh s2map1
# nav chain (leaves the mapper and its /map alone)
docker exec -e PREFIX=nav3e spot_container bash /root/nav2x_isaac.sh
docker exec spot_container bash /root/nav2x_stop.sh nav3e
```

### 9.11 Incident: robot wedged at an outer wall corner (live, user click-driving)

**Stop cause: MPPI optimizer failure with no resend — not a nav_safety freeze, not the cap_floor
epsilon deadlock.** Chain state when the robot was found standing still at (7.92, −4.39), yaw 52.4°:

```
controller_server: ERROR Optimizer fail to compute path
                   WARN  [follow_path] [ActionServer] Aborting handle.
goal_relay:        sent=76 (FROZEN)  astar=212 (still climbing)  settled=False
nav_safety:        stops=0  stuck=8  odom_v=0.000        <- innocent, just relaying nothing
cmd_gait_bias:     9137 msgs (FROZEN)                    <- no commands flowing at all
```

The mechanism, measured rather than inferred:

| probe | value |
|---|---|
| footprint cells at LETHAL in **local_costmap** | **34/119** |
| footprint cells occupied in **nvblox /map** | 6/119 |
| `/scan` nearest, left-forward / left-rear / rear | 0.43 / 0.40 / 0.45 m |
| `/scan` nearest, front / rear-right | 6.70 / 4.56 m (open) |

The robot's **own footprint** was lethal in the local costmap while the underlying nvblox map was
nearly clear. With `CostCritic consider_footprint: true`, a footprint already in collision makes
*every* one of the 2000 rollouts invalid, so MPPI aborts — and `nav2x_goal_relay2.py` never
resends on abort (its anti-churn only fires on goal-change / divergence / drift), so `sent` froze
while A\* kept replanning into the void. Permanent deadlock, zero commands.

**Root geometry (the durable bug):** the footprint is 0.96 m long (half-length **0.48 m**) but
`pointcloud_to_laserscan` has `range_min` **0.40 m**. Any wall between 0.40 m and 0.48 m produces
scan returns that land *inside* the footprint rectangle. Pressed into a corner at 0.40-0.45 m, the
robot marks itself lethal and can never be collision-free again. `observation_persistence: 6.0`
(which I raised from 3.0 to compensate for the 2 Hz scan) holds those marks for 6 s, so they
survive and re-accumulate faster than they decay while the robot rocks in place.

`clear_entirely_local_costmap` was called and did **not** help — one 2 Hz scan re-marks the cells
within ~0.5 s. Confirmed by MPPI aborting again on the very next goal.

#### Escape performed (nav chain only, single-publisher discipline preserved)

MPPI could not be part of the solution, so recovery went through **nav_safety's own escape
channel** (`/cmu_escape_cmd_vel`), which leaves `nav_safety` the sole `/cmd_vel` publisher.

Choice of **yaw, not reverse**, was forced by two facts in the protected code and the policy:
* `escape_linear_cap` is hard-clamped `min(0.1, ...)` in `nav_safety.py` — and 0.1 m/s is far
  below this policy's measured ~0.25 m/s walking threshold, so a linear escape is **inert here**.
* angular is capped only by `angular_cap` (0.4) and, with `linear == 0`, nav_safety skips the
  scan/map direction gate entirely (`if lin > 1e-4`). Yaw is also the one channel the stage-1d
  policy honours from a standstill.

New file `escape_yaw.py` (bounded, 10 Hz, explicit zero on every exit path). Result — the robot
was genuinely mechanically wedged, not merely confused:

| session | yaw change | moved | nearest obstacle |
|---|---|---|---|
| 8 s @ −0.35 | −15.9° | 0.15 m | — |
| 1 | −0.0° | 0.000 m | 0.40 m |
| 2 | −0.0° | 0.000 m | 0.40 m |
| 3 | −0.7° | 0.003 m | 0.40 m |
| 4 | **−162.2°** | 0.309 m | 0.53 m |

Sessions 1-3 produced *literally zero* motion — the leg was caught. Session 4 broke it free. Once
the footprint cleared, **the nav chain recovered on its own**: the relay's outstanding goal
(6.2, −7.0) was still live, MPPI started producing again, and the robot drove itself out to
(6.97, −6.25).

Final state: **free and settled**, nearest obstacle **1.67 m in every direction**, footprint
lethal cells **0/119** (was 34/119), z = 0.506 m (normal stance), `settled=True`, 0.000 m drift
over 25 s.

#### Gap table — recovery features, sim port vs Webots vs hardware

| feature | Isaac sim (this port) | Webots `nav2x_spot3.sh` | Hardware `run_nav2_real.sh` | note |
|---|---|---|---|---|
| footprint collision (`consider_footprint`) | yes | yes | yes | the thing that deadlocks when self-marked |
| `critical_cost` 100 / `collision_cost` 1e6 | yes | yes | yes | inflated passable, lethal forbidden |
| reverse available (`vx_min −0.15`, PreferForward 2.0) | yes | yes | yes | useless once optimizer fails outright |
| nav_safety scan gate + fail-safe freeze | yes | yes | yes | did NOT fire here (stops=0) |
| nav_safety **escape channel** wired | yes | yes | yes | param set on all three |
| ...but an automatic **producer** for it | **NO** | **NO** | **NO** | only `cmu_nav_bridge.py` (old CMU chain) publishes it |
| relay anti-churn resend (goal-change/divergence/drift) | yes | yes | yes | |
| relay **resend on FollowPath ABORT** | **NO** | **NO** | **NO** | not a porting omission — absent upstream too |
| nav2 `behavior_server` / BackUp / Spin / ClearCostmap recovery | **NO** | **NO** | **NO** | all three lifecycle-manage `['controller_server']` only |
| explorer stuck-blacklist (`stuck_timeout` 25 s, `stuck_progress` 0.5 m) | **NO** (no explorer in click-nav) | yes when explorer runs | yes when explorer runs | blacklists a GOAL; would not have unwedged the robot |

Confirmed as requested: the explorer wedge watchdog is **not** ported — but it is a goal-level
blacklist, not a physical escape, so it would not have fixed this. The genuinely missing piece is
an escape *producer*, and that is missing from Webots and hardware too.

#### Ranked durable fixes

1. **Standalone stall-escape watchdog for the nav2x family (highest value, lowest risk).**
   `cmu_nav_bridge.py` already contains `StallEscapeController` — explicitly documented as a
   "dependency-free stall escape state machine", with rate limiting (`STALL_MAX_ESCAPES` 4 in a
   window), `STALL_COOLDOWN`, and `STALL_ESCAPE_MAX_DURATION` 10 s. Lift it into a standalone node
   that publishes `/cmu_escape_cmd_vel`. The channel is already wired into nav_safety in all three
   chains and simply has no producer. **Sim adaptation is mandatory:** trigger yaw-first, not
   reverse-first — a ≤0.1 m/s linear escape cannot move this policy, whereas yaw provably can.
   Trigger on: no odom progress while a command is active, **or** MPPI aborted with a goal
   outstanding (the case here, where no command was active at all).
2. **Relay resend on FollowPath abort.** Subscribe to the action result; on `ABORTED`, clear
   `settled` and resend after a short backoff with an attempt cap. This alone converts a permanent
   deadlock into a retry loop, and it fixes the same class on hardware. Fix upstream in both
   relays, not just the sim variant.
3. **Fix the footprint/scan geometry so the robot cannot mark itself.** Raise p2l `range_min` above
   the footprint half-length (0.40 → ~0.50 m), and/or run
   `clear_around_local_costmap` on a slow timer. Without this, fixes 1 and 2 still leave a robot
   that reads as in-collision whenever it is legitimately within 0.48 m of a wall.
4. **Make `observation_persistence` adaptive.** 6.0 s was my compensation for the 2 Hz scan, but it
   doubles how long self-marks survive. Drop toward 3.0 s once the scan rate improves, or scale it
   by measured scan period.
5. **Raise the `/scan` rate (2.09 Hz).** It is the root enabler of both the persistence hack and the
   marking smear. Decimate the depth cameras or drop lidar resolution to buy lidar rate back.

**Interaction with the stage-1d angular gate:** the weave itself did not cause the wedge (the user
drove into a corner), but the deadband shaped the whole incident — it is why `escape_linear_cap`
is useless here, why `LIN_FLOOR` sits at 0.25 leaving no ability to creep out of a tight spot, and
why nav_safety logged `cmd=0.250, odom=0.009` repeatedly. Any recovery designed for this sim must
use yaw, or command ≥0.25 m/s, or it will not move the robot at all.

## 10. Nav close-out: escape watchdog, resend, geometry, speed, odom — 2026-08-15

Owner: nav-finish agent. All five assigned fixes are implemented and measured live on
`dune_world`. Two of them turned out to rest on **incorrect prior diagnoses**, corrected below.

### 10.0 State on arrival (the brief did not match the machine)

The task described a live dune stack with dune-stall findings appended to this plan. Neither was
true. The host had rebooted **1 h 20 min** before the session (`uptime`), so `isaac-sim` and
`spot_container` were both `Exited (255)`, and nothing in `~/handoff/spot/` had been modified
since 2026-07-29 — section 9.11 was the last entry. Both containers were intact (not `rm`-ed) and
were restarted from their existing writable layers; nothing was rebuilt.

The dune findings were **recovered from the container's own logs** rather than the plan:
`/root/nav2x_logs/navdune.*` and `s2dune.*` (2026-08-06 08:28–09:25), followed by a `navramp`
session that ran to 12:17 the same day. They confirm the described symptoms exactly:

| dune-session evidence | value |
|---|---|
| relay send-counter frozen while A\* kept planning | `sent=58` (frozen) vs `astar=866 → 942` |
| nav_safety on a commanded-but-immobile robot | `stops=0 stuck=12 odom_v=0.000` |
| FollowPath aborts | 5, **0** `Optimizer fail` (progress-checker aborts, not the 9.11 optimizer failure) |
| the DNF'd uphill goal | `way_point (5.00, 3.50)` — present in `navdune.click_goal.log` |

### 10.1 Files changed

All host↔container md5s verified identical after sync. No protected file was edited;
`cmu_nav_bridge.py` and `nav_safety.py` were read only, and `nav_safety` is configured by
**parameters** exactly as before.

| file | host path | md5 | backup |
|---|---|---|---|
| `nav2x_stall_escape.py` **(new)** | `~/handoff/spot/realbot_port/nav2x/` → `spot_container:/root/` | `8c66087b553a98372eea45e314f0d428` | n/a (new) |
| `test_nav2x_stall_escape.py` **(new)** | `~/handoff/spot/realbot_port/nav2x/` | — | n/a (new) |
| `nav2x_goal_relay2.py` | same | `a5f2e00d8265aa9d324c71443cdff1a8` | `.pre-resend` (`5c2a63e7…`) |
| `nav2x_isaac.sh` | same | `f6360910cbe634579dadd65888928e82` | `.pre-navfix` (`5282e167…`) |
| `nav2x_isaac_mppi.yaml` | same | `0f96b97005f799938ff16cc1ef062ebf` | `.pre-navfix` (`b9d7b7df…`) |
| `nav2x_stop.sh` | same | `ccf96cd5a88dbc5035b2889114378076` | `.pre-navfix` (`bed389ac…`) |
| `spot_lidar_ros2.py` | `~/Code/Projects/master_project/spot_isaac/` → `isaac-sim:/isaac-sim/` | `d4bc519cc19fb9804634193470482b7e` | `.pre-odomfix` (`c726f2a5…`) |

### 10.2 FIX 5 — odom twist. **Section 9.2's diagnosis was wrong.**

9.2 blamed a swallowed exception: a bare `except: pass` skipping `self._prev_pos = pos`, leaving
`_prev_pos` `None` forever. Instrumenting the block **disproves** that — with a counter and a
logged, rate-limited traceback, `twist_ok` climbs every physics step and `exc={}`: *no exception
is ever raised*, yet the published twist stayed zero. An in-callback read-back isolated it:

```
set lin=[0.000,0.000,0.000] -> readback [0.0,0.0,0.0]
pos set=[1.303,0.111,0.516] readback [1.303,0.111,0.516]   rawVel=True
```

The attribute write works perfectly (position round-trips exactly, `publishRawVelocities=True`,
and the `.ogn` schema confirms `inputs:linearVelocity` is the right name). The **computed**
velocity is genuinely `0.000` while position visibly advances.

**Real root cause:** `_on_physics_step` runs at the *physics* rate (200 Hz, `step_size` = 1/200)
but `ComputeLocalToWorldTransform` only refreshes once per *render* frame (~30 Hz). So ~6 of every
7 substeps observe an identical pose and correctly finite-difference it to exactly zero; the
seventh sees the whole jump. The ROS 2 graph samples the attribute once per render at `OnTick` and
reads whichever value was written **last** — overwhelmingly a zero. Dividing a per-render
displacement by a per-physics-step `dt` is wrong in both directions at once.

**Fix:** difference pose only when it has actually changed, against the sim time of the last
change (not `step_size`); never overwrite a good sample with a zero one on an unchanged substep;
EMA `alpha` 0.3 (`SPOT_ODOM_VEL_ALPHA`) to smooth per-render quantisation. Exceptions are now
logged with a traceback instead of silently passed, and `_prev_*` advance in a `finally`.

**Measured, walking, `vx=0.25 wz=0.06`:**

| | before | after |
|---|---|---|
| `/odom` twist, walking | `0.0000` mean, **0/503** samples non-zero | **0.1830** mean / 0.3605 max, **655/662** non-zero |
| `/odom` twist, standing | 0.0000 | 0.0001 (correctly ~zero) |
| driver counters | — | `twist_ok=120106 exc={}` after the full session |

**Chosen odom configuration: `odom_vel_shim.py` is RETIRED.** `nav_safety` and MPPI now consume
`/odom` directly (`USE_ODOM_SHIM=0`, the default; `MPPI odom_topic: /odom`). The in-source version
is strictly better — same EMA, one fewer node, one fewer hop, no chance of shim and driver
disagreeing. `USE_ODOM_SHIM=1` restores the shim for an old sim binary.

### 10.3 FIX 1 — standalone stall-escape watchdog (new file)

`StallEscapeController` lifted out of the protected `cmu_nav_bridge.py` into
`/root/nav2x_stall_escape.py`, publishing `/cmu_escape_cmd_vel` — the channel `nav_safety` has
had wired in all three chains with **zero producers**. Preserved: rate limiting (4 per 600 s),
30 s cooldown, duration cap (9 s, kept under nav_safety's hard 10 s session cap).

**Yaw-first, as mandated.** `nav_safety` hard-clamps `escape_linear_cap = min(0.1, …)` and this
policy's gait threshold is ~0.40 m/s (10.5), so a linear escape is physically inert; yaw is capped
only by `angular_cap` and skips the scan/map gate entirely when `lin <= 1e-4`. Escape sweep
direction **alternates between attempts** (9.11: three same-direction escapes moved 0.000 m, the
fourth broke free).

Two live-found bugs in my own first implementation, both now fixed and both covered by regression
tests — worth recording because each made the watchdog silently useless:

1. **Instantaneous odom speed is not a progress test.** A robot rocking in place spikes
   `|odom v|` to 0.08–0.09 m/s — above any sane `move_eps` — with ~0.00 m net displacement. That
   read as "moving", cleared the trigger every cycle, and the escape armed **7 times without ever
   firing** (run `navSTALL`). Restored the original's **windowed net displacement**
   (`progress_window` 8 s, `progress_dist` 0.15 m), which is precisely why
   `StallEscapeController` had `STALL_DISPLACEMENT_WINDOW` in the first place.
2. **The abort timer must start at the FIRST abort, not the latest.** The relay resends on abort,
   so aborts arrive in a train (~3.2 s apart, measured); overwriting the timestamp each time meant
   the 4 s grace never elapsed.

Triggers (either; both additionally require an outstanding goal and no windowed progress):
(a) linear command flowing with no displacement for `stall_time`; (b) FollowPath `ABORTED` with
the goal outstanding, `abort_grace` 4 s later. `stall_time` defaults to **18 s** — above both the
policy's ~6 s gait-initiation time and nav_safety's `stuck_timeout`, so escape is a genuine last
resort and its yaw burst cannot reset a gait the robot is still building.

Offline test `test_nav2x_stall_escape.py`: **14/14 PASS** (rclpy stubbed, fake clock) — covering
no-fire-while-progressing, no-fire-without-a-goal, both triggers, yaw-only output within
`angular_cap`, self-termination under the session cap, explicit zeros on exit, cooldown,
max-escapes, direction alternation, and the two regressions above.

### 10.4 FIX 2 — relay resend on FollowPath abort

`nav2x_goal_relay2.py` previously discarded the `send_goal_async` future entirely, so an `ABORTED`
result was invisible — the permanent silent deadlock of 9.11 (`sent=76` frozen) and of the dune
session (`sent=58` frozen). Now: goal-response and result callbacks, resend after `ABORT_BACKOFF`
(1.0 s) bypassing the anti-churn rate limit (that limit exists to avoid preempting a controller
that is *working*, and an aborted controller is not), capped at `ABORT_MAX_RETRIES` (5), then a
loud `[ERROR] GOAL FAILED: … Not retrying; publish a new /way_point to clear.` plus a
`/nav2x/goal_status` `String` (`ACCEPTED` / `ABORT retry=n/5` / `FAILED` / `ARRIVED`).

Two live-found bugs in my own first implementation:

1. **Re-publishing the SAME goal did not clear the failure latch** — the `>0.15 m` change test
   rejected it, so clicking the same point again was silently ignored and the relay refused to
   drive with no way back. Fixed: an identical `/way_point` while `goal_failed` is an explicit
   retry.
2. **Preemption aborts were counted as failures.** Sending a new FollowPath goal preempts the one
   in flight, and the preempted goal reports `ABORTED`. Ordinary anti-churn resends therefore
   burned the retry budget: in run `navSTALL2` it declared `GOAL FAILED` at the very instant the
   robot arrived (5 "aborts" in 14 s while walking at 0.277 m/s). Fixed with a send sequence
   number — only the latest send's result counts. After the fix: `sent=10, aborts=6`.

### 10.5 FIX 3 — self-marking geometry

`pointcloud_to_laserscan` `range_min` **0.40 → 0.50** (`P2L_RANGE_MIN`, env-overridable).
Justified by geometry rather than by a wall test on dunes (dune_world has no wall the robot can
press into at 0.40–0.48 m): the MPPI footprint is
`[[0.48,0.18],[0.48,-0.18],[-0.48,-0.18],[-0.48,0.18]]`, half-length **0.48 m**. Any return
between 0.40 and 0.48 m lands *inside* the footprint rectangle, and with
`CostCritic consider_footprint: true` a footprint already in collision invalidates all 2000
rollouts. 0.50 > 0.48 makes that geometrically impossible. Measured at the 9.11 wedge:
34/119 footprint cells LETHAL in the local costmap vs 6/119 in the underlying nvblox map. Cost is
a 10 cm blind ring that lies inside the footprint and was never usable clearance.

Live check on dunes: `nav2x_costmapcheck.py` reported max costmap cost **0** in the 0.3–1.5 m
forward arc, and no footprint self-marking recurred in any run.

### 10.6 FIX 4 — speed cap. The cap was the wrong knob; **`LIN_FLOOR` was the blocker.**

The first A/B (cap 0.30 → 0.40, `LIN_FLOOR` left at 0.25, as the brief's default reading suggested)
**failed identically** — because `cap_floor` sets the final-approach command from `LIN_FLOOR`, not
from the cap. A speed ladder at a location where the robot was pinned, open-loop, constant command,
14 s per rung, `wz` held at 0.06:

| cmd `vx` | displacement / 14 s | effective | gait |
|---|---|---|---|
| 0.25 | 0.050 m | 0.003 m/s | none |
| 0.30 | 0.187 m | 0.013 m/s | none |
| 0.35 | 0.064 m | 0.005 m/s | none |
| **0.40** | **1.797 m** | **0.128 m/s** | **walks** |
| **0.45** | **3.024 m** | **0.216 m/s** | walks well |
| 0.50 (`wz`=0.15) | 2.960 m | 0.211 m/s | walks well |

**The gait threshold is between 0.35 and 0.40 — not the 0.25 recorded in 9.3.** 0.25 was
marginal-by-luck near spawn on ramp_world (0.103 m/s there) and is flatly below threshold
elsewhere. That is the real reason every goal died in its last metre: MPPI's approach decays,
`cap_floor` lifts it to `LIN_FLOOR`, and `LIN_FLOOR` itself was below the speed at which this
policy walks at all.

**Kept: `NAV_LINEAR_CAP` 0.30 → 0.45, `MPPI vx_max` → 0.45, `LIN_FLOOR` 0.25 → 0.40.**
The cap had to move with the floor, since `cap_floor` cannot emit above the cap.

**A/B on the previously-DNF'd uphill goal (5.00, 3.50):**

| config | result | time | final err | flips/m |
|---|---|---|---|---|
| A: cap 0.30 / floor 0.25 | **DNF** (timeout 100 s) | — | 0.78 m | 11.99 |
| B: cap 0.40 / floor 0.25 | **DNF** (timeout 100 s) | — | 1.10 m | 4.32 |
| **C: cap 0.45 / floor 0.40** | **PASS** | **10.4 s** | **0.23 m** | **1.00** |

Weave improved as a side effect (11.99 → 1.00 flips/m; best final-config run 0.22, approaching the
hardware MPPI A/B's 0.35–0.44) because the robot now walks continuously instead of
lurch-stop-lurch.

### 10.7 Also required: `nav_safety` `stuck_timeout` 6 → 15 s (parameter only)

Not in the brief, but the gate could not pass without it. The stage-1d policy takes **~6 s to
initiate a gait from rest**; `stuck_timeout` defaulted to 6.0 s, so the watchdog cancelled the
FollowPath goal at exactly the moment the robot was about to start walking — MPPI stopped,
`/cmd_vel` went to zero, the gait reset, and the next attempt hit the same wall. A start-stop loop
that never covered the last metre of any goal.

This was **masked before this session**: `odom_vel_shim.py` differenced pose including gait bob, so
a standing robot reported `|v|` above the 0.02 stuck threshold. With the driver's true twist
(standing = 0.0001) the watchdog became correctly sensitive and exposed the real problem. The
protected file is unchanged — only the `stuck_timeout` parameter it already exposes.

### 10.8 Regression gate — dune_world, live

| # | gate | result |
|---|---|---|
| i | flat goal 3–5 m, settle ≤ 0.35 m | **PASS** — (1.5, 3.5) 3.45 m, 8.3 s, err **0.24**, 0.93 flips/m; (5.0, −0.5) 5.14 m, 16.3 s, err **0.28**, 1.62 flips/m; final-config (1.0, 2.0) 4.24 m, 12.4 s, err **0.24**, 0.80 flips/m |
| ii | previously-DNF'd uphill flank goal (5.00, 3.50) completes | **PASS** — 10.4 s, err **0.23**, 1.00 flips/m (was DNF at 0.78 m). Repeat on final config: 12.1 s, err 0.29, **0.22** flips/m |
| iii | induced stall → watchdog fires, escapes, relay resends, completes or fails LOUDLY within the retry cap | **PASS** — run `navSTALL3` (`LIN_FLOOR=0.10`, below threshold by construction): `ESCAPE #2 STARTED (FollowPath ABORT +4.1s, no progress) yaw 0.35 sign −1` → `ENDED (robot broke free (moved 0.17 m))`; `ESCAPE #3` sign **+1** (alternating) → broke free 0.16 m; cooldown suppression logged; relay spent 5/5 resends then `[ERROR] GOAL FAILED … publish a new /way_point to clear`. **No silent deadlock.** |
| iv | publisher audit exactly one | **PASS** — `/cmd_vel` 1, `/map` 1, `/scan` 1, `/way_point` 1, `/cmu_cmd_vel` 1, `/nav2x_capped_cmd` 1, `/nav2x_ctrl_cmd` 1, `/odom` 1, `/nav2x/goal_status` 1, `/cmu_escape_cmd_vel` **1 publisher / 0 traffic when idle**, `/clicked_point` 0 (RViz not running — the user's publisher). Escape fired **0** times across both successful final goals; `nav_safety stops=0 stuck=0` |
| v | 15 s idle: zero commands, robot settled | **PASS** — `/cmd_vel` 300 msgs **all zero** (nav_safety's explicit-zero heartbeat), `/cmu_cmd_vel` `/cmu_escape_cmd_vel` `/nav2x_ctrl_cmd` 0 msgs, drift **0.0000 m** |

`nav2x_stop.sh` was also fixed: `expect_for` had no entries for the node names `nav2x_isaac.sh`
actually uses (`odom_shim`, `p2l_scan`, `cap_floor`, `gait_bias`, `click_goal`), so every stop
**REFUSED** them and they survived, cleaned up only by the next launch's sweep — the
multi-publisher leak class 9.9 warns about. All now TERM cleanly, plus `stall_escape`.

### 10.9 Left running (end state — full dune stack live and idle)

`isaac-sim`: `spot_lidar_ros2.py` PID **25643** (wrapper 25638), `SPOT_ENV_USD=/isaac-sim/dune_world.usd`,
log `/isaac-sim/spot_stack_20260815_105435.log`, odom health `twist_ok=120106 exc={}`.

`spot_container` — mapper `PREFIX=s2dune2` (fresh, camera fusion ON, 5 cams):

| PID | node |
|---|---|
| 428 | `static_transform_publisher` (identity `map -> odom`) |
| 453 | `nvblox_live_v2.py` (cameras-only, `/map`) |

`spot_container` — nav chain `PREFIX=navFINAL` (cap 0.45 / floor 0.40 / `range_min` 0.50 / shim OFF):

| PID | node |
|---|---|
| 10779 | `pointcloud_to_laserscan_node` |
| 10796 | `nav_safety.py` (PROTECTED, sole `/cmd_vel` publisher) |
| 10806 | `controller_server` (MPPI) |
| 10807 | `lifecycle_manager` |
| 10846 | `nav2r_cap_floor.py` |
| 10858 | `cmd_gait_bias.py` |
| 10868 | `nav2x_goal_relay2.py` |
| 10883 | **`nav2x_stall_escape.py`** (new) |
| 10895 | `nav2x_click_goal.py` |

Restart commands are unchanged (section 9.10); the nav chain now simply takes its new defaults:

```bash
docker exec -e PREFIX=s2dune2 spot_container bash /root/run_map_sim.sh
docker exec -e PREFIX=navFINAL spot_container bash /root/nav2x_isaac.sh
docker exec spot_container bash /root/nav2x_stop.sh navFINAL
```

### 10.10 What S4 needs to know

* **`LIN_FLOOR` is 0.40 and must not go back down.** Below ~0.40 this policy does not walk;
  anything that re-derives speeds (an explorer emitting its own `/cmd_vel` shaping, or a future
  cap tune) has to stay above the measured knee, and the cap must move with the floor.
* **`/odom` now carries a real twist — trust it, and do not re-add `odom_vel_shim.py`.** Anything
  that consumed `/odom_vel` should consume `/odom`. A second shim would create a second publisher
  and re-mask stalls.
* **The escape channel now has exactly one producer.** An explorer must not publish
  `/cmu_escape_cmd_vel`; `nav_safety` ends its escape session on the first zero twist, so a second
  producer would fight the watchdog. Watch `/nav2x/escape_status` instead.
* **Goal failure is now loud and latched.** After 5 aborts the relay stops and logs `GOAL FAILED`;
  an explorer must treat a `/nav2x/goal_status` `FAILED` as "blacklist this goal and pick another",
  because the relay will not retry until a *different* (or explicitly re-published) `/way_point`
  arrives. This is the goal-level blacklist hook 9.11 noted was missing.
* **The 2.5D ramp limitation of 9.8 is unchanged** — nothing here makes the planner height-aware.
* Dune terrain is invisible to `/scan`: mounds are 0.10–0.31 m tall and the p2l band is
  −0.1…0.6 m in `base_link`, so dunes are *not* obstacles in the costmap. That is correct for a
  walking robot but means the costmap cannot explain a terrain-induced stall — check the height
  field (`dune_world.py: plan_dunes` / `field_at`) before blaming nav.
* Sim time still runs ~0.4× wall; size wall-clock `timeout`s at ~2.5–3× the sim budget.

---

## 11. S4 first autonomous episode — WGF explorer on the live dune stack, 2026-08-15

Owner: S4 agent. The explorer layer was added on top of the section-10 end state without
restarting the sim, the `s2dune2` mapper or the `navFINAL` nav chain. **One episode, 19.3
sim-minutes, ran to completion.** `wgf_validate.py` **PASSES 1170/1170**.

No protected file was edited. `nvblox_explorer.py` md5 `d0fa3efd28940a37ae8344a7e0cdfcd2`,
`wgf_validate.py` `db4135c946bce887ba44de4c7fcc29bc`, `nav_safety.py`, `nvblox_live_v2.py`,
`nav2x_goal_relay2.py` (`a5f2e00d…`) and `nav2x_stall_escape.py` (`8c66087b…`) are all
byte-identical before and after the run.

### 11.1 Input contract — confirmed live before anything was started

`nvblox_explorer.py` needs exactly four things, and the live `s2dune2` mapper supplies all
four (measured with a throwaway probe, `/root/nav2x_explore_probe.py`):

| explorer input | live value at episode start |
|---|---|
| `/nvblox_live/frontier_voxels` PointCloud2 `x,y,z,intensity`, TRANSIENT_LOCAL | 1,058 pts @ 0.61 Hz wall, frame `map`, z 0.15–0.75 |
| `/nvblox_live/support_surface` PointCloud2 `x,y,z,walk,head`, TRANSIENT_LOCAL | 12,074 cells, walk 90.7 %, x −2.6…10.0 y −4.4…11.5, z −0.05…0.45 |
| TF `map -> base_link` | robot (4.93, 3.22, 0.60) |
| publish `/way_point` PointStamped in `map` | — |

`FRONTIER_PERIOD=1.0` is on, so the support surface is real (defect 1 of 9.1 does not apply).
`fr_base_frame:=base_link` matches the explorer's `base_frame:=base_link`.

### 11.2 Glue built — and why it was NOT optional

The brief asked me to check whether the explorer's own goal-level blacklist already
suffices before building anything. It does not, and the reason is a hard contract clash
that would have silently erased section 10.4:

* `nav2x_goal_relay2.py` treats a **re-published identical `/way_point` while `goal_failed`
  as an explicit human retry** (`same_goal_retry`, relay lines 276–290) and resets
  `abort_retries = 0`.
* `nvblox_explorer.py` calls `_send()` **unconditionally at the end of every `_replan`**
  (line 1611, `replan_period` 1.0 s), i.e. it re-publishes its current target once a second.

Wired straight through, the explorer would satisfy `same_goal_retry` one second after every
`GOAL FAILED`, buy a fresh 5-abort budget, and loop — the loud latched failure erased, the
abort train left feeding `nav2x_stall_escape`'s trigger (b) indefinitely.

**`nav2x_explore_gate.py` (new, 200 lines)** sits between them:
`explorer -> /nav2x/explorer_way_point -> gate -> /way_point`. While a `FAILED` latch is
held it drops inbound points within `same_eps` (0.15 m, the relay's own identity test) of
the failed goal; any genuinely different goal is forwarded and clears the latch, as do
relay `ACCEPTED` / `ARRIVED`. It synthesises nothing, and never publishes `/cmd_vel` or
`/cmu_escape_cmd_vel`. `retry_after` (default 0.0 = off) can re-allow one identical
republish after a timeout. Offline test `test_nav2x_explore_gate.py`: **18/18 PASS**.

The explorer's own `stuck_timeout`/`stuck_progress` blacklist remains the owner of
"pick another goal" — the gate only stops its 1 Hz heartbeat being misread as a human
retry. **Measured live: it worked exactly once and exactly as designed** (11.5).

### 11.3 Files added (all new; nothing protected touched)

| file | role | md5 |
|---|---|---|
| `nav2x_explore_gate.py` | FAILED-latch adapter, sole automated `/way_point` producer | `38ac9fed2546fcacb1d2c3d4d7179f70` |
| `test_nav2x_explore_gate.py` | offline gate test, 18/18 | — |
| `nav2x_explore_isaac.sh` | explorer-layer launcher (params only) | `a694560b70601a859d48475d746a867f` |
| `nav2x_explore_stop.sh` | exact-PID stop; SIGINT for the report writers | `295e8eaf1fdd343ac81254b79a15c7e8` |
| `nav2x_explore_metrics.py` | subscribe-only episode recorder -> JSONL | `e0228dd4877129c9086619d2173cd744` |
| `nav2x_explore_report.py` | offline JSONL -> the tables below | `3bf128fe334801dd5c3bb0e4cb15c510` |
| `nav2x_footprint_watch.py` | subscribe-only footprint/costmap forensics | `002c5fb833738def2b861a846ec474ce` |

Host copies in `~/handoff/spot/realbot_port/nav2x/`; episode artifacts in
`~/handoff/spot/realbot_port/nav2x/expdune0/`. Host↔container md5s verified identical.

`nav2x_explore_stop.sh` is deliberately a **separate file** from `nav2x_stop.sh` so the
sec-10.1 md5 record of the nav chain's stop tool stays valid.

### 11.4 Explorer invocation and dune-world parameter choices

```bash
docker exec -e PREFIX=expdune0 -e METRICS_PERIOD=20 spot_container \
  bash /root/nav2x_explore_isaac.sh
```
which runs (protected file, **parameters only**):
```
python3 -u /root/nvblox_explorer.py --ros-args \
  -p use_sim_time:=true -p strategy:=count_gain \
  -p world_frame:=map -p base_frame:=base_link \
  -p waypoint_topic:=/nav2x/explorer_way_point \
  -p robot_snap_max:=4.0 \
  -p air_cull:=true -p air_cull_mode:=floor -p air_cull_z_rel:=0.9 \
  -p proj_guard:=true -p proj_guard_min_unknown:=0 \
  -p min_hold_s:=10.0 \
  -p max_proj_dist:=2.0 -p proj_disk_r:=0.35 -p proj_disk_min:=8 \
  -p gain_disk_r:=1.2
```

Baseline is the `nav2x7`/demo10 webots invocation in `nav2x_spot3.sh` verbatim. Two
deliberate deviations, plus two values that were *checked against dune geometry rather
than inherited*:

| param | webots/demo10 | here | why |
|---|---|---|---|
| `proj_guard_min_unknown` | 6 | **0** | DEVIATION. The 6 was tuned for a real room whose explored floor is riddled with single-cell occlusion pockets, so a projection had to prove real unknown mass. dune_world is open ground seen by 3 m depth cameras: the frontier is a thin clean shell at the sensor horizon, so a landing column capped 2 m inward routinely carries <6 frontier voxels and the cluster would be skipped every cycle. 0 keeps the guard that matters (reject a landing tile with *no* unknown at all, or already visit-marked) without demanding mass an open horizon cannot supply. **Vindicated: 537 proj-guard rejections fired over the episode and goal production never collapsed.** |
| `min_hold_s` | 8.0 | **10.0** | DEVIATION. The stage-1d policy needs ~6 s to initiate a gait and then walks 0.18–0.22 m/s (10.6), so a 5 m goal is a ~30 s commitment; an 8 s hold barely outlasts gait initiation. 34 switch-suppressions fired. |
| `step_max` | 0.15 | 0.15 (checked) | `dune_world.py` caps local slope at `MAX_SLOPE_DEG` 18° = 0.325 m/m, i.e. **0.033 m across one 0.10 m WGF cell — 4.5× margin**. The geodesic flood crosses dunes rather than reading them as cliffs, which is why **no WGF gate needed relaxing for this terrain**. |
| `air_cull` floor / 0.9 | same | same (checked) | Dune relief is 0.12–0.36 m (`DUNE_H_MIN/MAX`), far under the 0.9 m absolute band, so `floor` mode culls no ground frontier while still removing true air above a crest. `column` mode only wins on tall furniture, which this world has none of. |
| `stuck_timeout` | 25 (default) | 25 | Kept, and now **load-bearing**: with the gate holding the FAILED latch, the explorer's blacklist is the only give-up. See 11.7 rec 1 — it is also the episode's biggest single time sink. |

### 11.5 Episode timeline and metrics

`PREFIX=expdune0`, started with the robot at (4.93, 3.22). Sim ran at **0.39× wall**
throughout (1,160 sim s in 3,010 wall s), consistent with 10.10's ~0.4×.

| t_wall s | t_sim s | support | walkable | /map free | /map occ | frontier | goals | arrived | FAILED | escapes | path m |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 8 | 12,077 | 10,962 | 31,474 | 995 | 1,036 | 1 | 0 | 0 | 0 | 2.0 |
| 255 | 108 | 14,508 | 13,234 | 38,151 | 6,183 | 1,196 | 13 | 9 | 0 | 0 | 21.3 |
| 555 | 228 | 18,738 | 16,802 | 50,611 | 13,733 | 1,308 | 27 | 21 | 0 | 0 | 43.7 |
| 866 | 348 | 21,669 | 19,345 | 58,645 | 17,003 | 1,258 | 40 | 31 | **1** | **1** | 57.2 |
| 1187 | 468 | 26,997 | 24,237 | 77,715 | 12,110 | 1,658 | 53 | 42 | 1 | 1 | 83.2 |
| 1504 | 588 | 28,628 | 25,784 | 79,986 | 20,843 | 1,914 | 64 | 50 | 1 | 1 | 104.9 |
| 1823 | 708 | 31,564 | 28,793 | 91,371 | 20,014 | 2,080 | 77 | 60 | 1 | 1 | 131.1 |
| 2139 | 828 | 34,633 | 31,757 | 102,998 | 20,344 | 2,404 | 92 | 75 | 1 | 1 | 150.9 |
| 2456 | 948 | 36,274 | 33,087 | 111,469 | 23,081 | 2,331 | 105 | 86 | 1 | 1 | 176.3 |
| 2770 | 1068 | 39,066 | 36,014 | 124,070 | 22,946 | 2,506 | 116 | 94 | 1 | 1 | 203.6 |
| **3010** | **1160** | **42,457** | **38,966** | **133,375** | **26,278** | **2,755** | **129** | **105** | **1** | **1** | **221.0** |

Episode totals:

| metric | value |
|---|---|
| support-surface cells | 12,077 -> **42,457** (+30,380, **+252 %**) |
| walkable cells | 10,962 -> **38,966** (+28,004, **+256 %**) |
| `/map` free | 31,474 -> **133,375** (+101,901) |
| `/map` occupied | 995 -> 26,278 |
| frontier voxels (still open) | 1,036 -> 2,755 — **exploration is nowhere near done** |
| goals issued (unique) | **129**, spanning x −12.1…12.2, y −12.1…4.8 |
| goals ARRIVED | **105 (81 %)** |
| goals FAILED (relay retry cap) | **1** |
| FollowPath ABORTs (all causes) | 13 |
| explorer stuck-blacklists | **2** |
| stall-escape sessions | **1** (fired, broke free 0.16 m) |
| `nav_safety` STOP / STUCK | **1 / 0** (stop released after 0.4 s) |
| distance walked | **221.0 m** at 0.190 m/s sim |
| coverage efficiency | **137.5 support cells gained per metre walked** |
| relay A\* | `astar=668`, **`fallback=0`** — A\* found a real path every single time; zero straight-line wall-punching seeds |
| `/cmd_vel` non-zero duty | 60 % |
| gate | `in=1157 fwd=1134 dropped=23 latches=1 cleared=1` |

### 11.6 `wgf_validate` — the acceptance instrument. PASS

Run for the whole episode against the explorer's own goal stream
(`--waypoint_topic /nav2x/explorer_way_point`, so every emitted goal is checked, not just
the ones the gate forwarded):

```
goals_total = 1170  pass = 1170  fail = 0  unverifiable = 0
unique_goals (tol 0.3m) = 127
check               pass    fail     n/a
surface_exists      1170       0       0
z_match             1170       0       0
walkable            1170       0       0
headroom            1170       0       0
reachable           1170       0       0
cadence: mean=1.00s min=0.90s max=1.12s std=0.03s (n=1170)
```

**PASS on all five gates, zero unverifiable, and the 1.00 s cadence shows no goal-production
collapse from the tightened projection settings.** Report:
`~/handoff/spot/realbot_port/nav2x/expdune0/expdune0_wgf_report.json`.

Explorer-side WGF health over the episode: **0** `no support_surface` and **0**
`robot cell not found` warnings — the surface was always available and the robot always
snapped onto it. 477 cycles logged `cluster centroid … unreached by the flood; falling back
to Euclidean distance for scoring`, which is the expected open-terrain case (a ragged
sensor-horizon fringe is often not geodesically connected yet) and is a scoring fallback,
not a gate bypass.

### 11.7 Failures, honestly

**A. The one `GOAL FAILED` — t_sim 271 s, goal (12.05, −9.15), the far SE arena corner.**
Sequence, from the logs: `nav_safety` `SAFETY STOP ENGAGED #1: scan obstacle/unknown within
0.50m` (released 0.4 s later) -> six `controller_server: Optimizer fail to compute path` ->
relay resent 5/5 (~18 s) -> `GOAL FAILED` -> gate latched (12.05, −9.15) and **dropped 23
identical 1 Hz republishes** -> `ESCAPE #1 STARTED (FollowPath ABORT +4.0 s, no progress)
yaw 0.35 sign +1` -> `ENDED (robot broke free (moved 0.16 m))` -> 60 wall s later
`nvblox_explorer: stuck at target (12.0,−9.1); blacklisting` -> new goal -> latch cleared ->
driving resumed. **No deadlock. The whole 10.3 + 10.4 + gate + explorer-blacklist recovery
chain ran end to end, unattended, for the first time.**

`Optimizer fail to compute path` is the 9.11 class — every one of MPPI's 2000 rollouts
invalid, i.e. the footprint reads as already in collision. On dune_world that is *not*
explicable by walls: `range_min` 0.50 (FIX 3) is in force and there is nothing to press
into out there.

**B. The second blacklist — t≈1786790330, target (1.5, −9.0), no relay FAILED.** Here
`nav2x_footprint_watch.py` did capture a sample, at robot (2.06, −9.78):

| probe | value |
|---|---|
| local-costmap footprint cells at cost ≥99 **or unknown** | **37 / 133** |
| nvblox `/map` cells occupied under the same footprint | **2 / 133** |
| nvblox `/map` cells **unknown** under the same footprint | **103 / 133** |
| nearest `/scan` return | **3.10 m** |

**What this establishes:** the `obstacle_layer` is ruled out — the nearest lidar return was
3.1 m away, and the same was true (3.77 m) at the other stall. The robot was standing on
ground its own nvblox map had not yet classified: 103 of 133 footprint cells UNKNOWN. That
is the structural difference between autonomous exploration and click-nav — **the explorer's
job is to drive to the frontier, so the robot routinely outruns its own 3 m cameras-only
map; a human clicking in RViz clicks inside mapped ground.**

**What this does NOT yet establish:** whether those 37 cells were genuinely LETHAL/INSCRIBED
or merely NO_INFORMATION. My first version of the watcher counted `v >= 99 or v < 0` as one
bucket, which conflates the two, and they are different diagnoses — `track_unknown_space` is
`false` on both the local costmap and its `static_layer`, so unknown *should* render free.
I corrected the instrument mid-episode (it now splits lethal / inscribed / unknown / inflated
and calls only lethal+inscribed an incident) and it logged **0 incidents** in the following
13 wall minutes — but no further stall occurred in that window either, so it has not had a
chance to catch one. **Treat the unknown-under-footprint reading as a strong lead, not a
proven cause.** The corrected watcher is deployed and should be run for the whole of the
next episode.

**C. Cost of a give-up: ~60 wall seconds of a standing robot.** The relay burns ~18 s on its
5 retries, then the gate correctly holds the latch until the explorer's `stuck_timeout`
(25 sim s ≈ 64 wall s from its last 0.5 m of progress) fires the blacklist. Correct, but slow.

**D. `/map` occupied cells are noisy at the observation edge** — 995 -> 26,278 over the
episode, and non-monotonic (17,003 -> 12,110 -> 20,843 between checkpoints). A pre-episode
cluster probe found three blobs of 1,285–1,999 cells sitting at the far edge of the then-
observed region which cleared once the robot got closer; **0.0 % of occupied cells sat at any
support-surface height**, so these are not dune crests being mapped as walls (10.10 stays
true) — they are floor-relative-band artifacts where the floor reference is poorly estimated
at the observation edge. They did not cost a single A\* fallback (`fallback=0`).

### 11.8 Coverage quality — read honestly

There is **no numeric bar for dune_world**; the webots figures (support 15,750 / walkable
14,024 in the nav2x1 run) are a different world, a different scale and a different sensor
horizon, so a direct comparison would be meaningless. Absolute numbers and shape instead:

* **The growth curve is close to linear and had not rolled over at episode end.** Support
  cells rose ~2,900 per 100 sim s from start to finish with no visible knee; frontier voxels
  *rose* 1,036 -> 2,755 over the episode. The explorer reported `done=False` throughout and
  76 visit-marked tiles. **This episode explored a fraction of the arena, and stopped because
  I stopped it, not because it ran out of frontier.**
* **Spatial reach is good in one axis, incomplete in the other.** Goals span x −12.1…12.2 —
  the full 24 m usable width — but y only −12.1…+4.8. The northern ~third of the arena was
  never visited. That is a consequence of `count_gain` + the distance decay preferring to
  finish the near hemisphere, not of a gate rejecting the north.
* **Efficiency is the number worth carrying forward: 137.5 support cells per metre walked**,
  stable across the run (129.9 / 149.7 / 143.2 / 137.5 at successive checkpoints). Given a
  3 m camera horizon and 0.10 m cells, a perfectly efficient sweep of virgin ground would be
  ~600 cells/m; ~140 means roughly a quarter of each metre walked is over new ground and
  three quarters is re-coverage or transit. For a first unattended episode on open terrain
  with no revisit penalty tuning, that is respectable but is the obvious optimisation target.
* **Goal completion 105/129 = 81 %** with only one hard failure. The other ~23 unconverted
  goals are target switches (hysteresis / `min_hold` expiry / the target's cluster dissolving
  as the map fills), not failures.

### 11.9 Ranked recommendations for the next episode

1. **Cut `stuck_timeout` 25 -> 12 s.** With the gate holding the FAILED latch, the explorer's
   blacklist is the only give-up, and it currently costs ~60 wall s of a standing robot per
   bad goal. The relay's 5 retries take ~18 s, so 12 s of no-progress-after-that is ample.
   Lowest-risk, largest immediate win.
2. **Run `nav2x_footprint_watch.py` for the whole next episode and settle failure B.** If the
   corrected instrument shows real LETHAL cells with `/map` unknown underneath, the fix is a
   `static_layer` / `unknown_cost_value` change in `nav2x_isaac_mppi.yaml`; if it shows only
   NO_INFORMATION, the cause is elsewhere and MPPI's `CostCritic` needs looking at directly.
   Do not change the costmap config before this measurement — the config already says
   `track_unknown_space: false` in both places, so the obvious fix is already applied.
3. **Bias the explorer out of the near hemisphere.** `gain_decay` (12.0 m) is what keeps
   `count_gain` finishing locally; raising it, or raising `visit_penalty` above 0.03, should
   push the robot into the unvisited north. Cheap A/B: one episode at `gain_decay:=20.0`.
4. **Raise coverage efficiency with the revisit machinery, not with speed.** 137.5 cells/m
   with a 3 m horizon says re-coverage dominates. `visit_tile_extent` / `visit_penalty` /
   `visit_growth_ratio` are the knobs; the speed ladder is already at the policy's limit
   (`LIN_FLOOR` 0.40 / cap 0.45 must not move).
5. **Longer episodes are the real test.** 19 sim minutes covered maybe a third of a 24×24 m
   arena and the curve never rolled over. A 60 sim-minute run is needed before any claim about
   completeness, endgame behaviour or the `complete_ticks` done-detection can be made.
6. **`proj_guard_min_unknown:=0` should stay for open terrain** — it fired 537 times without
   collapsing goal production, and the validator's 1.00 s cadence confirms no over-filtering.
   Do *not* carry the value back to the real room, where 6 was the right answer.

### 11.10 End state — explorer down, everything else live and idle

Explorer layer **fully stopped** by `nav2x_explore_stop.sh expdune0`; the footprint watcher
and two orphaned monitor `tail`s were also cleaned up. `ps` shows **no** `nvblox_explorer`,
`nav2x_explore_gate`, `nav2x_explore_metrics`, `wgf_validate` or `nav2x_footprint_watch`.

Publisher audit, explorer down (30 s idle window):

| topic | pubs |
|---|---|
| `/way_point` | **1** (`nav2x_click_goal` — back to the human-only channel) |
| `/nav2x/explorer_way_point`, `/nav2x/explore_gate_status` | **0** (gone with the layer) |
| `/cmd_vel`, `/cmu_cmd_vel`, `/cmu_escape_cmd_vel`, `/nav2x_capped_cmd`, `/nav2x_ctrl_cmd` | 1 each |
| `/map`, `/scan`, `/odom`, `/nvblox_live/support_surface`, `/nvblox_live/frontier_voxels` | 1 each |
| `/nav2x/goal_status`, `/nav2x/escape_status` | 1 each |
| `/clicked_point` | 1 — **`rviz`, i.e. the user's own session is open** |

*During* the episode `/way_point` had **2** publishers by design: `nav2x_click_goal` (human
override, 0 messages sent) plus `nav2x_explore_gate` (the sole automated producer). That is
the intended topology, not a leak.

30 s idle behaviour: `/cmd_vel` 261 messages, **all zero** (nav_safety's explicit-zero
heartbeat); `/way_point` 0 messages; drift **0.0000 m**. Robot settled at
**(−10.26, −1.20, z 0.51)** — normal stance height.

Still running, untouched: `isaac-sim` (`spot_lidar_ros2.py` PID 25643, `dune_world.usd`),
the `s2dune2` mapper (PIDs 428 `static_transform_publisher`, 453 `nvblox_live_v2.py`) and
the whole `navFINAL` nav chain (PIDs 10779–10895 exactly as listed in 10.9). **The episode's
map is intact and live on `/map` (transient-local) and `/nvblox_live/support_surface` for
inspection in RViz** — the section-9.10 one-liner still applies.

Restart the explorer layer with:
```bash
docker exec -e PREFIX=expdune1 spot_container bash /root/nav2x_explore_isaac.sh
docker exec spot_container bash /root/nav2x_explore_stop.sh expdune1
```

---

## 12. S4 second autonomous episode — `expdune1`, tuned, 60 sim-minutes, 2026-08-15

Owner: S4 agent (second run). The pairing run for section 11. **One episode, 60.1 sim-minutes
(10,116 wall s), ran to completion.** `wgf_validate.py` **PASSES 3620/3620**. The corrected
`nav2x_footprint_watch.py` ran for the whole episode and **settles the 11.7B stall class** —
the answer is not the one 11.7B guessed.

No protected file was edited. The two tuning deltas were passed as ROS parameters through
`nav2x_explore_isaac.sh`'s existing `EXPLORER_EXTRA` hook; the launcher itself is unchanged
(md5 `a694560b70601a859d48475d746a867f`, still identical host↔container, as are all six
explorer-layer files listed in 11.3).

### 12.1 Clean restart — what was actually torn down and rebuilt

Unlike section 11 (which layered onto a warm stack), this episode began from a full restart so
the baseline comparison starts from a defined state:

| step | action | result |
|---|---|---|
| 1 | `nav2x_stop.sh navFINAL` | all 9 nav nodes TERM/KILLed cleanly |
| 2 | `stop_map_sim.sh s2dune2` | `statictf` + `nvblox_live_v2` down |
| 3 | publisher audit | `/cmd_vel` 0, `/way_point` 0, `/map` 0; only sim `/odom` 1 and rviz `/clicked_point` 1 |
| 4 | `run_isaac_stack.sh stop` then relaunch, `SPOT_ENV_USD=/isaac-sim/dune_world.usd` | driver md5 `d4bc519c…` (the 10.2 odom fix) re-synced; robot back at spawn **(0.05, −0.03, z 0.505)** |
| 5 | `run_map_sim.sh`, `PREFIX=s2dune3` | fresh, blank map; `depth CAMERA fusion ON: 5 cam(s)` confirmed |
| 6 | `nav2x_isaac.sh`, `PREFIX=navdune1` | `cap 0.45 / floor 0.40 / range_min 0.50 / shim OFF / MPPI vx_max 0.45`, `nav_safety stuck_timeout 15.0` — all section-10 defaults intact |
| 7 | pre-episode publisher audit | **exactly 1 publisher on every topic**, `/clicked_point` 1 = the user's rviz (PID 14623, never touched) |

**Comparability caveat, stated up front.** `expdune0` inherited a map that section 10's nav gate
runs had already built (12,077 support cells at t=0) and started at (4.93, 3.22). `expdune1`
started from a **blank map at spawn** (2,944 cells on the mapper's first tick). Absolute
end-of-episode totals therefore are not like-for-like; **growth** is the comparable quantity, and
12.4 additionally gives a duration-matched cut at expdune0's own 1,160 s.

### 12.2 The two tuning deltas — and nothing else

```bash
docker exec -e PREFIX=expdune1 -e METRICS_PERIOD=20 \
  -e EXPLORER_EXTRA="-p stuck_timeout:=12.0 -p gain_decay:=20.0" \
  spot_container bash /root/nav2x_explore_isaac.sh
```

| param | 11.4 baseline | here | recommendation |
|---|---|---|---|
| `stuck_timeout` | 25.0 | **12.0** | 11.9 rec 1 |
| `gain_decay` | 12.0 (default) | **20.0** | 11.9 rec 3 |
| everything else (`proj_guard_min_unknown` 0, `min_hold_s` 10.0, `step_max` 0.15, `air_cull` floor/0.9, `max_proj_dist` 2.0, `proj_disk_r` 0.35, `proj_disk_min` 8, `gain_disk_r` 1.2, `robot_snap_max` 4.0, `strategy` count_gain) | — | **identical** | — |

Both verified in the live process argv and in the explorer's own log before the clock started.
Sim ran at **0.356× wall** throughout (3,605 sim s in 10,116 wall s), a little below 11.5's 0.39×
— the explorer layer plus the footprint watcher add load.

### 12.3 Episode timeline

| t_wall s | t_sim s | support | walkable | /map free | /map occ | frontier | goals | arrived | FAILED | escapes | path m |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 2,944 | 2,915 | 3,130 | 39 | 357 | 0 | 0 | 0 | 0 | 0.0 |
| 978 | 345 | 16,373 | 15,302 | 43,833 | 9,958 | 1,086 | 35 | 30 | 0 | 0 | 72.9 |
| 1,954 | 705 | 25,595 | 23,780 | 74,953 | 13,471 | 1,603 | 72 | 63 | 0 | 0 | 148.3 |
| 2,927 | 1,065 | 34,730 | 32,542 | 111,824 | 20,650 | 2,172 | 109 | 93 | 0 | 0 | 226.2 |
| 3,909 | 1,425 | 43,108 | 40,421 | 145,290 | 24,468 | 2,566 | 148 | 130 | 0 | 0 | 299.2 |
| 4,930 | 1,785 | 49,306 | 45,854 | 171,156 | 26,478 | 2,615 | 185 | 156 | 0 | 0 | 383.6 |
| 6,036 | 2,165 | 56,562 | 52,471 | 204,119 | 19,524 | 2,866 | 224 | 184 | 0 | 0 | 471.8 |
| 7,081 | 2,525 | 59,328 | 54,796 | 211,807 | 31,495 | 2,961 | 255 | 205 | **3** | **1** | 549.5 |
| 8,059 | 2,885 | 59,357 | 54,786 | 211,860 | 31,365 | 2,945 | 271 | 205 | **19** | **4** | **550.2** |
| 9,066 | 3,245 | 59,673 | 55,277 | 218,560 | 21,724 | 3,262 | 294 | 216 | 29 | 5 | 572.8 |
| **10,116** | **3,605** | **60,902** | **56,442** | **226,882** | **27,374** | **3,540** | **330** | **245** | **29** | **6** | **649.3** |

The frozen `path m` between t_sim 2,525 and 3,105 is the episode's one big failure and is
dissected in 12.6.

### 12.4 Side-by-side with `expdune0`

| metric | `expdune0` (baseline, 19.3 sim-min) | `expdune1` (tuned, 60.1 sim-min) | `expdune1` cut at 1,165 sim s (duration-matched) |
|---|---|---|---|
| sim / wall | 1,160 s / 3,010 s @ 0.39× | 3,605 s / 10,116 s @ **0.356×** | 1,165 s |
| start pose / map | (4.93, 3.22), 12,077 cells inherited | **(0.05, −0.03) spawn, blank** | — |
| support | 12,077 → 42,457 (**+30,380**, +252 %) | 2,944 → **60,902** (**+57,958**, +1,969 %) | 36,785 (**+33,841**) |
| walkable | 10,962 → 38,966 (+28,004) | 2,915 → **56,442** (**+53,527**) | 34,410 (+31,495) |
| `/map` free | 31,474 → 133,375 | 3,130 → **226,882** | 121,734 |
| `/map` occupied | 995 → 26,278 | 39 → 27,374 | 16,149 |
| frontier voxels left | 1,036 → 2,755 | 357 → **3,540** | 2,223 |
| goals issued (unique) | 129 | **330** | 119 |
| goals ARRIVED | 105 (**81 %**) | 245 (**74 %**) | 103 (**87 %**) |
| goals FAILED | **1** | **29** | **0** |
| FollowPath ABORTs | 13 | 167 | 8 |
| explorer blacklists | 2 | 32 | 0 |
| stall-escape sessions | 1 | 6 | 0 |
| `nav_safety` STOP / STUCK | 1 / 0 | 1 / 1 | 1 / 0 |
| distance walked | 221.0 m @ 0.190 m/s | **649.3 m** @ 0.180 m/s | 245.1 m |
| **efficiency (cells gained / m)** | **137.5** | **89.3** | **138.1** |
| relay A\* / fallback | `astar=668`, `fallback=0` | `astar=1914`, **`fallback=0`**, `sent=1180` | — |
| `/cmd_vel` non-zero duty | 60 % | 56 % | — |
| gate | `in=1157 fwd=1134 dropped=23 latches=1 cleared=1` | `in=3598 fwd=3167 dropped=431 latches=29 cleared=29 retries=0` | — |
| visit-marked tiles | 76 | **194** | — |
| `wgf_validate` | 1170/1170 PASS | **3620/3620 PASS** | — |

**Read honestly:** at matched duration the tuned run is modestly ahead on growth
(+33,841 vs +30,380 support cells, **+11 %**) at **identical** coverage efficiency (138.1 vs
137.5 cells/m) and a *better* arrival rate (87 % vs 81 %, 0 hard failures vs 1). The full-60-min
efficiency figure of 89.3 cells/m is **not** a tuning regression — it is saturation (the arena is
largely swept by ~35 sim-min) plus the 12.6 pin, during which the robot commanded continuously
and gained almost nothing.

**Zero `fallback` again over 1,914 A\* plans.** The straight-line wall-punching seed class has now
not appeared in two consecutive episodes.

### 12.5 Coverage extent — recommendation 3 delivered, unambiguously

`expdune0`'s complaint was that goals spanned y only −12.1…+4.8: the northern third of the arena
was never visited. With `gain_decay` 12 → 20:

| | `expdune0` | `expdune1` |
|---|---|---|
| goal-stream x span | −12.1 … 12.2 | −12.2 … **12.3** |
| goal-stream y span | −12.1 … **+4.8** | −11.4 … **+11.8** |
| unique goals beyond y = +4.8 | **0** | **66 / 299 (22 %)** |
| unique goals beyond y = +8.0 | 0 | **41** |
| robot-track y max | +4.8 | **+11.6** (18 of 181 pose samples above y = 8.0) |

The north third was reached inside the first 6 sim-minutes (robot at y = +7.7 by t_sim 305) and
revisited repeatedly. **Recommendation 3 is delivered and should be kept.**

### 12.6 The failure — a 570 sim-second pin against the boundary curb

Between t_sim ≈ 2,570 and ≈ 3,140 (≈ **27 wall minutes**) the robot was effectively immobile at
**(12.36, −7.12)**: `path_len` frozen at 550.2 m, `ARRIVED` frozen at 205, while `FAILED` climbed
0 → 28, ABORTs 22 → 162, blacklists 3 → 25, `Optimizer fail to compute path` 23 → 167. `nav_safety`
reported `stops=1 stuck=1 odom_v=0.000`; the relay kept planning (`astar` climbing, `fallback=0`)
and kept sending; MPPI kept aborting every rollout.

**It recovered unattended.** By t_sim ≈ 3,165 escapes #5 and #6 fired (the 4-per-600 s budget
window had rolled over) and driving resumed — arrivals 205 → 245 and path 550 → 649 m over the
last 8 sim-minutes, with no further FAILED. Nothing was restarted and nothing was clicked.

### 12.7 Footprint-watcher verdict — 11.7B's lead is REFUTED; the cause is real geometry

`nav2x_footprint_watch.py` ran the whole episode (853 samples written; it writes a line only when
`fp_lethal > 0`, plus heartbeats). **605 samples carried lethal footprint cells.** The corrected
instrument splits lethal / inscribed / unknown / inflated, which is exactly what 11.7B could not do:

| probe (whole episode, n = 853) | mean | max | non-zero |
|---|---:|---:|---|
| local-costmap footprint **LETHAL** | 15.12 | 27 | 605 / 853 |
| local-costmap footprint inscribed | 33.99 | 54 | 806 / 853 |
| local-costmap footprint **NO_INFORMATION** | **0.00** | **0** | **0 / 853** |
| local-costmap footprint inflated | 53.81 | 94 | 807 / 853 |
| nvblox `/map` **occupied** under the same footprint | 15.09 | 27 | 595 / 853 |
| nvblox `/map` **unknown** under the same footprint | 1.11 | 129 | 33 / 853 |
| nearest `/scan` return | 4.68 | — | min **0.57 m** |

Three findings, each decisive:

1. **NO_INFORMATION is ruled out, completely.** `fp_unknown` is **0 in every one of the 853
   samples**, including all 605 incidents. `track_unknown_space: false` is doing precisely what
   the config says on both the local costmap and its `static_layer`. **11.7B's "103/133 footprint
   cells UNKNOWN" reading was a real observation of the *nvblox map*, but it is not the mechanism
   that makes MPPI fail** — indeed `map_fp_unknown` reached 129/133 in this episode too, in 33
   samples, and produced **zero** lethal cells.
2. **The obstacle (lidar) layer is ruled out.** Every incident had its nearest `/scan` return at
   **≥ 0.97 m** (595 of 605 above 1.0 m); `range_min` is 0.50 and the footprint half-length 0.48.
   FIX 3 (10.5) holds — no self-marking recurred.
3. **The lethal cells come from the `static_layer`, fed by nvblox `/map`, and they are a REAL
   obstacle.** `fp_lethal == map_fp_occ` **exactly, per sample, in 843/853 (98.8 %)** cases
   (max absolute difference 5). And the incidents are not scattered:

| where | incidents | mean lethal | mean `/map` occ | max unknown | min scan |
|---|---:|---:|---:|---:|---:|
| robot within 0.9 m of a curb face (\|x\| or \|y\| > 11.6) | **593 (98.0 %)** | 21.7 | 21.7 | 0 | 0.97 m |
| interior | 12 (2.0 %) | 2.9 | 0.8 | 0 | 1.69 m |

Every curb incident occurred at **\|x\| = 12.1–12.4 m**, and `dune_world.py` puts a
**boundary curb `CURB_H = 0.40 m`, `CURB_T = 0.20 m`, centreline `CURB_AT = 12.6 m`** (inner face
12.5 m) around the rim. A robot at x = 12.36 with a 0.48 × 0.18 m half-footprint **overlaps the
curb geometrically** (at the observed yaw 1.25 rad the footprint reaches x ≈ 12.68). nvblox's
cameras see a 0.40 m curb and mark it occupied — correctly. `/scan` does not: the p2l band is
−0.1…0.6 m in `base_link`, i.e. roughly 0.4…1.1 m in world z with the body at ~0.5 m, so a curb
whose top is at exactly 0.40 m sits at or below the very bottom of the band. Hence `scan_near`
0.97 m with the footprint sitting on a wall.

**So the stall class is:** *the explorer drives to a goal on the flat rim; the goal cell is
genuinely walkable and passes every WGF gate; but the robot's **footprint** at that goal overlaps
a mapped-occupied curb, `CostCritic consider_footprint: true` invalidates all 2,000 rollouts, and
MPPI cannot even back out.* This supersedes 11.7B, and it is **not** a costmap-configuration bug —
`unknown_cost_value` / `static_layer` need no change, and 11.9 rec 2's conditional ("if it shows
only NO_INFORMATION, the cause is elsewhere") resolves to: **the cause is elsewhere, and it is a
missing lateral-clearance gate on goal selection.**

The 12 interior incidents (mean 2.9 lethal cells, `/map` occ only 0.8) are a genuinely different,
much smaller effect — the 11.7D observation-edge artifact — and **not one of them produced a
stall**. 11.7D's conclusion stands and stays low priority.

### 12.8 Why the recovery chain could not shorten the pin

Every component behaved as designed and the composition still lost 27 wall minutes:

* the relay burned its 5 retries and declared `GOAL FAILED` loudly, 126 times (10.4 works);
* the gate latched each failure and dropped the explorer's 1 Hz republishes — `dropped=431`,
  `latches=29`, `cleared=29`, `retries=0` (11.2 works);
* the explorer blacklisted and picked a different goal, 32 times (its blacklist works);
* the stall-escape watchdog fired 6 times, each ending `robot broke free (moved 0.15–0.17 m)`,
  with the direction alternating +1/−1 as mandated (10.3 works).

The hole is that **no new goal helps when the *current pose* is invalid.** The escape watchdog is
the only component that can fix a bad pose, and its rate limit (**4 per 600 s**, 10.3) is
exhausted after ~7 minutes in that state; from then on the log reads
`stall detected … but escape suppressed: max-escapes(4/600s)` until the window rolls over. That
rate limit was chosen when escapes were rare last-resort events; against a persistent geometric
pin it is the binding constraint.

### 12.9 `wgf_validate` — the acceptance instrument. PASS

Run for the whole episode against the explorer's own stream (`/nav2x/explorer_way_point`):

```
goals_total = 3620  pass = 3620  fail = 0  unverifiable = 0
unique_goals (tol 0.3m) = 325
check               pass    fail     n/a
surface_exists      3620       0       0
z_match             3620       0       0
walkable            3620       0       0
headroom            3620       0       0
reachable           3620       0       0
cadence: mean=1.00s min=0.82s max=1.20s std=0.05s (n=3620)
```

**All five gates PASS, zero unverifiable, 3.1× the baseline's goal count**, and the 1.00 s cadence
holds across a run three times longer, so neither `gain_decay:=20` nor `stuck_timeout:=12` starves
goal production. Report: `~/handoff/spot/realbot_port/nav2x/expdune1/expdune1_wgf_report.json`.

Explorer-side WGF health: **0** `no support_surface` and **0** `robot cell not found` warnings
across 60 sim-minutes. 679 cycles logged the open-terrain `cluster centroid unreached by the
flood` scoring fallback (11.6's expected case), 44,138 cumulative projection-guard skips and 95
`min-hold` switch suppressions — `proj_guard_min_unknown:=0` again did not collapse production
(11.9 rec 6 confirmed a second time).

**Note the gates cannot catch 12.7's failure and should not be blamed for it.** Every pinned goal
was on genuinely walkable, reachable rim surface; WGF validates the goal *cell*, and the collision
is with the *footprint*. That is a gap in the gate set, not a violation of it.

### 12.10 Did the recommendations deliver?

| # | recommendation | verdict |
|---|---|---|
| 1 | `stuck_timeout` 25 → 12 | **Delivered.** The gate's own counter is the clean measure: baseline held its FAILED latch for `dropped=23` republishes over 1 latch = **23 sim s**; here `dropped=431` over 29 latches = **14.9 sim s mean** (−35 %), ≈ 60 → ≈ 42 wall s per bad goal. No side effect: 0 premature blacklists in the first 40 sim-min (first blacklist at t_sim ≈ 1,900). |
| 2 | run the corrected watcher and settle 11.7B | **Delivered, with the opposite answer to the one expected.** See 12.7. Do **not** change `unknown_cost_value` / `static_layer`. |
| 3 | `gain_decay` 12 → 20 to reach the north | **Delivered decisively.** y span +4.8 → +11.8; 66 of 299 unique goals beyond the old limit. See 12.5. |
| 5 | a 60 sim-minute episode | **Delivered.** And it earned its keep: it exposed both the saturation knee (support growth ~flat from t_sim 2,100 to 2,900) and the curb pin, neither of which a 19-minute run can show. `done=True` was still **never** reported and frontier voxels *rose* 357 → 3,540, so even at 60 minutes the explorer does not self-terminate — `complete_ticks` done-detection remains unexercised. |

### 12.11 Regressions and anomalies, honestly

* **29 hard `GOAL FAILED`s vs the baseline's 1.** All 29 fall in t_sim 2,405–3,245, i.e. all belong
  to the single curb pin. Outside that window the episode had **zero** hard failures across 40
  sim-minutes and 300 goals — better than baseline pro-rata. This is one incident, not a
  reliability regression.
* **Arrival rate 81 % → 74 %** for the same reason; duration-matched it is 87 %.
* **Efficiency 137.5 → 89.3 cells/m** — saturation plus the pin, not tuning. Duration-matched it is
  138.1, i.e. unchanged. **`gain_decay:=20` did not cost efficiency.**
* **`/map` occupied remains noisy and non-monotonic** (19,524 → 31,495 → 21,724 between
  checkpoints). 11.7D unchanged; still zero A\* fallbacks.
* **Sim rate 0.39× → 0.356×**, from the extra watcher plus the longer run. Budget ~2.8 wall
  minutes per sim minute for future episodes.
* **The checkpoint *observer* script was killed twice mid-episode** by the harness; the episode
  itself never lost a node (all 4 explorer-layer PIDs plus the watcher stayed up for the full
  10,116 s). No data was lost — the recorders write independently.
* Robot settled at **(6.69, −2.41, z 0.71)**; z 0.71 vs the usual 0.51 stance is the robot standing
  on a dune crest, not a posture fault.

### 12.12 Next lever — a footprint-clearance gate, in our own code

The single highest-value change is to stop issuing goals whose **footprint** would overlap mapped
obstacles. `nvblox_explorer.py` has no lateral-clearance parameter at all (only `head_clearance`,
vertical), so this cannot be a parameter change and the file is protected. **Put it in
`nav2x_explore_gate.py`, which already sits on the only automated `/way_point` path:** subscribe
`/map`, and drop any inbound goal whose footprint half-diagonal disc (≈ 0.51 m; use 0.55 m) covers
an occupied cell, letting the explorer's existing blacklist pick another. That is a ~30-line change
to an unprotected file we own, needs no protected-file edit and no costmap retune, and would have
prevented all 29 of this episode's failures.

Second lever, cheaper still and complementary: raise the stall-escape budget from **4 per 600 s**
to something that can outlast a persistent pin (e.g. 4 per 120 s, or an escalating yaw sweep after
N suppressions). Both are `nav2x_stall_escape.py` parameters.

Third: nothing here justifies touching the costmap config, the WGF gates, `LIN_FLOOR`/cap, or the
mapper. 10.10's contract is intact.

### 12.13 End state — explorer down, everything else live and idle

Explorer layer fully stopped by `nav2x_explore_stop.sh expdune1`; the footprint watcher was
SIGTERMed separately (its PID 31614 lingers as an unreaped **zombie** only because the container's
PID 1 is `sleep infinity` — `ps` shows no live explorer-layer process).

Publisher audit, explorer down:

| topic | pubs |
|---|---|
| `/way_point` | **1** (`nav2x_click_goal` — back to the human-only channel) |
| `/nav2x/explorer_way_point`, `/nav2x/explore_gate_status` | **0** (gone with the layer) |
| `/cmd_vel`, `/cmu_cmd_vel`, `/cmu_escape_cmd_vel`, `/nav2x_capped_cmd`, `/nav2x_ctrl_cmd` | 1 each |
| `/map`, `/scan`, `/odom`, `/nvblox_live/support_surface`, `/nvblox_live/frontier_voxels` | 1 each |
| `/nav2x/goal_status`, `/nav2x/escape_status` | 1 each |
| `/clicked_point` | 1 — the user's rviz, untouched all session |

30 s idle: `/cmd_vel` **219 messages, all zero**; `/way_point` 0 messages; drift **0.0000 m**.

Still running and untouched: `isaac-sim` (`spot_lidar_ros2.py`, `dune_world.usd`, log
`/isaac-sim/spot_stack_20260815_140201.log`), the **`s2dune3`** mapper (PIDs 30921 `statictf`,
30946 `nvblox_live_v2.py`) and the whole **`navdune1`** nav chain (PIDs 31347–31461). **The
episode's map is intact and live on `/map` and `/nvblox_live/support_surface` for RViz.**

Artifacts (host): `~/handoff/spot/realbot_port/nav2x/expdune1/` —
`expdune1_metrics.jsonl`, `expdune1_metrics.jsonl.final`, `expdune1_wgf_report.json`,
`expdune1_footprint.jsonl`, `expdune1_report.txt`, `expdune1_spot_pids.txt`.

Restart the explorer layer with:
```bash
docker exec -e PREFIX=expdune2 -e METRICS_PERIOD=20 \
  -e EXPLORER_EXTRA="-p stuck_timeout:=12.0 -p gain_decay:=20.0" \
  spot_container bash /root/nav2x_explore_isaac.sh
docker exec spot_container bash /root/nav2x_explore_stop.sh expdune2
```

## 13. S4 third episode — `expdune2`, ground-frontier explorer A/B, PARTIAL: stopped on user order at 20.3 sim-min, 2026-08-15

**Status: INCOMPLETE, PARTIAL RECORD. The episode was stopped at 20.3 of the planned 60
sim-minutes by an orchestrator-initiated stop on a direct user order (see §13.6) after the user
identified the `/map` crest defect documented in §13.7. Not a crash. The data that exists is
continuous and trustworthy; the conclusions it can carry are limited, and the limits are stated
per question below. The v1 candidate-placement control run was skipped and is queued.**

### 13.1 What was run

One-variable A/B against §12 (`expdune1`): identical stack, identical nav config, same
`dune_world` from a fresh spawn, fresh map, same escape budget, same
`stuck_timeout:=12.0 gain_decay:=20.0`. The only change was the explorer binary, swapped
via the launcher hook `EXPLORER_PY=/root/nvblox_explorer_gf.py`. No protected file was
touched.

Pre-flight verification:

- `nvblox_explorer_gf.py` md5 `ec525430e75305f5d3b004a033d4ac14`, identical host vs container.
- Unit suite re-run before the episode: **44/44 green**.
- Interface is a strict superset of v1: same node name `nvblox_explorer`, same 54 params with
  identical defaults (`stuck_timeout` and `gain_decay` map 1:1, no translation needed), plus
  22 `gf_*` params and a latched `/map` subscription. No launcher edit required.
- Goal wiring verified via `ros2 topic info -v`: explorer publishes only to
  `/nav2x/explorer_way_point`; `/way_point` publishers were the explore gate and `click_goal`
  only. Goals flowed through the gate, never direct.
- WGF gates and `wgf_validate.py` untouched (md5 `db4135c946bce887ba44de4c7fcc29bc`).

### 13.2 Three-way summary, duration-matched

Full-run rows are NOT comparable — `expdune2` covers 20.3 sim-min against `expdune1`'s 60.1.
The duration-matched cut is the only honest three-way comparison, and it is the same
~1160 s cut §12 already established because `expdune0` ran 19.3 sim-min.

| cut ~1160 sim-s | expdune0 | expdune1 (v1 tuned) | expdune2 (gf) |
|---|---|---|---|
| t_sim | 1148 s | 1165 s | 1160 s |
| support cells | 41,286 (+29,209) | 36,785 (+33,841) | **57,927 (+54,983)** |
| walkable | 37,967 | 34,410 | **53,380** |
| map free | 129,716 | 121,734 | **197,277** |
| frontier voxels | 2,672 | 2,223 | **5,180** |
| goals issued | 125 | 119 | 93 |
| arrived | 102 (82%) | 103 (87%) | **38 (41%)** |
| FAILED | 1 | 0 | 0 |
| escapes | 0 | 0 | 0 |
| path | 214.8 m | 245.1 m | 385.4 m |
| efficiency | 136.0 cells/m | 138.1 cells/m | **142.7 cells/m** |

Full-run figures for the record: `expdune2` t_sim 1220 s, t_wall 3638 s, rate 0.335x,
support 2,944 -> 59,534, walkable 2,915 -> 54,827, free 3,126 -> 206,612, occ 39 -> 18,682,
frontier 357 -> 5,150, 97 goals / 40 arrived / 0 FAILED / 14 ABORT / 0 escapes, path 405.4 m,
efficiency 139.6 cells/m. Gate: in=1195 fwd=1195 dropped=0 latches=0.

### 13.3 The three A/B questions

**(1) Candidate-goal placement — answered for gf, one-sided.**

Measured live with two new subscribe-only probes (`nav2x_goal_place_probe.py`,
`nav2x_cand_place_probe.py`; zero `create_publisher` calls in either, verified before deploy).
The candidate probe was added mid-episode at t_sim ~340 in response to the refinement that
the user's observation was about the GREEN CANDIDATE markers, not the chosen targets, so it
covers roughly the last 90% of the run.

gf candidate cloud, 6,893 pooled green (accepted) markers across 345 publishes:

| distance to nearest frontier voxel | gf green candidates |
|---|---|
| mean / median | 0.169 m / 0.100 m |
| p90 / max | 0.320 m / 1.600 m |
| within 0.5 m | 96.2% |
| within 1 m | 99.5% |
| beyond 2 m | 0.0% |

`/map` disc around the green markers: 59.9% free, 36.5% unknown, 3.6% occupied — i.e. they sit
on the free/unknown boundary, which is what a frontier goal should look like.

gf issued goals, 1,122 records / 90 unique: nearest-frontier mean 0.231 m, median 0.100,
max 1.442; 14.8% beyond 0.5 m, 1.9% beyond 1 m, 0.0% beyond 2 m; 0.0% had zero frontier
voxels within 2 m.

So under gf the user's observation does not reproduce: the green cloud is on the frontier.

**This remains one-sided.** No candidate data exists for v1 — the probe did not exist during
`expdune1`, and the planned v1 control run never happened because the stack was torn down.
What can be said about v1 comes only from its own logs, which describe issued targets, not
candidates: 1,772 `proj: cluster -> landing` events with inward pull mean 0.30 m / median 0.27 /
max 1.43 m, and 231 of 241 targets were direct frontier members. A mechanism that would
reconcile the user's observation with those numbers, and which is invisible in the issued-goal
layer, is that green markers are cluster CENTROIDS: an arc- or ring-shaped frontier cluster has
its centroid in free space even though every member voxel is on the frontier. That hypothesis
is untested.

**(2) Did the 0.55 m wall standoff prevent curb approaches? — NOT ANSWERED. The truncation
destroys this question.**

`expdune2` logged 0 curb-zone incidents in 91 footprint samples (11 lethal, all interior,
mean 3.91 lethal cells, max 8). That number is worthless on its own, because:

- `expdune1`'s first curb-zone lethal incident occurred at **41.3 sim-min**, twice as late as
  our truncation point.
- At a matched 1220-sim-s cut, `expdune1` also had **0** curb incidents and had not even
  entered the curb zone (max |xy| 11.03).

| curb metric (12.7 definition) | expdune0 | expdune1 full | expdune1 @1220 s | expdune2 (20.3 min) |
|---|---|---|---|---|
| footprint samples | 5 | 853 | 76 | 91 |
| lethal incidents | 3 | 605 | 6 | 11 |
| curb-zone lethal | 0 | 593 | 0 | 0 |
| samples in curb zone | 0 | 681 | 0 | 5 |
| robot max\|xy\| | 9.78 | 12.38 | 11.03 | 11.94 |
| min scan_near | 3.1 | 0.97 | — | 0.97 |

The one faint positive: gf DID reach the curb zone inside 20 min (max |xy| 11.94, 5 samples
there) without a single lethal incident, whereas `expdune1` accumulated 593 lethal in 681
curb-zone samples. Five samples is not evidence. **Settling this needs a run of at least
~45 sim-min.**

**(3) Coverage efficiency and arrival rate — answered, mixed.**

At matched duration gf mapped **+62% more support cells** than v1 (+54,983 vs +33,841) at
**better efficiency** (142.7 vs 138.1 cells/m), while walking 57% further (385.4 m vs 245.1 m).
On coverage, gf is clearly ahead.

The regression is arrival rate: **41% vs 87%** at the matched cut, with 0 FAILED and only 14
aborts. The gate counters point at the mechanism: gf dropped **0** republished goals against
v1's 431, meaning gf re-targets continuously and supersedes its own goals in flight rather
than holding one to completion. Combined with the higher path length and higher coverage this
looks like productive churn rather than failure, but it is unexplained and should not be
written off before the re-run.

### 13.4 WGF validator, verbatim

`expdune2`: `total=1212 pass=1212 fail=0 unverifiable=0 unique=78`
`per_check={'surface_exists': {'pass': 1212, 'fail': 0, 'na': 0}, 'z_match': {'pass': 1212, 'fail': 0, 'na': 0}, 'walkable': {'pass': 1212, 'fail': 0, 'na': 0}, 'headroom': {'pass': 1212, 'fail': 0, 'na': 0}, 'reachable': {'pass': 1212, 'fail': 0, 'na': 0}}`
`cadence={'n': 1212, 'mean_interval_s': 1.0116391185937244, 'min_interval_s': 0.4949999890000072, 'max_interval_s': 1.5449999649999882, 'std_interval_s': 0.09258946100843117}`

For comparison: `expdune0` 1170/1170 (127 unique), `expdune1` 3620/3620 (325 unique).
gf's goals pass every WGF gate, at the lower goal count implied by 20 min of running.

### 13.5 Explorer mechanism

`expdune2` (gf): 1,210 `gf-select` lines, edge-segments mean 18.93, scored/goals mean 16.44,
`map=y` on all 1,210, merged-segment cooldown non-zero on 352 (max 1). 540 flood fallbacks,
4 blacklists, 30 min-holds, 0 proj-guard rejections, all targets of type `proj(`.

`expdune1` (v1) for contrast: 1,772 proj events, 1,732 proj-guard rejections, 679 flood
fallbacks, 32 blacklists, 95 min-holds.

### 13.6 Why the episode ended early — orchestrator-initiated stop on user order

**Corrected record. Isaac Sim did not crash and there is no hardware-instability datapoint
here.** The orchestrator stopped the stack at 17:43 UTC on a direct user directive, in this
order: explorer layer (`nav2x_explore_stop.sh`), nav chain (`nav2x_stop.sh navdune2`), mapper
(`stop_map_sim.sh s2dune4`), then the sim (`run_isaac_stack.sh stop`, PIDs 1535994/1535999),
plus the watchdog. That documented sequence *is* the "orderly 35-second teardown" traced from
the logs. The user had identified the `/map` crest defect described in §13.7 and ordered all
episodes halted until it is fixed.

The directive arrived in this agent's inbox while it was inside a wait loop and was not acted
on here; the visible symptoms — sim stdout ending mid-operation on a routine odom line, then an
orderly `controller_server` lifecycle teardown 29 s later, then an rclpy shutdown of the mapper —
were the ordered stop, seen from below. No OOM, no NVRM/Xid, no segfault in the host journal,
because there was no fault.

**Two different actors, ~15 minutes apart.** An earlier draft of this section attributed the
stop to a concurrent `crestA_base` experiment reclaiming the stack. That is wrong. The 17:43
stop was the orchestrator on the user's order; the separate, authorized mapper-fix experiment
began later — its `nvblox_live_v2.py` edit at 17:57:33 and its own sim at ~17:58, on hardware
that was already free. It neither caused nor contributed to the truncation, and it now holds
the GPU by grant.

The truncation is therefore a scheduling fact, not a stability fact: the episode was ended at
20.3 of 60 planned sim-minutes because continuing would have burned ~2.4 more hours of GPU
mapping a world through a mapper known to be defective.

### 13.7 The `/map` crest defect, quantified from this episode

**The symptom is confirmed by this episode's data: crest columns stay UNKNOWN in `/map`.** The
causal account below is the user's and is consistent with everything measured here, but is not
itself proven by this data — no ray-coverage analysis was run. The sim mapper is cameras-only
(lidar deliberately excluded — §8), and the five body depth cameras sit low and look down-ish,
so the 0.3–0.8 m band of air above a dune crest is
never observed by any ray. Nothing clears it, so those columns never become free, and the
2D `/map` the explorer and Nav2 consume inherits the hole. A second, smaller effect adds
occupied speckle on steep crests: the height smoothing underestimates the crest, and grazing
returns leave stale marks that only clear when a later view happens to pass through them.

`expdune2` cannot produce a spatial crest-vs-flat `/map` table — no `/map` raster was snapshotted
during the run — but four independent instruments in the episode data all show the same hole.
All figures below are reproduced by `realbot_port/nav2x/crest_map_defect.py expdune2`; its output
is archived as `expdune2/expdune2_crest_map_defect.txt`.

**(a) The explorer never reached the crest band at all.** The nvblox support surface climbed to
`z_max = 0.45 m` by t_sim 840 s, i.e. the crests *were* reconstructed as walkable ground. The
goals issued off that surface were not:

| unique-goal support z | count |
|---|---|
| −0.05 m | 56 |
| +0.05 m | 47 |
| +0.15 m | 1 |
| ≥ +0.20 m | **0** |

104 unique goals, 103 of them at z ≤ 0.10 m, none anywhere in the 0.20–0.45 m crest band that
the support surface says exists. The explorer is not avoiding crests by policy — it scores
them out because the `/map` column above them is unknown, so they never look reachable.

**(b) The robot repeatedly stood on ground `/map` calls unknown.** From 91 footprint samples
(a footprint is 133 `/map` cells), measuring the `/map` state under the robot's own body — which
is by construction traversable floor:

| under-robot `/map` state | home area \|xy\|<4 | dune field \|xy\|≥4 |
|---|---|---|
| samples | 29 | 62 |
| mean footprint cells UNKNOWN | 5.9% | **13.6%** |
| samples with ≥1 unknown cell | 7 (24%) | 28 (45%) |
| worst single sample | 39% | **100%** (133/133) |

At `|xy| = 6.65` every one of the 133 cells under the standing robot was UNKNOWN in `/map`.
This is the exact case a *known-floor-implies-free* flag fixes for free, and the defect is
roughly 2.3× worse out in the dune field than in the flat home area.

**(c) Goals and candidates sit against a wall of unknown.** Over the 1 m disc around each
issued goal: 63.2% free, **35.1% unknown**, 1.7% occupied across all 1,122 records. Over 6,893
sampled green candidate markers: 60.0% free, **36.3% unknown**, 3.7% occupied. Every one of
these goals passed all five WGF gates including `reachable` — the support surface knows the
ground is there; `/map` does not.

Part of that unknown is observation lag rather than a permanent hole. Taking the 104 unique
goals at their FIRST sighting (the `/map` the explorer scored against when it chose the goal)
versus their LAST sighting (after the robot had driven toward them):

| 1 m disc around unique goals | free | unknown | occupied |
|---|---|---|---|
| when chosen | 62.7% | **35.2%** | 2.1% |
| after approach | 78.8% | 19.7% | 1.5% |

So roughly 44% of the unknown around a goal does clear once the robot gets close — but the
explorer has to plan through the 35% version, and a fifth of the disc is still unknown even
after the robot has been there. The residual is the crest band.

**(d) Global occupancy is inflated and unstable.** At the end of the episode the support
surface called 54,827 of 59,534 cells walkable (92.1%), while the `/map` it fed showed 206,612
free / 18,682 occupied / 54,547 unknown in bounds — 19.5% of in-bounds cells still unknown after
20 minutes of driving, and occupied running at 8–19% of *known* cells throughout. Occupied is
also non-monotonic (23,569 at t 960 → 25,433 peak → 18,682 at t 1220): marks appear and later
clear when a view finally passes through, which is the stale-grazing-mark signature.

Honest limit on (d): the occupied cells cannot be localized to crests from this data. The five
footprint samples that had an occupied `/map` cell under the robot were all at `|xy| < 0.6`, i.e.
start-pose self-marking, not crest speckle. The unknown half of the defect is measured here; the
occupied-speckle half is consistent with these numbers but is not proven by them.

**Consequence for the A/B:** crest-blind `/map` taxed *both* explorers, v1 and gf, in the same
direction — it removed the entire crest band from the reachable set. That does not invalidate
the matched-duration comparison, but it does mean neither explorer was ever asked the question
the dune world exists to ask.

### 13.8 Verdict and recommendation

gf is **promising but NOT yet qualified** as the S4 standard:

- Coverage and efficiency: gf wins at matched duration, clearly (+62% support cells, 142.7 vs
  138.1 cells/m). This survives the truncation.
- Goal quality: clean — WGF 1212/1212, 0 FAILED, 0 escapes.
- Candidate placement: excellent for gf (96.2% within 0.5 m of frontier, on-frontier), but the
  v1 side was never measured, so the comparison the user asked for is unfinished.
- Curb standoff, the headline reason gf exists: **unmeasured**, because the run stopped 21
  sim-min before the regime where v1 failed. Needs ≥ 45 sim-min.
- Arrival rate: an unexplained **41% vs 87%** regression, mechanism localized to gf superseding
  its own goals in flight (0 gate drops vs v1's 431) but not explained. **This must be
  investigated before gf ships as the S4 standard**, independently of the re-run.

Do not promote gf on this episode.

**Queued work, blocked on the mapper fix.** `expdune3` (full 60 sim-min, both probes armed from
t=0, exclusive GPU window) and the ~8 sim-min v1 candidate-placement control are QUEUED pending
the `map-fix` agent shipping the lidar z-split plus known-floor-implies-free change. Waiting is
the better experiment anyway: crest-blind `/map` was taxing both explorers, and re-running the
A/B on a map that can actually represent a dune crest is the only way the curb question and the
crest-climbing question get asked at all. No episodes until that ships.

One design decision is open and belongs to the user: run the `expdune3` + v1-control **pair on
the fixed mapper** (current leaning — both arms share one mapper, comparable to each other but
not byte-comparable to §11–§13), or restore `/root/nvblox_live_v2.py.pre-crestfree`
(md5 `9da5f763df86d83b80d5d6c4104e9966`, the exact pre-`expdune2` bytes) for continuity with the
old baseline. Nothing has been restored; `/root/nvblox_live_v2.py` currently holds the
`crestfree` variant (md5 `4524639d5e856b49f3279ec77f346267`). **Whichever is chosen, `expdune3`
must record its mapper build md5 in this document, or it will not be comparable to
`expdune0`/`expdune1`/`expdune2`.**

Artifacts (host): `~/handoff/spot/realbot_port/nav2x/expdune2/` — `expdune2_metrics.jsonl`,
`expdune2_wgf_report.json`, `expdune2_footprint.jsonl`, `expdune2_goalplace.jsonl`,
`expdune2_candplace.jsonl`, `expdune2_spot_pids.txt`, the node logs, and
`sim_spot_stack_20260815_182305.log` (the sim's own log through the stop).
New instruments, host copies in `realbot_port/nav2x/`: `nav2x_goal_place_probe.py`,
`nav2x_cand_place_probe.py`, `crest_map_defect.py`, `nav_nvblox_isaac_ab.rviz`.
Derived outputs in `expdune2/`: `expdune2_threeway_analysis.txt`,
`expdune2_crest_map_defect.txt`.
Analyzer: `analyze_ab.py` (reproduces §11/§12 published figures exactly; run
`python3 analyze_ab.py expdune0 expdune1 expdune2`).

---

## 14. Mapper crest fix — the spatial table §13.7 could not produce, and the fix that ships, 2026-08-15

Owner: map-fix agent. Answers the work queued at the end of §13.8. **Seven live mapper configs
were run on `dune_world`, all against ONE sim session and ONE scripted trajectory generator, plus
a three-config obstacle-preservation control.** Everything is stopped again; the sim was launched
for this work and torn down after it.

No protected file was edited. Both new behaviours are **flag-gated and default OFF**, so with no
env set the mapper is bit-identical to the `expdune0/1/2` build (proven by unit test G, "flag OFF
== legacy 6-arg call", and by the fact that config (i) below reproduces the shipped behaviour).

### 14.1 Mechanism — confirmed, and the occupied half has a different proximate cause

§13.7's account of the UNKNOWN half is **confirmed**: the 0.30–0.80 m band above a dune crest is
never observed, so `floor_relative_costmap_grid` finds no valid in-band ESDF sample and the column
publishes −1 forever, while the 3D support surface maps the same crest perfectly.

§13.7 attributed the OCCUPIED speckle to "height smoothing underestimates the crest". **That is
not the dominant mechanism, and the real one is sharper.** Read `sf_compute` in
`nvblox_live_v2.py`: a column only gets `has_surface = True` if the voxel immediately above its
surface is *observed free* (`~unknown_p1`). On a crest, that voxel is precisely the air the
cameras never see — so the crest gets **no support height at all**, `nn_resample_support_height`
returns `known = False`, and the column falls through to the **fallback body-relative band**,
which on the Isaac Spot (`base_link` z = 0.505 standing, `CM_BODY_ZLO/ZHI` = −0.38/+0.12) is
absolute **z ∈ [0.125, 0.625]**. A 0.20–0.31 m dune crest sits *inside* that band. **The crest
marks itself as an obstacle.** Both halves of the defect are therefore one root cause — the
unobserved air denies the column its free evidence *and* its floor anchor. Unit test I in
`test_floor_band.py` reproduces it in four lines: same crest, no known floor → 100; known floor →
0. A geometric-smoothing underestimate could not do this on its own: with the 20° slope cap the
terrain cannot come within `obstacle_thresh` (0.10 m) of a band bottom 0.30 m above its own floor
unless H is wrong by >0.20 m, which is a missing anchor, not a smoothing error.

### 14.2 What was implemented (three independent flags)

| flag | file | default | what it does |
|---|---|---|---|
| `MAP_LIDAR=1` (+ `LIDAR_Z_MIN_REL_BODY`, `LIDAR_MAX_INTEG_DIST`, `LIDAR_MIN_RANGE`, `LIDAR_CLOUD_TOPIC`) | `run_map_sim.sh` | `0` | **FIX A.** Re-enables `/Spot/Velodyne_Puck/point_cloud` as a mapper input with the hardware z-split. Uses the machinery already in v2 (`_lidar_z_split`, `na/ne/vfov`); nothing new in the mapper. |
| `cm_free_if_known_floor` (`CM_FREE_IF_KNOWN_FLOOR`) | `nvblox_live_v2.py` | `false` | **FIX B.** A column with a known support height and no *observed occupied* sample in its band publishes FREE instead of UNKNOWN. Applied inside the pure reducer, before `grid[occ] = 100`, so observed-occupied always wins. |
| `cm_h_max_k` (`CM_H_MAX_K`), `cm_h_max_step` | `nvblox_live_v2.py` | `0`, `0.15` | **Crest guard.** `max_fill_support_height`: a (2k+1)² MAX-and-FILL of the support height, so the steep-crest columns sf_compute refused keep the floor-relative band instead of dropping to the body band. Gated by step continuity — see 14.5. |

FIX B alone cannot fix the occupied half (it never touches an occupied cell, by construction), and
the guard alone cannot fix the unknown half. The measured split below shows exactly that.

### 14.3 Method

* **One sim session** (`dune_world.usd`, `run_isaac_stack.sh`, `/clock` 31.6 Hz, depth 10.2 Hz,
  lidar 1.18 Hz standing). Mapper restarted per config; sim never restarted, so physics, render
  and policy are identical across configs.
* **`crest_drive.py`** (new): closed-loop waypoint follower publishing `/cmd_vel` directly (nav
  chain down), with the §9.3 gait constraints baked in (`vx` 0.30 constant, `|wz| ≥ 0.06`
  sign-dithered every 1.5 s). Closed loop, not open-loop segments, so every config traces the
  same polyline. Explicit zero Twist on every exit path. Logs odom at ~140 Hz to CSV.
  Dune route: `(0,0) → (4.5,−1.7) → (8.0,−1.5) → (7.0,2.0) → (3.7,3.4) → (0,0.5) → (0,0)`,
  20.7 m planned, crossing two dune massifs with true crests to 0.26 m.
* **`crest_probe.py`** (new): scores one latched `/map` + one latched
  `/nvblox_live/support_surface` against the **authored** height field
  (`dune_ztrue.npy`, 221², exported from `dune_world.build_terrain()` — ground truth, not another
  estimate). Reports the terrain-band table, floor integrity, walked-cell false positives and
  support-surface error, and dumps the raster to `.npz` for offline cross-analysis.
* Two evaluation masks. **Planned-corridor** = cells within 3.0 m of the planned polyline —
  identical for every config by construction, but penalises a run whose robot stalled early.
  **Common** = cells within 2.5 m of *every* run's actual path (21,534 cells; 1,001 crest,
  17,575 flat) — immune to trajectory differences, which is why it is the headline.
* Honest caveat: the stage-1d policy stalls on uphill starts, so path length varied 15.4–20.2 m
  across runs (every run logged in `crestfix_2026-08-15/drive*.log`). That is why both masks are
  reported; the common mask exists precisely to remove it.

### 14.4 The three-config comparison (and four more)

Crest = ground-truth terrain height ≥ 0.20 m. Flat = < 0.05 m. "walked OCC" = occupied cells
under the robot's own footprint, which are false positives by construction.

**Common mask** (the trajectory-independent number):

| # | config | crest FREE | crest OCC | crest UNK | flat OCC | flat UNK |
|---|---|---|---|---|---|---|
| i | **baseline, cameras-only (shipped)** | **0.1 %** | 26.8 % | 73.1 % | 0.00 % | 4.6 % |
| ii | FIX A, lidar z-split −0.3, integ 10 m | **100.0 %** | 0.0 % | 0.0 % | 0.14 % | 0.0 % |
| iii | FIX A + FIX B + guard (ungated) | **100.0 %** | 0.0 % | 0.0 % | 0.62 % | 0.0 % |
| iv | FIX B + guard (ungated), cams-only | **100.0 %** | 0.0 % | 0.0 % | 0.00 % | 0.0 % |
| v | FIX B alone, cams-only | 72.0 % | 28.0 % | 0.0 % | 0.00 % | 0.0 % |
| iv\* | **FIX B + guard (step-gated), cams-only — SHIPS** | **100.0 %** | 0.0 % | 0.0 % | 0.00 % | 0.0 % |
| vi | FIX A (integ 5 m) + FIX B + guard | 98.7 % | 1.3 % | 0.0 % | 0.28 % | 0.0 % |

**Planned-corridor mask** (46,516 cells; includes ground a stalled run never approached, so the
UNKNOWN column here also measures coverage):

| # | config | crest F / O / U % | flat OCC cells | occ clusters (≤6) | support RMS | walked OCC | path |
|---|---|---|---|---|---|---|---|
| i | baseline | 6.8 / 39.8 / 53.3 | 55 (0.18 %) | 4 (0) | 0.057 m | **0** | 18.8 m |
| ii | FIX A (10 m) | 99.4 / 0.6 / 0.0 | 278 (0.92 %) | 19 (4) | 0.091 m | **0** | 20.0 m |
| iii | A+B+guard ungated | 96.2 / 3.8 / 0.0 | 156 (0.51 %) | 9 (0) | 0.089 m | **0** | 15.9 m |
| iv | B+guard ungated | 80.0 / 17.9 / 2.2 | **0** | 0 | 0.059 m | **0** | 19.8 m |
| v | B alone | 36.9 / 42.2 / 20.9 | **0** | 0 | 0.058 m | **0** | 15.5 m |
| iv\* | **B+guard step-gated** | 75.6 / 15.6 / 8.8 | **0** | 0 | 0.058 m | **0** | 15.4 m |
| vi | A(5 m)+B+guard | 98.6 / 1.4 / 0.0 | 257 (0.85 %) | 11 (1) | 0.107 m | **0** | 20.2 m |

Read the two together: iv and iv\* differ by 4 points of crest FREE on the corridor mask and by
**nothing at all** on the common mask — the difference is 4.4 m of walking, not the step gate.

**Nothing real was erased.** Of the cells that went baseline-OCCUPIED → FREE, the authored terrain
slope is at most **14.3°** (iv\*, 2,781 cells) / **14.5°** (ii, 5,254 cells) — and 14.5° is the
maximum slope anywhere in the authored field, comfortably under the 20° walkability cap. **0.00 %
of the freed cells sit on terrain steeper than 20°.** Heights 0.01–0.30 m, i.e. dunes. There are
also 430 (iv\*) / 155 (ii) cells that went FREE → OCCUPIED; those are on ≤14.1° terrain too, i.e.
residual self-marking that moves around between runs, not new obstacles.

### 14.5 The obstacle-preservation control — and the regression it caught

The dune route contains no genuine obstacle, so it cannot answer "does this erase real
structure". A second route was run to the authored 0.40 m boundary curb
(`(0,0) → (5,0.3) → (9,0.3) → (11.5,0.3) → back`), scoring the curb face at x ∈ [12.5, 12.8]:

| config | curb cells | OCCUPIED | FREE | closest approach |
|---|---|---|---|---|
| baseline | 360 | **360 (100 %)** | 0 | x = 11.62 |
| B + guard, **ungated** fill | 360 | **220 (61 %)** | **140** | x = 10.87 |
| B + guard, **step-gated** fill | 360 | **360 (100 %)** | 0 | x = 11.68 |

**The ungated guard freed 39 % of a real obstacle.** Mechanism: the curb's own narrow top
registers a support surface at 0.40 m, and an ungated MAX-fill let the columns beside it inherit
H = 0.40, lifting the band to [0.70, 1.20] — clean over the top of the thing it is supposed to
mark. FIX B is provably not the culprit (it cannot turn an observed-occupied cell free; the freed
cells read FREE, i.e. band sampled and clear, not UNKNOWN).

Fix: `max_fill_support_height` now takes `step_max` and **refuses to fill or lift across a real
step** — where the valid neighbours span more than `cm_h_max_step` (0.15 m, the same gate
`sf_compute` uses for `step_max`), the column keeps its own value and its own known/unknown
status, so a low obstacle keeps marking itself through the body band. A dune crest spans ≤ 4 cm
inside a k=1 window at `fr_res` 0.10 under the 20° cap, so terrain is untouched by the gate —
confirmed both by unit tests H2 and by iv vs iv\* being identical on the common mask.
**Anyone re-enabling the guard must keep `cm_h_max_step > 0`.**

### 14.6 The Webots "sim lidar corrupts the TSDF under motion" finding vs Isaac — verdict

**It does not reproduce as stated, and the real cost is different and measurable.** Support-surface
RMS height error vs the authored field, bucketed by distance from the walked path:

| config | 0–1.5 m | 1.5–3 m | 3–6 m | 6 m+ |
|---|---|---|---|---|
| i baseline (cams-only) | 0.059 (n=5441) | 0.054 (n=4368) | 0.049 (n=1020) | — |
| ii FIX A (lidar, integ 10 m) | **0.062** (n=5550) | 0.109 (n=4994) | 0.265 (n=4015) | 0.394 (n=1342) |
| iv\* B+guard (cams-only) | 0.062 (n=3995) | 0.054 (n=4078) | 0.050 (n=824) | — |

**Inside the camera horizon the lidar does not corrupt the floor at all** — 0.062 vs 0.059 m RMS,
a wash, with the robot walking the whole time. What the lidar adds is a **long-range, low-accuracy
support surface**: 2× the error at 1.5–3 m, 5× at 3–6 m, and a whole population of points at 6 m+
that the cameras never produce, at 0.394 m RMS. That is grazing incidence at range, not motion
corruption. The knock-on is real, because the costmap band anchors to that H: flat-ground occupied
cells go 55 → 278 (5×) and small speckle clusters 0 → 4.

Clamping the integration distance does **not** buy it back: config vi (`LIDAR_MAX_INTEG_DIST=5.0`)
still measured 0.107 m overall RMS and 257 flat-occupied cells. The bad returns are at 1.5–5 m,
inside any useful cap.

So the Webots ban was directionally right for the wrong reason, and it is **not** a reason to
avoid lidar if long-range coverage is what is wanted: FIX A more than triples the mapped free area
(26k → 173k free cells on the same walk, 3 m → 10 m horizon) and is the only config that reaches
100 % crest FREE *and* wide coverage. It is simply not needed for the crest problem.

### 14.7 Shipping recommendation and the exact config for `expdune3`

**Ship FIX B + the step-gated crest guard, cameras-only. Leave FIX A off.** It delivers the same
100 % crest FREE on the common mask as the lidar configs, with **zero** cost anywhere measured:
flat-ground occupied 55 → **0** cells (better than baseline), 0 speckle clusters, support RMS
unchanged (0.058 vs 0.057), 0 false-occupied walked cells, and the 0.40 m curb still 100 %
occupied. No sensor change, no extra GPU or bandwidth, no `/scan` interaction.

```bash
docker exec -e PREFIX=expdune3map \
  -e CM_FREE_IF_KNOWN_FLOOR=true -e CM_H_MAX_K=1 \
  spot_container bash /root/run_map_sim.sh
# MAP_LIDAR defaults to 0; CM_H_MAX_STEP defaults to 0.15 via cm_h_max_step. Verify in the log:
#   "costmap KNOWN-FLOOR-IMPLIES-FREE ON" and "costmap CREST GUARD ON ... step gate 0.15 m"
```

**Mapper build md5 to record in `expdune3`: `2eda639f1cf8b4a590a8979af6a5b9f1`.** This supersedes
the `4524639d…` quoted at the end of §13.8, which was the pre-step-gate build and **must not be
used** — it is the variant that frees 39 % of the curb. The exact pre-crest-fix bytes remain at
`/root/nvblox_live_v2.py.pre-crestfree` (`9da5f763df86d83b80d5d6c4104e9966`) on both sides if the
user prefers byte-continuity with §11–§13 instead.

Take FIX A only if `expdune3` turns out to want the 10 m horizon; then the far-field support
error must be handled first (weight cameras over lidar in `sf_compute`, or a range-dependent
support-confidence gate — neither is implemented, and `LIDAR_MAX_INTEG_DIST` is proven not to be
the answer).

### 14.8 Limits of this measurement, honestly

* **One world, one obstacle.** `dune_world` contains exactly one piece of real vertical structure
  (the 0.40 m curb) and its steepest terrain is 14.5°. The known-floor rule is only as safe as the
  support surface underneath it; a world with overhangs, tables, or a >20° step would exercise
  paths this test cannot reach. The synthetic suite covers the logic (observed-occupied wins,
  unknown-floor columns stay unknown, the step gate), the live run covers one obstacle.
* **The guard is the sharper instrument and the sharper risk.** FIX B can only ever convert
  UNKNOWN → FREE. The guard moves the band anchor, which is what caught the curb; keep
  `cm_h_max_step` at 0.15 and `cm_h_max_k` at 1.
* **Path length varied 15.4–20.2 m** because the stage-1d policy stalls on uphill starts (see
  §9.8, §12.6 — same failure family). The common mask removes this from the headline; the
  corridor mask still carries it.
* Crest sample in the common mask is 1,001 cells. The corridor mask carries 4,664.
* Every figure is reproducible: `crest_probe.py --truth dune_ztrue.npy --traj <run>.traj.csv --wp
  "<polyline>"`. Rasters, trajectories and probe JSON are archived.

### 14.9 Files and end state

| file | host | container | md5 (identical both sides) |
|---|---|---|---|
| `nvblox_live_v2.py` **(edited)** | `~/handoff/spot/realbot_port/` | `/root/` | `2eda639f1cf8b4a590a8979af6a5b9f1` |
| `nvblox_live_v2.py.pre-crestfree` (backup) | same | `/root/` | `9da5f763df86d83b80d5d6c4104e9966` |
| `run_map_sim.sh` **(edited, new env knobs)** | same (new host mirror) | `/root/` | `7e4f752ec9ea2d11e244a63f19a2b4b7` |
| `run_map_sim.sh.pre-crestfree` (backup) | same | `/root/` | `5d24426ad8f444ec5e20eade42c265df` |
| `test_floor_band.py` **(extended: G, H, H2, I)** | same | `/root/` | `1169909c3bee7766515774a910274b7b` |
| `test_cmspeckfix.py` (new host mirror, unchanged) | same | `/root/` | `04e5fe7bdd053fe1b89e00c738677ed1` |
| `crest_drive.py` **(new)** | same | `/root/` | `783c483753c887d6dd4876a1c29ff0da` |
| `crest_probe.py` **(new)** | same | `/root/` | `f673ea7fc87557f2fd192fc02a9d0d97` |
| `dune_ztrue.npy` **(new, ground truth)** | same | `/root/` | `e5bdbe4284b0cdc6aa2400802d6e3a40` |

Both synthetic suites pass against the deployed file, in-container:
`python3 /root/test_floor_band.py /root/nvblox_live_v2.py` → *all checks PASS* (42 checks, 20 of
them new: G = known-floor-implies-free incl. the OFF-is-bit-identical assertion, H/H2 =
`max_fill_support_height` and its step gate, I = the end-to-end body-band crest self-marking),
`python3 /root/test_cmspeckfix.py /root/nvblox_live_v2.py` → *ALL PASS*.

Per-run probe JSON, `/map` rasters and drive logs: `~/handoff/spot/realbot_port/crestfix_2026-08-15/`
(`crest{A..G}_*.probe.json`, `curb{A,B,C}_*.probe.json`, `drive{A..J}.log`); trajectories and
`.npz` rasters remain in `spot_container:/root/nav2x_logs/crest*|curb*`.

**End state: everything STOPPED.** `run_isaac_stack.sh stop` killed the sim by verified PID (0
`spot_lidar_ros2` processes left); `stop_map_sim.sh` tore down every mapper by recorded PID (0
`nvblox_live_v2.py`, 0 `static_transform_publisher` left); no nav chain, no explorer, no drive or
probe process. GPU back to 280 MiB. Both containers Up and untouched. The **user's own `rviz2`
(PID 112024, `nav_nvblox_isaac_ab.rviz`) is still running** — it was not started by this work and
was left alone.
