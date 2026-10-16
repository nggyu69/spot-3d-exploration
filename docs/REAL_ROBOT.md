# Real robot: Boston Dynamics Spot + VLP-16 + ROS 2 Humble stack

> **Last validated on hardware: 2026-07 (sessions of 2026-07-20 to 2026-07-26).** The robot is no
> longer available, so nothing here can be re-tested, and nothing added after July (the Isaac 6.1
> port, the crest fixes, frontier seal v2, the explorer latchfix) has ever run on hardware.
> Treat this as the last known-good recipe, not a verified procedure.

Operational sources: `docs/reports/HARDWARE_PORT_CHECKLIST.md` (the bring-up bible),
`docs/reports/sessions/2026-07-21_realday2-fixes-and-nav-verdict.md` (proven launch recipe),
`docs/reports/sessions/2026-07-23_nav2-hardware-port-and-costmap-debug.md` (Nav2 port and
hardware findings), `docs/reports/sessions/2026-07-26_terrain-locomotion-stage1b.md` Part A
(proven mapping config).

## What was and was not validated on the robot

| stage | hardware status (as of 2026-07-26) |
|---|---|
| Spot driver + raw VLP-16 bypass (`/velodyne_points` ~9.7-11.8 Hz) | worked, every session |
| RTAB-Map `map -> spot/odom` (lidar ICP + proximity closures, `use_camera:=true` visual closures) | ran; a visual GlobalClosure on revisit was never observed on hardware |
| Cameras-only nvblox, v2 floor-relative band + speckle fixes | **user-verified**: clean `/map`, sub-38 cm box visible (2026-07-24/26) |
| Nav2 MPPI chain (`run_nav2_real.sh`) | ran on hardware 2026-07-22/23 (`nav2r1`-`nav2r13`) during costmap debugging. The checklist go/no-go gates (§5) were never all passed; the far-field local-costmap noise verdict and the lateral-floor test were still open when the robot went down |
| Explorer on hardware | ran with the older CMU nav chain (`real16C`) and in manual-drive evaluation (`real17E`); **never** with the Nav2 chain |
| CMU nav chain (`real_robot/legacy_cmu/`) | the rollback chain; needs the CMU workspace (`cmu_ws`), which is not shipped |

## Credentials and addresses

Copy `.env.example` to `.env` (gitignored) and fill in `SPOT_IP`, `BOSDYN_CLIENT_USERNAME`,
`BOSDYN_CLIENT_PASSWORD`. `spot_ros2` reads these from the environment and they take precedence
over `spot_ros_config.yaml`, whose credential lines were removed for this repo. The real-robot
compose service (`stack-real` in `docker/compose.yaml`) reads `.env` through `env_file`;
`docker/README.md` §5 has this run order written as `docker compose` commands. The commands
below use `$SPOT_IP` and are written as they ran during development, in a container named
`spot_container`; the compose services have no fixed container name, so use
`docker compose -f docker/compose.yaml exec stack-real <cmd>` instead of
`docker exec spot_container <cmd>`. `stack-real` keeps the launchers' shared-memory FastDDS
profile (`fastdds_largemsg.xml`), since every real-robot participant runs in that one container.

> The Dockerfile was written and statically checked against the original environment but has
> never been built (the authors' machine lacked disk space). Expect small fixes on first build.

## Topology

```
 Spot CORE I/O (payload computer)            laptop host                    stack container (--network=host)
  coreio_velodyne_forward.py   ──TCP 2369──►  ssh -L 2369 tunnel
  (passive AF_PACKET tap on                   laptop_velodyne_recv.py ──UDP 127.0.0.1:2368──► velodyne driver
   the VLP-16 UDP 2368 stream)                                                                 -> /velodyne_points
 Spot body  ◄─── BD SDK over WiFi ────────────────────────────────────────────────────────►  spot_ros2 driver
                                                                                               /spot/odometry, TF,
                                                                                               /spot/depth_registered/*
```

The robot's own `velodyne_service` streams the VLP-16 at only ~3 Hz to the SDK; the bypass taps
the raw UDP packets on the CORE I/O instead (~11.8 Hz with a charged battery).

## Bring-up

Robot-side steps are run by the operator. Keep the tablet away: **a tablet stand or move steals
the motor lease silently** (commands are accepted, nothing moves). Stand the robot through the
driver's `/spot/stand` service. Battery swaps reset the lease and the odom origin (restart
mapping afterwards).

### 1. VLP-16 bypass (3 terminals, leave running)

```bash
scp -P 20022 real_robot/coreio/coreio_velodyne_forward.py spot@$SPOT_IP:/tmp/   # if the CORE I/O /tmp was wiped
ssh -p 20022 spot@$SPOT_IP                    # then on the CORE I/O: sudo python3 /tmp/coreio_velodyne_forward.py
ssh -p 20022 -N -L 2369:127.0.0.1:2369 spot@$SPOT_IP
python3 -u real_robot/host/laptop_velodyne_recv.py       # on the laptop host; expect ~750 pkt/s
```

The forwarder serves one client at a time; kill stale receivers first.

### 2. Spot driver (stack container)

```bash
docker exec -it spot_container bash -lc \
  'source /opt/ros/humble/setup.bash && source /root/spot_ws/install/setup.bash && \
   ros2 launch spot_driver spot_driver.launch.py \
     config_file:=/root/spot_ws/src/spot_ros2/spot_driver/config/spot_ros_config.yaml \
     publish_point_clouds:=False launch_rviz:=False depth_registered_mode:=from_nodelets'
# power + stand (not the tablet):
docker exec -it spot_container bash -lc 'source /opt/ros/humble/setup.bash && source /root/spot_ws/install/setup.bash && \
   ros2 service call /spot/power_on std_srvs/srv/Trigger && ros2 service call /spot/stand std_srvs/srv/Trigger'
```

`depth_registered_mode:=from_nodelets` is required: it produces the registered depth images
nvblox and RTAB-Map's camera closures consume. `config_file:=` needs an absolute path.
`spot_ros_config.yaml` sets `cmd_duration: 1.0`, `use_velodyne: True`, all 5 cameras,
`rgb_cameras: False` (greyscale body cameras).

### 3. Mapping: RTAB-Map + cameras-only nvblox (one command)

Proven real mapping config (2026-07-24/26):

```bash
docker exec -it -e PREFIX=mapN -e NVBLOX_VARIANT=v2 -e OBSTACLE_THRESH=0.10 \
  -e CM_H_MEDIAN_K=1 -e CM_DESPECKLE=6 spot_container bash /root/run_map_real.sh
```

It sweeps stale mapping processes, launches `/root/spot_nvblox_mapping.launch.py
odom_source:=rtabmap rtab_restart_map:=true nvblox_camera:=true use_camera:=true run_nvblox:=false
frontiers:=false rviz:=true use_sim_time:=false`, waits for TF `map -> spot/body`, then starts
nvblox v2 with the proven noise settings baked into the script (`FRONTIER_PERIOD=1.0
YAW_GATE_RADS=0.25 TRANS_GATE_M=0.05 TRANS_GATE_MAX_SKIP_S=10.0 OCCL_CULL=true OCCL_ABOVE_M=0.20
OCCL_SIDE=1 OCCL_BELOW_M=0.25 LIDAR_Z_MIN_REL_BODY=-0.3 DEPTH_MIN_VALID_NEIGHBORS=5
DEPTH_CAM_MAX_RANGE=2.5 DESPECKLE_MAX_CLUSTER=6 DESPECKLE_PERIOD_S=5.0`, all 5
`/spot/depth_registered/<cam>/image` topics). Verify `depth CAMERA fusion ON` in
`/root/nav2x_logs/mapN.nvblox.log`. Ctrl-C stops both, or `bash /root/stop_map_real.sh mapN`.

`DEPTH_CAM_TOPICS` is mandatory for camera fusion (comma-separated string, no brackets);
without it the map has walls but no floor. RTAB-Map's own grids are remapped to `/rtabmap/*`
because nvblox must be the sole `/map` publisher.

Only `odom_source:=rtabmap` is part of this repo's pipeline. The launch file also contains
`leg`, `slam`, `kissicp`, `genz`, `cuvslam`, `cuvslam_rgbd`, `fastlio`, `pointlio` and `graphnav`
branches from earlier experiments; most need workspaces (`/root/lio_ws`, cuVSLAM, an external
IMU) that are not shipped.

**TF gate before any goal**: `ros2 run tf2_ros tf2_echo map spot/body` and
`ros2 run tf2_ros tf2_echo map spot/odom` must both succeed (checklist §2a).

### 4. Nav2 chain (manual click goals first)

```bash
docker exec -e PREFIX=nav2rN -e SCAN_SOURCE=merged spot_container bash /root/run_nav2_real.sh
# the last hardware session also used:  -e CAM_Z_MIN=-0.38 -e DEPTH_CAM_MAX=1.8 -e CAM_EDGE_JUMP=0.10
```

Chain: `pointcloud_to_laserscan` (or `nav2r_cloud_merge.py` + p2l with `SCAN_SOURCE=merged`,
which fuses the lidar and the 5 depth cameras into one instantaneous cloud so low obstacles in the
VLP-16's ~1.9 m near-blind disk reach `/scan`) -> `nav_safety.py` (sole `/spot/cmd_vel`
publisher) <- `nav2r_cap_floor.py` (cap 0.30 / 0.4, floor 0.15) <- MPPI `controller_server`
(`nav2r_mppi.yaml`) <- `nav2r_goal_relay.py` (A* on `/map`) <- `/way_point` <-
`nav2r_click_goal.py` (RViz "Publish Point"). Real caps differ from sim: Boston Dynamics' own
controller silently ignores forward commands below ~0.13-0.15 m/s, hence `LIN_FLOOR=0.15`.

Sanity within ~15 s: `/scan` non-zero (otherwise nav_safety freezes all forward motion by
design), `ros2 lifecycle get /controller_server` = `active`, `/map` has a message, the relay log
shows "FollowPath server up". Live stop-cause verdicts: `python3 /root/nav2r_forensics.py`
(with `FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_largemsg.xml`).

Follow checklist §4 (click-goal protocol, lateral-floor test) and pass every §5 go/no-go gate
before adding the explorer.

### 5. Explorer (after the §5 gates)

```bash
docker exec -e PREFIX=nav2rN spot_container bash /root/run_explorer_real.sh \
  -p air_cull:=true -p air_cull_mode:=floor -p air_cull_z_rel:=0.9 \
  -p proj_guard:=true -p proj_guard_min_unknown:=4 -p min_hold_s:=60.0 \
  -p max_proj_dist:=2.0 -p proj_disk_r:=0.35 -p proj_disk_min:=4 \
  -p gain_disk_r:=1.2 -p nav_z_above:=0.6
# goal ledger (needs the explorer log): python3 /root/nav2r_ledger.py --mode live
```

The real wrapper runs `nvblox_explorer_latchfix.py` by default, the same variant the sim uses,
so the endgame `EXPLORATION COMPLETE` latch can fire (the explorer log shows `LATCHFIX VARIANT`).
`EXPLORER_PY=/root/nvblox_explorer.py` restores the protected original, whose latch can never
fire (see `KNOWN_ISSUES.md`). The latchfix variant has never run on hardware. The sim's
`nav2x_explore_gate.py` is not wired into the real chain either.

### 6. Stop

```bash
docker exec spot_container bash /root/stop_nav2_real.sh nav2rN    # FIRST: publishes a zero /spot/cmd_vel, exact-PID kill
docker exec spot_container bash /root/real_stop.sh nav2rN         # explorer (its own pidfile, in /root/wgf_logs)
docker exec spot_container bash /root/stop_map_real.sh mapN       # or Ctrl-C the mapping terminal
# audit after EVERY stop (duplicate publishers were the worst hardware failure):
docker exec spot_container bash -c "ps aux | grep -E 'nvblox|rtabmap|velodyne|controller|nav_safety|cloud_merge|laserscan|relay' | grep -v -E 'grep|defunct'"
```

## Hardware lessons worth knowing before any new session

* **Multi-publisher disease** was the dominant failure: rtabmap's grid on `/map`, stale p2l and
  merge nodes on `/scan`, two `nav_safety` on `/spot/cmd_vel` for a whole day. Every launcher
  sweeps its process family at start and stop; still audit publisher counts.
* **BD odom z drifts** about -11 cm per ~100 s of walking, stepwise; it persists across driver
  restarts. The floor-relative costmap band in `nvblox_live_v2.py` exists because of this.
* Body-frame height crops tilt with the gait; `nav2r_cloud_merge.py` crops gravity-aligned and the
  obstacle layer needs `inf_is_valid: true` so empty directions still clear.
* Numeric ROS parameters must be passed as doubles (`22.0`, not `22`): an int aborts rclcpp.
* Nodes started with `docker exec` do not show up in `docker exec ... ps` of some setups; find
  them from the host (`pgrep -af`, `/proc/<pid>/status` NSpid).

## Robot-side software

* `real_robot/coreio/`: the VLP-16 tap/forwarder (run bare with `sudo python3`) and an optional
  arm64 Docker image for recording bags on the CORE I/O itself (`real_robot/coreio/README.md`).
* `spot_ros2`: upstream `https://github.com/bdaiinstitute/spot_ros2` at
  `37f99d22cf1ed5ae54b2ab6774d5b4015ffb9b5e` (submodules `ros_utilities` `dc8762c6`,
  `spot_description` `079c78d8`, `spot_wrapper` `c5d505c3`) plus
  `real_robot/spot_ros2/spot_ros2_local.patch` (logs rejected velocity commands; RViz template)
  and `real_robot/spot_ros2/spot_ros_config.yaml`. The stack image applies these (`docker/`;
  never built, see above).
* `real_robot/ros_ws/src/spot_navigation`: provides `velodyne_bridge_composed.launch.py` and the
  FastDDS large-message profile the mapping launch needs. `spot_mapping` is only used by the
  `slam` odom branch. `spot_navigation` declares an `explore_lite` exec dependency
  (`m-explore-ros2`) that no current pipeline uses.
