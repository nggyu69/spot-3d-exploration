# Nav2/MPPI real-robot port — hardware bring-up checklist

Turnkey checklist for the first real-Spot session of the Nav2 navigation chain (sim-validated as
`nav2x*` today). **Laptop-side staging is done** (files staged + `docker cp`'d + md5-verified below).
This document is what the operator follows at the robot. The old CMU chain (`run_cmu_nav_real.sh`)
is **untouched** and remains the rollback.

The Nav2 chain replaces the CMU navigator's planner/controller (terrainAnalysis + far_planner +
localPlanner + pathFollower + cmu_nav_bridge) with **MPPI + an A\* seed relay**, keeping the same
`nvblox /map`, the same `nav_safety.py` final-cmd owner, and the same `/way_point` goal interface.

```
MPPI controller_server (nav2r_mppi.yaml) --/nav2r_ctrl_cmd-->
  nav2r_cap_floor (cap 0.30/0.4 + x/y floor 0.15) --/cmu_cmd_vel-->
    nav_safety.py (PROTECTED: final cap + scan gate) --/spot/cmd_vel--> BD driver
nav2r_goal_relay : /way_point --A* on /map--> FollowPath to MPPI (settle/stop)
pointcloud_to_laserscan : /velodyne_points --> /scan   (nav_safety gate + MPPI obstacle_layer)
nav2r_click_goal : rviz "Publish Point" --> /way_point  (manual goals; explorer NOT started)
```

---

## 0. Resolved real frames / topics (baked into the staged files)

| thing | value | note |
|---|---|---|
| map frame / topic | `map` / `/map` | nvblox `target_frame:=map`, `map_res:=0.05` |
| odom frame | `spot/odom` | `/spot/odometry` header; = `nav2r_mppi.yaml` local_costmap.global_frame |
| base frame | `spot/body` | odom child |
| lidar cloud | `/velodyne_points` (frame `spot/velodyne`) | raw VLP-16 ~11.8 Hz |
| odom topic | `/spot/odometry` | |
| driver cmd input | `/spot/cmd_vel` | `/cmd_vel` is unused on real |
| `/scan` | **produced by this chain** | absent otherwise; p2l from `/velodyne_points`, target `spot/body` |
| MPPI raw out | `/nav2r_ctrl_cmd` | before cap_floor |
| cap_floor out / nav_safety in | `/cmu_cmd_vel` | |

**Costmap-publisher check — REPORTED, no action needed.** `run_nvblox_live_robot.sh` already
publishes the `/map` OccupancyGrid by default (`-p costmap_period:=2.0 -p map_topic:=/map -p
map_frame:=map -p map_res:=0.05`). The A\* relay and MPPI static_layer consume it directly. **No
override arg required** on the user's step-3 nvblox launch. (map_res is 0.05 on real vs 0.10 in
sim; the relay reads resolution from the grid message, so this is harmless.)

---

## 1. Preflight (before touching the robot)

- [ ] `docker start spot_container` if the laptop crashed since staging; expect all processes dead.
- [ ] **md5-verify the 8 PROTECTED files** host↔container (must be unchanged — see table in §7).
      These are never edited by this port.
- [ ] **md5-verify the 8 NEW `nav2r_*` files** host↔container (§7). Already verified at staging.
- [ ] **Stray-process audit** — another agent runs `nav2x*` sim in `webots_sim`; the real chain is
      in `spot_container`. Confirm no leftover `controller_server` / `nav2r_*` in `spot_container`:
      `docker exec spot_container bash -lc "pgrep -af 'controller_server|nav2r_|nav2x_goal_relay' || echo clean"`.
      If a prior run's nodes are alive, stop that run first (`bash /root/stop_nav2_real.sh <its-prefix>`).
- [ ] Confirm `pointcloud_to_laserscan` is installed in the container (it is used by the CMU chain):
      `docker exec spot_container bash -lc "ros2 pkg executables pointcloud_to_laserscan | head"`.

---

## 2. Robot bring-up order (user runs the hardware steps; laptop-side unchanged)

Follow the **proven real recipe steps 1–3** (from `sessions/2026-07-21_realday2-fixes-and-nav-verdict.md`):

1. **Robot** (user, robot-host): forwarder → tunnel → receiver → driver → **stand via
   `/spot/stand` service**. ⚠️ **Do NOT let the tablet stand the robot — the tablet STEALS the
   lease** (bit us twice). Keep the tablet parked / lease released for the whole session.
2. **Mapping** (laptop, `spot_container`):
   `spot_nvblox_mapping.launch.py odom_source:=rtabmap rtab_restart_map:=true nvblox_camera:=true run_nvblox:=false frontiers:=false rviz:=true use_sim_time:=false`
3. **nvblox** (laptop): `run_nvblox_live_robot.sh` with the proven env (5 registered cams,
   `FRONTIER_PERIOD=1.0 YAW_GATE_RADS=0.25 TRANS_GATE_M=0.05 TRANS_GATE_MAX_SKIP_S=10.0
   OCCL_CULL=true OCCL_ABOVE_M=0.20 OCCL_SIDE=1 OCCL_BELOW_M=0.25 LIDAR_Z_MIN_REL_BODY=-0.3
   DEPTH_MIN_VALID_NEIGHBORS=5 DEPTH_CAM_MAX_RANGE=2.5 DESPECKLE_MAX_CLUSTER=6 DESPECKLE_PERIOD_S=5.0`).
   (`/map` costmap is on by default — see §0.)

### 2a. TF FRAME GATE — the one real risk, verify BEFORE any goal

The whole chain assumes the TF tree `map → spot/odom → spot/body`. Confirm it exists and the odom
frame is literally `spot/odom`:

```
docker exec spot_container bash -lc \
 'source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=0
  ros2 run tf2_ros tf2_echo map spot/body --timeout 3 2>&1 | head
  ros2 run tf2_ros tf2_echo map spot/odom --timeout 3 2>&1 | head'
```

- Both lookups must succeed.
- If rtabmap actually publishes the odom frame under a **different name** (e.g. plain `odom`),
  you must change BOTH together:
  - `nav2r_mppi.yaml` → `local_costmap.local_costmap.ros__parameters.global_frame`
  - launcher env `ODOM_FRAME=<name>` (passed to the relay as `TARGET_FRAME`)
  They must be the same frame. (`docker cp` the edited yaml back and re-md5.)

---

## 3. Start the Nav2 chain (manual click-goal mode — NO explorer)

```
docker exec -e PREFIX=nav2r1 spot_container bash /root/run_nav2_real.sh
```

This launches: `p2l_scan`, `nav_safety`, `controller_server` + `lifecycle`, `cap_floor`,
`goal_relay`, `click`. **No explorer** (first session is manual). Logs: `/root/nav2x_logs/nav2r1.*.log`.

Sanity within ~15 s:
- [ ] `ros2 topic hz /scan` → non-zero (p2l alive; else nav_safety fail-safe freezes everything).
- [ ] `ros2 lifecycle get /controller_server` → `active`.
- [ ] `ros2 topic echo /map --once` → an OccupancyGrid (relay can plan).
- [ ] `nav2r1.goal_relay.log` shows "FollowPath server up".

### 3a. Debug terminals (recommended — user liked these live on real)

```
# terminal A: per-stop verdicts (no explorer log needed)
docker exec -it spot_container bash -lc 'source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=0 FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_largemsg.xml; python3 /root/nav2r_forensics.py'
```
(The `nav2r_ledger.py` goal-ledger is a **Stage-C** tool — it needs an explorer log at
`/root/wgf_logs/*_explorer.log`, so it only applies once the explorer joins in §6.)

### 3b. Alternative launch — merged velodyne+depth `/scan` (`SCAN_SOURCE=merged`)

The default `SCAN_SOURCE=velodyne` builds `/scan` from `/velodyne_points` only. To also mark the
**low obstacles the lidar band misses** (the VLP-16's ~1.9 m near-blind disk), launch with the
merged source — it fuses the lidar with all 5 body depth cams into an **instantaneous** cloud
(`/nav2r_merged_cloud`, frame `spot/body`), then runs `p2l` on that. Instantaneous = immune to the
odom z-drift that corrupts the accumulated nvblox map (every point is a live return).

```
docker exec -e PREFIX=nav2r1 -e SCAN_SOURCE=merged spot_container bash /root/run_nav2_real.sh
```

Adds one node (`nav2r_cloud_merge.py`, log `nav2r1.cloud_merge.log`) ahead of `p2l_scan`; the rest
of the chain is identical. Per-source z-crop is done **inside** the merge node (cam z in
`[-0.50,+0.60]`, velodyne z in `[-0.33,+0.60]`, body-relative; floor nominal −0.68), so the `p2l`
height band is opened wide (`[-1.0,+1.0]`). Publishes ~5 Hz off velodyne arrival; cams (~1.4 Hz)
attach their latest points. All knobs are env overrides (e.g. `-e CAM_Z_MIN=-0.45 -e CAM_SUBSAMPLE=6`);
see the header of `nav2r_cloud_merge.py`.

**First live validation — scan-arc while walking**: with the chain up in `merged` mode, watch
`ros2 topic hz /scan` (must stay non-zero, ~5–10 Hz) and, in rviz, the LaserScan arc. Walk a short
object (box/foot) into a body cam's view but **below** the lidar band — the `/scan` arc should show
a return at that bearing that the `velodyne` source misses. Confirm no phantom near-returns at the
robot body (self-hits) — if seen, raise `DEPTH_CAM_MIN` or tighten `CAM_Z_MIN`. Rollback is just
dropping `-e SCAN_SOURCE=merged` (default `velodyne` is byte-for-byte unchanged).

---

## 4. Manual click-goal test protocol

Discipline: **tablet away, lease held by the driver**, forensics terminal visible.

- [ ] **Standing / no-goal check**: with the chain up and NO goal, the robot must not move
      (`nav_safety` NOGOAL gate + relay only sends on a real `/way_point`).
- [ ] **Near forward goal** (~1–2 m ahead, clear): rviz → **Publish Point**. Expect: seed path on
      `/nav2x/seed_path`, robot drives, `SETTLING` verdict on arrival.
- [ ] **Around-a-wall goal**: place a goal whose straight line crosses a wall the nvblox `/map`
      shows. Expect the A\* seed to bend around it and MPPI to track the bend (no wall-punch).
- [ ] **Reverse / dead-end escape**: park near a wall, goal behind. Expect reverse (vx_min −0.15)
      to be sampled; if it freezes, forensics prints `MPPI_NO_TRAJ`.

### 4a. LATERAL-FLOOR test (early — the one unknown-on-hardware knob)

`cap_floor` floors `linear.y` to `LAT_FLOOR=0.15` by default, but **BD's lateral walk threshold
is unknown**. Test deliberately:
- [ ] Place a goal requiring a strafe (offset laterally, short). Watch `/cmu_cmd_vel` — a floored
      `linear.y` should appear and the robot should strafe.
- [ ] Watch for **phantom strafe on forward drives** (a forward goal that starts crabbing). The
      EPS guard (`LAT_FLOOR_EPS=0.05`) should prevent it. If it happens, restart with a higher
      `-e LAT_FLOOR_EPS=0.10` or **disable** lateral floor: `-e LAT_FLOOR=0.0`.
- [ ] If BD ignores lateral commands at 0.15 (no strafe), raise: `-e LAT_FLOOR=0.20` and retest.
  (All are launcher env overrides; no file edits.)

---

## 5. Go / No-Go gates before the explorer joins

Do NOT start the explorer until ALL are true:
- [ ] ≥ 3 consecutive click-goals reached with `SETTLING` (not `CMD_IGNORED`/`SAFETY_GATE` stalls).
- [ ] No lease loss / no BD `CMD_IGNORED` verdicts (if seen → tablet stole the lease, or e-stop).
- [ ] Around-a-wall goal tracked the A\* seed (no wall contact, no `MPPI_NO_TRAJ` freeze in open space).
- [ ] Lateral-floor behaviour decided (kept at 0.15, tuned, or disabled) and no phantom strafe.
- [ ] `nav_safety` scan gate observed halting the robot at a real obstacle (verdict `SAFETY_GATE`).

---

## 6. Add autonomous exploration (Stage C — after §5 passes)

Run the **UNCHANGED** explorer wrapper alongside the still-running Nav2 chain (it publishes
`/way_point` in `map`; the relay consumes it exactly like a click):

```
docker exec -e PREFIX=nav2r1 spot_container bash /root/run_explorer_real.sh \
  -p air_cull:=true -p air_cull_mode:=floor -p air_cull_z_rel:=0.9 \
  -p proj_guard:=true -p proj_guard_min_unknown:=4 -p min_hold_s:=60.0 \
  -p max_proj_dist:=2.0 -p proj_disk_r:=0.35 -p proj_disk_min:=4 \
  -p gain_disk_r:=1.2 -p nav_z_above:=0.6
```
Then start the goal ledger (needs the explorer log now present):
```
docker exec -it spot_container bash -lc 'source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=0 FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_largemsg.xml; python3 /root/nav2r_ledger.py --mode live'
```

---

## 7. Stop / rollback

**Stop the Nav2 chain** (publishes a zero `/spot/cmd_vel` first, then exact-PID cmdline-verified
group kill; never touches driver/rtabmap/nvblox):
```
docker exec spot_container bash /root/stop_nav2_real.sh nav2r1
```
Stop the explorer separately (its own pidfile): `bash /root/real_stop.sh <prefix>` or the
explorer's recorded PID.

**Rollback to the proven CMU chain** (the fallback, untouched): stop the Nav2 chain as above, then
run the CMU chain per the real recipe step 4:
`FAR_STATIC=false CMU_FALLBACK_FIRST=1 NAV_LIN_CAP=0.30 PF_MAXSPEED=0.30 YAW_DEADBAND=0.06
YAW_LPF_TAU=0.4 YAW_SLEW=1.5 LIN_FLOOR=0.15 NOGOAL_GATE=1 SCAN_SOURCE=velodyne run_cmu_nav_real.sh`.

---

## 8. Deploy manifest — md5 (host ↔ container, verified at staging 2026-07-22)

### NEW files (staged to `spot_container:/root/`)
| file | md5 (host == container) |
|---|---|
| nav2r_mppi.yaml | `51d3d4faff8d8301b9451c5b13eea58a` (scanfix: observation_persistence 3.0→1.0) |
| nav2r_goal_relay.py | `85f56d22014e80f859e519db7baaffc6` |
| nav2r_cap_floor.py | `76ebf3e8612dfc46239c0d17e50e180b` |
| nav2r_forensics.py | `daae0a002dcf4e6d6684b8b596a8b7c8` |
| nav2r_ledger.py | `4efb7a5118054b6ac6aee34c7d74feb4` |
| nav2r_click_goal.py | `d43b541ec2b71c06ca5fd56d836810a3` |
| nav2r_cloud_merge.py | `71951eb8ab0b6933bb57f8190c99ed71` (NEW: SCAN_SOURCE=merged velodyne+depth fusion) |
| run_nav2_real.sh | `947de1945b80b8ee34d81fee6e1bf015` (merge: +SCAN_SOURCE=merged branch; velodyne default unchanged) |
| stop_nav2_real.sh | `886abe13f4944dee32f9abd6fa3d66f5` |

Host copies live in `~/handoff/spot/realbot_port/`. Re-verify:
`docker exec spot_container md5sum /root/nav2r_*.{py,yaml} /root/run_nav2_real.sh /root/stop_nav2_real.sh`

### PROTECTED files (must stay UNCHANGED — verified host==container==deploy-table)
| file | md5 |
|---|---|
| nvblox_live.py | `f1e072896b0d151586c2d3540ed96c7b` |
| run_nvblox_live_robot.sh | `b5650685439c31086598da0c5080f7cb` |
| cmu_nav_bridge.py | `af5597619928932b711ffa1b53180a29` |
| run_cmu_nav_real.sh | `5ca0d0a658594cd7f1d9f5ff1d55183f` |
| nav_safety.py | `84d3b2041f059f8950cf625be7aef6d7` |
| nvblox_explorer.py | `d0fa3efd28940a37ae8344a7e0cdfcd2` |
| nav_nvblox.rviz | `6aeba25892cc05b5e4938c1990787c8e` |
| stop_forensics.py | `08a66717e858ca30e763839b6057c2a1` |

(Deploy-table short hashes matched: nvblox_live f1e07289, nvblox_explorer d0fa3efd,
nav_nvblox.rviz 6aeba258, stop_forensics 08a66717.)
