# Running the Spot exploration stack on Isaac Sim 6.1

Validated 2026-09-18 by episode `expsmall4v6` (dune_world_small, stage-1d policy): map complete at
210.7 sim-s, `EXPLORATION COMPLETE` latched at 660.0 sim-s, wgf_validate 187/187, 0 goals after the
latch. Artifacts and the side-by-side with expsmall3 (5.1): `~/handoff/spot/realbot_port/nav2x/expsmall4v6/`.

Isaac Sim 5.1 no longer starts on the host driver (610.57.04). The 5.1 files (`spot_lidar_ros2.py`,
`run_isaac_stack.sh`, the `isaac-sim` container) are the untouched fallback; everything below is 6.1.

## Files

| file | what |
|---|---|
| `spot_lidar_ros2_v6.py` | 6.1 driver (same topics, frames, env knobs as the 5.1 driver) |
| `spot_policy_v51.py` | 5.1 `SpotFlatTerrainPolicy` vendored unchanged (6.1 turned it into a stub that raises) |
| `run_isaac_stack_v6.sh` | launcher: `run` / `stop` / `status`, one `docker run --rm` per launch |
| `/home/nggyu69/docker/isaac-sim-6/assets/` | worlds, policies, `fastdds_udp_only.xml`, `Velodyne_VLP16_v6.usda`; each is mounted read-only at `/isaac-sim/<name>` |
| `/home/nggyu69/docker/isaac-sim-6/stack_logs/` | sim logs `spot_stack_<ts>.log` and `<container>.pid` |

## 1. Sim (host)

```bash
cd ~/Code/Projects/master_project/spot_isaac
SPOT_ENV_USD=/isaac-sim/dune_world_small.usd ./run_isaac_stack_v6.sh      # GUI on :1, stage-1d default
tail -f $(ls -t /home/nggyu69/docker/isaac-sim-6/stack_logs/spot_stack_*.log | head -1)
# ready when the log shows "[odom] twist_ok=" lines; headless: SPOT_HEADLESS=1
```

Same knobs as the 5.1 launcher (`SPOT_POLICY_PT`, `SPOT_ENV_USD`, `SPOT_HEADLESS`, `SPOT_DEPTH_*`,
`SPOT_SPAWN_XYZ`, `SPOT_SPAWN_YAW`, `SPOT_ACTION_EMA`, `SPOT_MAX_FRAMES`, ...). Container name is
`isaac6_stack` (`ISAAC_CONTAINER` overrides). A cold 6.1 shader cache makes the first launch slow.

## 2. Stack (spot_container), unchanged from 5.1

Run each block with `docker exec -i spot_container bash -s <<'EOF' ... EOF`.

```bash
# mapper (expect nvblox_live_v2.py md5 e6478e859bfe86fbdba9eeae017816f5; log must show
# "FRONTIER SEAL V2 ON", "costmap CREST GUARD ON", "depth CAMERA fusion ON: 5 cam(s)")
PREFIX=<p>map MAP_LIDAR=0 FRONTIER_PERIOD=1.0 CM_FREE_IF_KNOWN_FLOOR=true CM_H_MAX_K=1 \
  FR_SEAL_KNOWN_FLOOR=true FR_SEAL_DEPTH=1.0 FR_SEAL_V2=true FR_SEAL_INTERIOR_R=1.25 \
  FR_SEAL_RELIEF_MIN=0.15 FR_SEAL_RISE_TOL=0.10 FR_SEAL_RELIEF_R=2.00 bash /root/run_map_sim.sh

# nav chain (stock caps 0.45 / floor 0.40 -- never lower)
PREFIX=<p>nav bash /root/nav2x_isaac.sh

# rviz on :1 (viewer only)
source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=0 FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml
setsid nohup env DISPLAY=:1 rviz2 -d /root/nav_nvblox_small.rviz --ros-args -p use_sim_time:=true \
  > /root/nav2x_logs/<p>.rviz.log 2>&1 < /dev/null &
echo "rviz $!" > /root/nav2x_logs/<p>_gui_pids.txt

# explorer: census FIRST -- the launcher's stale guard does not match the latchfix filename
for p in $(ls /proc | grep -E '^[0-9]+$'); do c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null) || continue
  case "$c" in *nvblox_explorer*|*nav2x_explore_gate*|*wgf_validate*|*nav2x_explore_metrics*) echo "FOUND $p $c";; esac; done
PREFIX=<p> VALIDATE=1 RUN_CAP_MIN=90 EXPLORER_PY=/root/nvblox_explorer_latchfix.py bash /root/nav2x_explore_isaac.sh
# log must show "LATCHFIX VARIANT"
```

Publisher audit (ros2 CLI, udp_only profile): exactly 1 publisher on `/cmd_vel`, `/map`, `/scan`,
`/odom`; 2 on `/way_point` (explore_gate + click_goal).

## 3. Teardown

```bash
# spot_container
bash /root/nav2x_explore_stop.sh <p>      # explorer first: flushes wgf report + metrics
bash /root/nav2x_stop.sh <p>nav
bash /root/stop_map_sim.sh <p>map
# rviz: exact PID from /root/nav2x_logs/<p>_gui_pids.txt (cmdline must contain rviz2)
# host
./run_isaac_stack_v6.sh stop
```

spot_container's PID 1 is `sleep infinity`, which never reaps children, so stopped processes stay
as zombie `/proc` entries and the stop scripts print "KILL survivor". Check state `Z`, not existence.
The shutdown-time rclpy tracebacks (`rcl_shutdown already called`, `ExternalShutdownException`) are
normal and appear in the 5.1 runs too.

## 6.1 behaviour differences vs 5.1 (all checked live in expsmall4v6)

- `/tf`: the 7 driver transforms arrive batched in ONE TFMessage per tick (1 publisher, ~33-38 Hz)
  instead of 7 publishers (~300 Hz). The tf tree is identical; 0 extrapolation or lookup errors in
  any mapper or nav log.
- Lidar: true per-rotation scans at 10 Hz sim time (~5.4 Hz wall, ~25-27k pts) instead of 5.1's
  1.9-3.6 Hz wall, ~57k pts. `/scan` ran at 5.4 Hz; nav_safety (scan_timeout 2.5 s) logged no
  scan timeouts.
- Real-time factor ~0.58 on 6.1 vs ~0.41 in expsmall3 (`/clock` 37-38 Hz).
- Depth cameras 12 Hz wall each; the mapper received ~85 camera frames per sim-s (5.1: ~79).
