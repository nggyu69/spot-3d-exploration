# Known issues and hard rules

Section numbers refer to `docs/reports/isaac_stack_integration_plan.md` unless noted.

## Hard rules (break these and the stack fails, often silently)

1. **`LIN_FLOOR` stays at 0.40 m/s; never lower it, and move the cap with it.** The stage-1d
   policy does not start a gait below ~0.40 m/s forward. Measured on flat dune_world ground,
   open loop, 14 s per rung, `wz` 0.06: vx 0.25 -> 0.050 m, 0.30 -> 0.187 m, 0.35 -> 0.064 m (no
   gait); 0.40 -> 1.797 m (walks); 0.45 -> 3.024 m (walks well). `nav2r_cap_floor.py` cannot emit
   above `NAV_LINEAR_CAP`, so the cap (0.45) must stay above the floor. With the old 0.25 floor
   every goal died in its last metre (§10.6, header of `stack/nav/nav2x_isaac.sh`).
2. **`FRONTIER_PERIOD` must be > 0 for the mapper; the validated value is 1.0**, even for
   click-nav without an explorer. `nvblox_live_v2.py` builds the support surface H(x,y) inside its
   frontier publisher, and the floor-relative costmap band reads it. With `FRONTIER_PERIOD=0` the
   band silently falls back to a fixed z slice; the log then reads `known-floor=0/<n>`.
3. **UDP-only FastDDS across containers.** Every participant on both sides of the
   Isaac <-> stack boundary must use `fastdds_udp_only.xml`: the Isaac container has a private
   `/dev/shm`, so shared-memory transport silently drops all traffic, `/clock` included. The
   opposite holds inside one container on the real robot: ~600 KiB+ messages (the VLP-16 clouds)
   lose most samples over loopback without the SHM profile `fastdds_largemsg.xml`, which the real
   launchers set.
4. **`FR_SEAL_KNOWN_FLOOR=true` requires `FR_SEAL_V2=true`.** The v1 rule seals the forward
   frontier ring itself: in `expsmall1` frontier emission fell 96.8%, the robot parked after
   0.58 m at 22.5% coverage. `run_map_sim.sh` prints a warning for this combination.
5. **One publisher per topic**: `/cmd_vel` (or `/spot/cmd_vel`), `/map`, `/scan`, `/odom`; two on
   `/way_point` in sim (explore gate + click goal). Duplicate publishers were the dominant failure
   on hardware and recurred in sim (three `cmd_gait_bias.py` on `/cmu_cmd_vel` once, §9.9). The
   launchers sweep their own process family; still audit after every restart.
6. **Do not edit the protected files** (`ARCHITECTURE.md`); vary them through parameters or a
   variant file. `wgf_validate.py` and the explorer's WGF gates are the acceptance instrument;
   `stack/tests/run_tests.sh` must pass after any explorer change.
7. **Numeric ROS parameters as doubles** (`-p maxYawRate:=22.0`): an int literal aborts rclcpp
   with `InvalidParameterTypeException`.

## Walking-policy behaviour the nav chain compensates for (stage-1d)

* **Low-speed deadband**: no gait below ~0.40 m/s forward (rule 1). MPPI's decaying final
  approach is lifted to `LIN_FLOOR` by `nav2r_cap_floor.py`.
* **Gated on the yaw channel**: a pure-straight command does not walk (vx 0.30, wz 0.00 for 12 s
  moved 0.00 m; vx 0.20, wz 0.15 moved 1.07 m, §9.3). `cmd_gait_bias.py` keeps `|wz| >= 0.06`
  with a sign flip every 1.5 s. Cost: weave (0.94-5.82 heading flips/m in sim vs 0.35-0.44 on the
  hardware MPPI A/B, §9.9); levers are a longer `WZ_HOLD_S` or `WZ_MIN` toward 0.04.
* **~6 s gait initiation from rest**, so `nav_safety`'s `stuck_timeout` is 15 s, not its default
  6 s (§10.7); the default cancelled every goal just as the robot was about to walk.
* The `odom_vel_shim.py` workaround is retired: the 6.1 driver publishes a real twist on `/odom`.
  Do not re-add the shim (a second odom publisher re-masks stalls, §10.10).
* An escape reverses nothing: `nav_safety` caps escape speed at 0.1 m/s, below the gait
  threshold, so `nav2x_stall_escape.py` escapes with a yaw burst only.

## Open limitations

* **2.5D planning cannot prefer a ramp** (§9.8). `/map` is one 2D grid: the ramp surface reads
  free (verified on `ramp_world`, 13/13 centreline cells free, support surface at true rising
  height), but so does the flat ground beside it, so A* and MPPI route around the ramp. The robot
  did not climb RampC on either attempt. Autonomous ascent needs height-aware planning or a goal
  reachable only via the ramp.
* **No FAILED -> blacklist hook in the explorer** (§10.10, §11.2). After 5 aborts the relay
  latches `GOAL FAILED` on `/nav2x/goal_status`, but the protected explorer never reads it.
  `nav2x_explore_gate.py` only stops the explorer's 1 Hz re-publish of the failed goal from being
  read as a human retry; the explorer gives up solely through its own `stuck_timeout` (25 s sim)
  blacklist, which costs about a minute of wall time per bad goal (§11.7).
* **No footprint-clearance check on explorer goals** (§12.12). On the large `dune_world`
  (`expdune1`) the robot was pinned for 570 sim-s against the boundary curb by goals whose
  footprint overlapped mapped obstacles; it recovered unattended once the escape budget (4 per
  600 s) rolled over. The proposed ~30-line footprint gate in `nav2x_explore_gate.py` and a larger
  escape budget were never implemented. Not seen on `dune_world_small`.
* **The protected explorer's endgame latch can never fire.** Its span guard compares
  `now - min(t) >= W` over samples filtered to `now - t <= W`, which only holds at exact float
  equality (measured on `expsmall2`: support flat for >1,000 sim-s, `done=False` throughout).
  `nvblox_explorer_latchfix.py` changes only that comparison (`* 0.99`); the sim uses it
  (`EXPLORER_PY=...latchfix.py`), and `real_robot/stack/run_explorer_real.sh` runs it by default
  (`EXPLORER_PY=/root/nvblox_explorer.py` restores the original). It has never run on hardware.
* **`nav2x_explore_isaac.sh`'s stale-explorer guard does not match the latchfix filename**:
  run the census in `SIM.md` §3.5 before starting an explorer.
* The `SpawnMarker` sphere in the worlds is a rendered prim without a collider; nvblox maps it as
  an obstacle (§9.9).
* Dune mounds (0.10-0.31 m) sit below the `/scan` band (-0.1 to 0.6 m in `base_link`), so they
  never appear as costmap obstacles: correct for a walking robot, but the costmap cannot explain a
  terrain-induced stall (§10.10).
* `expsmall4v6` is a single run (n=1). The 6.1 results match 5.1 within path variance, not
  statistically.

## Environment / platform

* **Isaac Sim 5.1 does not start on NVIDIA drivers >= 595** (RTX `librtx.scenedb` SIGSEGV;
  NVIDIA validated 5.1 only against R580). The sim runs on 6.1; the RL training setup (Isaac Lab
  2.3.2) is stuck on 5.1 (`TRAINING.md`).
* **Stale CDI spec after driver/kernel updates** -> `CUDA error 999` in containers while
  `nvidia-smi` works. Fix: `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`, restart
  the containers.
* **The thesis runs did not use the stack image.** They used the original hand-built container
  (`nggyu69/spot_image:cuvslam-wip` plus a writable layer). The image has completed one
  simulation episode (2026-12-22); its real-robot side has never run against a robot
  (`docker/README.md`).
* **Aborted goals in `dune_world_small`.** On 2026-12-22 the image and the original container
  both completed the episode, but with 27 and 19 `FollowPath` aborts (`Optimizer fail to compute
  path`) and 3 failed goals each; `expsmall4v6` had none. Cause not investigated.
* **nvblox is compiled for specific GPU architectures.** The development machine's original build
  targeted only `sm_120` (Blackwell). Check that the image build's CUDA architecture list includes
  your GPU (`docker/`).
* Sim runs slower than wall clock (real-time factor ~0.58 on 6.1, ~0.4 on 5.1): size wall-clock
  timeouts at ~2-3x the sim budget.
* A fresh publisher on `/clicked_point` must wait for a subscriber before publishing or the goal
  is lost to DDS discovery (RViz is unaffected; scripts are, §9.9).
* If the stack container's PID 1 does not reap children, stopped nodes stay as zombies and the
  stop scripts print "KILL survivor"; check for state `Z`.

## Real robot (as of 2026-07; see `REAL_ROBOT.md`)

* The Nav2 chain's go/no-go gates were never all passed on hardware; far-field local-costmap
  camera noise was only partly fixed (`CAM caps: range 1.8, edge 0.10`); Boston Dynamics' lateral
  walk threshold (`LAT_FLOOR`) was never tested.
* A tablet stand or move steals the motor lease silently; battery swaps reset lease and odom.
* BD odom z drifts about -11 cm per ~100 s of walking.
* RTAB-Map visual GlobalClosure on revisit was never observed live.
