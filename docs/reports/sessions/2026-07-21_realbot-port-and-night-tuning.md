# Session 2026-07-20 → 07-21 — REAL-ROBOT CMU PORT + overnight webots nav/explorer tuning

**Project:** spot · **CWD:** `/home/nggyu69` · Containers: `spot_container` (real driver+mappers+nav, then sim mappers), `webots_sim` (overnight)
**Read order:** main handoff top (2026-07-21 UPDATE) → this file → `realbot_port/` reports as needed.
**Execution mode this session (user-set, standing default): Opus 4.8 subagents** (bringup-check, cmu-port-prep, depth-forensics, yawgate-impl, aircull-impl, navtune-prep, night-ladder, night-explorer), 5-min digest Monitor, usage guard 90% via `python3 ~/.claude/helpers/usage.py --json` (never tripped; 5h peaked ~72% pre-reset).

## PART 1 — REAL ROBOT (2026-07-20 evening, user on-site as e-stop)

### Bringup + recon (agents: bringup-check, cmu-port-prep; reports in realbot_port/)
- Stack was already up: BD driver (`spot_driver.launch.py ... depth_registered_mode:=from_nodelets`), raw VLP-16 bypass ~9.7-11.8 Hz `/velodyne_points` (host `laptop_velodyne_recv.py` + ssh tunnel), rtabmap `map->spot/odom`, nvblox_live via `/root/spot_nvblox_mapping.launch.py` (single bring-up entry; `rtab_restart_map:=true` gives fresh SLAM map per relaunch).
- PROCESS GOTCHA: `docker exec spot_container ps` doesn't show the nodes; manage from HOST `pgrep` + `/proc/<hostpid>/status NSpid` → kill by CONTAINER-ns PID via docker exec, scripts-from-files only. rviz zombies + 112 defunct = cosmetic.
- Real frames: `map` / `spot/odom` / `spot/body` (NOT odom/base_link). Driver cmd input `/spot/cmd_vel`. NO /scan on real robot by default.

### Floor A/B (user drove identical loops; fresh map per attempt)
| config | coverage(2.5m disk) | holes | notes |
|---|---|---|---|
| lidar+5cams fused (walked) | 88.9% | 46 (max 52 cells) | double floor visible in rviz (user screenshot) |
| cams-only (walked) | **99.6%** | 3 (max 4) | single clean sheet |
- Tool: `realbot_port/floor_quality_check.py` (adapted; `walk` field optional so it scores `/nvblox_live/mesh_cloud`; support_surface only publishes with frontiers on). JSONs in realbot_port/.
- **DECISION (matches webots): cameras-only nvblox on real HW; lidar → rtabmap + CMU terrain only.**

### Above-body floaters + yaw gate (agents: depth-forensics, yawgate-impl)
- After explorer-style rotation, voxels appeared ABOVE body (cams can't see there) → 97% air frontiers → exploration stalled (real2C). Forensics: no TF/stamp bug on real driver; cam-only TSDF has no carving without translation; error rate-dependent.
- Spin tests (fresh map each, watcher `realbot_port/floater_watch.py`): 0.4 rad/s → peak 68 floaters (self-carved by full 360°); 0.25 → 3; WITH GATE @0.46 → **0** (63 frames gated).
- Implemented `yaw_gate_rads` (+`yaw_gate_odom_topic`) in `/root/nvblox_live.py` (md5 a7a27acb…, .pre-yawgate both sides; default 0.0=off; wrapper env `YAW_GATE_RADS`). Depth-cam path only; lidar path untouched.

### CMU real port (agent cmu-port-prep; files in /root/ + realbot_port/)
- NEW: `run_cmu_nav_real.sh`, `run_explorer_real.sh`, `real_stop.sh` (kills by pidfile `<PREFIX>_cmu_pids.txt`, publishes zero cmd first). 8 bugs fixed env/param-only: cmd out `/spot/cmd_vel`; odom `/spot/odometry` frame `spot/odom` = CMU_TARGET_FRAME (bridge rejects otherwise); use_sim_time false; far world_frame spot/odom; SAFETY_OUTPUT; **no real /scan → SCAN_SOURCE=velodyne starts pointcloud_to_laserscan** (min 0.4 m blind disk — caps 0.15 + human e-stop are the real near-field safety); explorer/validator base_frame spot/body.
- **Stage A PASS** (freeze; registered_scan at lidar rate, 0 drops/rejections, terrain 10 Hz, cmd_vel zeros; benign bridge "extrapolation" last_error = TF ~80 ms behind, waits not drops).
- **Stage B PASS** (1.5 m goal in spot/odom; drove under caps, 0 stops; STOPPED 1.32 m short = far_planner converge tolerance — fine for explorer ops, tighten later for point-goals; goal frame semantics: /way_point coords are ABSOLUTE in the named frame).
- **Stage C**: drove + FAR handoff worked (109 waypoints), but (a) left-right command wiggle to every goal, (b) explorer re-goaled explored floor, air fraction 97% (1,579/1,620), yaw gate active (1,419 frames gated — mapping stayed good, floor clean, "few floaters, points on proper surfaces" per user). Stopped by user for tuning.
- Terminated day: robot off; laptop real stack stopped by exact PID (`/root/stop_realstack_night.sh`).

## PART 2 — OVERNIGHT WEBOTS CAMPAIGN (user asleep; relaxed bar "within 10% = good, 14k ok"; no unrecoverable changes; monitor 5-min; usage guard 90%)

Campaign plan + recovery map: `realbot_port/night_campaign_2026-07-21.md`. Tasks: (1) aircull impl, (2) nav harness, (3) smoothness ladder, (4) combined episode.

### Nav jitter root cause + fix (navtune-prep, night-ladder)
- pathFollower control law: drives only when |dirDiff|<dirDiffThre (default 0.10 rad) else steers with stopYawRateGain 7.5 → at 0.15 m/s cap it lives in turn-overshoot-turn. Launcher passed NONE of these params before (C++ defaults).
- Harness: `run_cmu_nav_tune.sh` (PF_*/LP_* env overrides, sim caps LOWERED to real 0.15/0.4), `nav_smooth_score.py`, `nav_tune_goals.py` (4 straight legs), + command-stage recorder (`*_cmd.csv`, `*_cmdscore.json`).
- **METHOD FACT: webots pose metrics are gait-saturated** (all configs ~equal on pose flips even denoised) — select on COMMAND metrics (pathFollower ang.z). localPlanner exonerated (path reversals ~0.14/m, reference straight).
- Ladder (instrumented): c0i 19.9 flips/m rms 0.137 → c2i 13.7/0.070 → **c4i 7.6/0.067 WINNER** → c5i =c4 (LP lever no-op) → c3i 12.2 (midpoint confirms). Low mean speed on the course = artifact (legs < slowDwnDisThre + dwells); in-mission C4 = 0.10–0.157 m/s at cap, tracking p95 1–2 cm.
- **C4 env (sim)**: `PF_LOOKAHEAD=1.0 PF_YAWGAIN=2.5 PF_STOPYAWGAIN=2.5 PF_MAXYAWRATE=22.0 PF_DIRDIFFTHRE=0.30 PF_SLOWDWNDISTHRE=1.5`. **REAL equivalents (append to pathFollower in run_cmu_nav_real.sh, AS DOUBLES)**: `-p lookAheadDis:=1.0 -p yawRateGain:=2.5 -p stopYawRateGain:=2.5 -p maxYawRate:=22.0 -p dirDiffThre:=0.30 -p slowDwnDisThre:=1.5`. INT LITERALS ABORT rclcpp (InvalidParameterTypeException) — the whole first C1-C5 batch died on `22`.
- Report: `realbot_port/nav_tune_ladder_report.md`; scores `realbot_port/night1_scores/`.

### Explorer changes (aircull-impl) — nvblox_explorer.py md5 d5d44204→92c162e3 (.pre-aircull both sides, AST v2+v3 PASS, WGF untouched)
- `air_cull` + `air_cull_z_rel` (cull air frontiers >z_rel above column ground, pre-clustering), `proj_guard` (reject projections landing in visited/no-adjacent-unknown tiles), z-band already a knob (`nav_z_above`). All default-off.

### Combined episodes (night-explorer; report realbot_port/night_explorer_report.md, artifacts night2_artifacts/)
| ep | config | outcome |
|---|---|---|
| night2 | aircull 1.2 + proj_guard + C4 | wedge @1122 s at far wall; support 12,205; val 1102/1102; air 99.84% — cull @1.2 was a NO-OP in maze (~12 voxels) |
| night3 | aircull 0.5 | **STARVATION** — culled 2,746/2,816, pool 70, cluster-derive 4, proj_guard 378 rejections, frozen from t≈635 s @9,842; watchdog silent (bug below) |
| night4 | CONTROL: aircull OFF + proj_guard + C4 | **BAR MET: support 15,064 (peak 15,171), walkable 92.0%, val 1,757/1,757 (0 fails), crossed 14,200 @906 s**; terminal endgame wedge @1789 s (final22/OP-1 class) |
- **Verdicts**: air-cull = environment-specific (maze wall-top air 0.5–1.2 m is load-bearing scouting; REAL room junk ≥1.65 m → use 1.2 there + nav_z_above 0.6). proj_guard = safe, keep on. night2-vs-night4 gap on eff-same config = route variance (OP-3). Terminal endgame wedge = pre-existing OP-1, not tonight's changes.
- **Watchdog bug (open)**: wedge check gated on `active_goal()` → goal-starved stalls run silently to cap. Proper fix = idle-with-no-goal wedge branch. (Second bug — zombie end-detection in the runner monitor — found+fixed during campaign.)

## RECOVERY MAP (nothing unrecoverable, per user constraint)
- `nvblox_live.py` ← `.pre-yawgate`; `nvblox_explorer.py` ← `.pre-aircull` (=d5d44204 visitmark3); `run_nvblox_live_robot.sh` ← `.pre-yawgate`. All host↔container md5-synced.
- Everything else NEW files (realbot_port/*, run_cmu_nav_tune.sh, scorers, night* logs). run_cmu_nav.sh (sim v7), run_cmu_nav_real.sh, nav_safety, bridge, WGF/validator: UNTOUCHED tonight.

## STATE AT HANDOFF
- Robot OFF (user has it). Both containers Up + verified idle (0 mapping/nav procs). No monitors, no codex jobs. All 4 campaign tasks complete.
- Real bring-up lines for the morning: `realbot_port/bringup_check_report.md` (mapping launch — add nvblox env `YAW_GATE_RADS=0.25`, cams-only), `cmu_real_test_plan.md` (Stage A/B/C blocks — user runs robot-affecting launches), `night_explorer_report.md` (real deltas section: C4 doubles line + explorer flags `air_cull:=true air_cull_z_rel:=1.2 proj_guard:=true nav_z_above:=0.6`).

## FIRST ACTIONS NEXT SESSION (morning, robot available)
1. Apply C4 doubles to `run_cmu_nav_real.sh` pathFollower block (.pre backup + md5 both sides) — NOT yet applied.
2. Optionally patch the watchdog active_goal blind spot before any long unsupervised run.
3. User powers robot + tunnel/forwarder; laptop bringup (driver, rtabmap, nvblox cams-only + YAW_GATE_RADS=0.25 + FRONTIER_PERIOD=1.0).
4. Stage A sanity (real2A prefix) → Stage C supervised with new explorer flags (real3C prefix), user e-stop; watch air fraction (expect ≪97%), goal placement (proj_guard), and nav smoothness (C4).
5. If Stage C is good → user's stated next milestone: unstructured terrain trial.
