# Session 2026-07-21 (day 2, full day) — real-robot fix marathon, demo10 benchmark, Nav2 verdict

**Project:** spot · **CWD:** `/home/nggyu69` · Containers: `spot_container` (real driver+mappers+nav), `webots_sim` (demo/benchmark runs)
**Read order:** main handoff top → this file FULLY → realbot_port reports only as the task needs.
**Mode (standing user default): Opus 4.8 subagents** for substantive changes, 5-min digest Monitors per run, exact-container-PID kills from script FILES (host `pgrep` + `/proc/<host>/status NSpid` → docker exec kill; `docker exec ps` does NOT show these processes), backups + host↔container md5 for every deploy. Laptop crashed twice today (Hyprland) — after ANY crash: `docker start spot_container`, md5-verify the deploy table (below), expect ALL processes dead.

## WHERE THINGS STAND (end of session, everything STOPPED except user's driver terminal)
- Robot: user has it; driver terminal theirs. Laptop side: spot_container Up/idle, webots_sim stopped.
- The day produced a big, VERIFIED fix stack (deploy table below) and ended with two strategic outputs:
  1. **real17E manual-drive exploration evaluation was IN PROGRESS when session ended** — user drove Spot manually with mapping+explorer only (NO nav) to judge goal quality in isolation. Logs: `/root/wgf_logs/real17E_*` (+ `/root/real17_nvblox.log`). **FIRST TASK NEXT SESSION: mine those logs + get the user's verbal verdict.**
  2. **Nav research verdict (user-prompted "is this the best we have?"): MIGRATE controller+global layer to Nav2** — full evidence + staged plan in `realbot_port/nav_alternatives_research.md`. User probed the ramp question; answer (given + accepted): Nav2+terrainAnalysis-costmap-layer = ramp PARITY with today's stack; overlapping multi-level is a SHARED ceiling → benched mesh_navigation track later. User has NOT yet chosen afternoon-A/B vs full-week migration.

## THE DEPLOY TABLE (all host↔container md5-verified; .pre-* rollbacks on both sides)
| file | md5 | contains (today's additions) |
|---|---|---|
| nvblox_live.py | f1e07289… | per-CAMERA trans gate (global gate starved back cams!), yaw gate, lidar z-split, occl-cull (above/side/below), despeckle (derived-products only — raw TSDF/mesh still shows rogues visually) |
| run_nvblox_live_robot.sh | b5650685… | env plumbing for ALL of the above (incl. OCCL_BELOW_M, DESPECKLE_*) |
| cmu_nav_bridge.py | af559761… | yaw shapers (LPF/slew/deadband), LIN_FLOOR (symmetric — reverse too), NOGOAL_GATE, rejection markers, **CMU_FALLBACK_FIRST** (direct goal→localPlanner immediately; FAR refines when able; stale-waypoint supersession; stop-in-place on goal clear) |
| run_cmu_nav_real.sh | 5ca0d0a6… | C4 PF params baked, PF_MAXSPEED env, **FAR_STATIC env (real runs use false — static v-graph accumulates phantom obstacles on real noise → bizarre FAR paths)** |
| nav_safety.py | 84d3b204… | NAV_LIN_CAP env (USER-APPROVED raise to 0.30; default 0.15; angular 0.4 unchanged; sole-owner design untouched) |
| nvblox_explorer.py | d0fa3efd… | min_hold_s, max_proj_dist, proj_disk placement, proj_guard_min_unknown, gain_disk_r, air_cull floor-mode, rejection markers. WGF gates byte-identical (AST v1/v2/v3 PASS every deploy) |
| nav_nvblox.rviz | 6aeba258… | LocalPath (/path), FarGlobalPath (/viz_path_topic), RejectedTargets, RejectedGoals displays |
| stop_forensics.py | 08a66717… | live stop-cause verdicts (GOAL_SWITCHED/SAFETY_ZERO/PLANNER_BLOCKED/PF_IDLE/CMD_IGNORED) — user runs it in a terminal, likes it |

## THE REAL LAUNCH RECIPE (proven real16C-era; use fresh prefixes)
1. user: forwarder→tunnel→receiver→driver→**stand via `/spot/stand` service (tablet stand STEALS the lease — bit us twice)**
2. mapping: `spot_nvblox_mapping.launch.py odom_source:=rtabmap rtab_restart_map:=true nvblox_camera:=true run_nvblox:=false frontiers:=false rviz:=true use_sim_time:=false`
3. nvblox: `run_nvblox_live_robot.sh` env: 5 registered cams, FRONTIER_PERIOD=1.0 YAW_GATE_RADS=0.25 TRANS_GATE_M=0.05 TRANS_GATE_MAX_SKIP_S=10.0 OCCL_CULL=true OCCL_ABOVE_M=0.20 OCCL_SIDE=1 OCCL_BELOW_M=0.25 LIDAR_Z_MIN_REL_BODY=-0.3 DEPTH_MIN_VALID_NEIGHBORS=5 DEPTH_CAM_MAX_RANGE=2.5 DESPECKLE_MAX_CLUSTER=6 DESPECKLE_PERIOD_S=5.0 (lidar z-split ON = walls from lidar, floor cams-only — user confirmed floor beautiful, walls previously degraded)
4. chain: `FAR_STATIC=false CMU_FALLBACK_FIRST=1 NAV_LIN_CAP=0.30 PF_MAXSPEED=0.30 YAW_DEADBAND=0.06 YAW_LPF_TAU=0.4 YAW_SLEW=1.5 LIN_FLOOR=0.15 NOGOAL_GATE=1 SCAN_SOURCE=velodyne run_cmu_nav_real.sh`
5. explorer: `run_explorer_real.sh -p air_cull:=true -p air_cull_mode:=floor -p air_cull_z_rel:=0.9 -p proj_guard:=true -p proj_guard_min_unknown:=4 -p min_hold_s:=60.0 -p max_proj_dist:=2.0 -p proj_disk_r:=0.35 -p proj_disk_min:=4 -p gain_disk_r:=1.2 -p nav_z_above:=0.6` (min_unknown/disk_min relaxed 6/8→4/4 for cold-start; strict values starve a newborn map — adaptive thresholds = open TODO)
6. per-session stop-all script with fresh NSpid PIDs (pattern: /root/stop_all_real16.sh) + real_stop.sh <prefix>.

## TODAY'S SOLVED PROBLEMS (each verified on hardware; full chronology in the reports)
1. **Spot walk threshold**: BD silently ignores |lin|<~0.13-0.15 (0.15 walks, 0.12 ignored — 653-sample proof). Fix: symmetric LIN_FLOOR=0.15 + cap raised to 0.30 (approved) → straight, brisk walking. Graduated-pub test procedure in session log real5B-7B era.
2. **Lease traps**: tablet stand/moves steal the motor lease silently (cmd accepted, nothing moves, no error). Stand/nudge via driver services. Battery swaps reset leases AND odom origin (restart mapping after).
3. **Yaw dither**: pathFollower P-law dithers ±; adapter LPF+slew+deadband → 0 flips at the robot (proven with cmd recorder: pf 248 flips → adapter 0).
4. **Goal churn → mid-walk stops**: hysteresis broken by cluster-instability (_match fails) → min_hold; 8s → yanked FAR escalation (25s needed >3×10s reasserts) → 25s → goals expired mid-transit (travel 20-50s) → **60s**. Interim fix; proper = progress-based hold (TODO).
5. **FAR handoff fragility on real terrain** → CMU_FALLBACK_FIRST (bridge hands goal to localPlanner instantly, FAR optional) → reasserts 33→0, blacklist 12→0. Plus FAR_STATIC=false (phantom-obstacle accumulation → disconnected/wrong-direction FAR viz paths user observed).
6. **Junk frontiers (4 classes found)**: under/beside solid (occl above+side), wall-top rim-riders (occl below), observation-ceiling sheet (air_cull floor-mode), speckle seeds that metastasize (despeckle + denoise 5/2.5). Real air fraction 97%→6-8%.
7. **Back-cam starvation**: global trans-gate baseline let first-arriving cam monopolize → per-camera baselines → ~2× map growth (demo6 2.3k vs demo7 7.7k @same time).
8. **Stale sim processes contaminating real runs**: leaked demo-era nvblox+rtabmap ran DURING real12C (dual publishers). Post-crash/session bring-ups MUST pgrep-audit for strays first.
9. **footprint_min_valid 0.4 trial FAILED** (demo11: WGF-valid fringe goals unreachable in CMU terrain world → 33 reasserts, plateau 9.2k). Stays 0.8. Below ~0.8 the two world models diverge — Nav2 single-world-model kills this class.

## BENCHMARKS
- **demo10 (sim, = real recipe minus lidar-split/despeckle era)**: support 15,736 / walkable 14,273 in ~11 min at REAL caps — `realbot_port/demo10_benchmark.md`. User: "use this as the benchmark".
- Real16C best 5-min window: support 5.3k→7.3k, 8 visited, 0 stops/stuck, air 7.5%.
- Remaining real complaints AFTER all fixes: PF_IDLE stop-go every ~15-20s (pathFollower exhausts each 7-24-pose path snippet — STRUCTURAL, not tunable), explorer re-picks rejected spots (no rejection memory), FAR viz paths disconnected (mitigated by FAR_STATIC=false, unverified). → drove the Nav2 verdict.

## NEXT (in order)
1. **Exploration verdict**: mine `/root/wgf_logs/real17E_*` (visited vs sent, target sequence sanity, air fraction, user's drive impressions) → decides if goal brain rides into Nav2 unchanged or needs the progress-hold/rejection-memory work first.
2. **User decides Nav2 track**: (a) one-afternoon Webots A/B — swap ONLY pathFollower for Nav2 MPPI/RPP controller consuming CMU /path, score with cmd-weave metric + nav_smooth_score vs C4 baseline; (b) one-week full migration (Smac Hybrid-A* + MPPI on nvblox costmap plugin + terrainAnalysis costmap layer + explorer→NavigateToPose; start from spot_navigation/nav2_params.yaml + July-19 Method-A relay). Research: `realbot_port/nav_alternatives_research.md`.
3. Open TODOs: progress-based min-hold; adaptive cold-start thresholds; rejection memory in scoring (Nav2 BT may subsume); launcher double-p2l spawn bug (unrecorded duplicate every run — kill-by-pidfile misses it); TSDF-level despeckle (visual rogues remain in mesh); mesh_nav track benched for true-3D/stairs.

## LOCKED / CONSTRAINTS (unchanged)
WGF gates + wgf_validate.py never change (AST suites must PASS on any explorer edit); nav_safety sole /spot/cmd_vel owner (caps now 0.30/0.4 by explicit user approval — floor 0.15); user runs robot-host/SSH commands + is the e-stop; never /dev/shm/fastrtps*; kills only by exact NSpid-verified container PID from script files; numeric ROS params ALWAYS decimals (int → rclcpp abort); min_hold_s must exceed 3× CMU_FAR_HANDOFF_TIMEOUT when fallback-first is OFF.
