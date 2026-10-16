# 2026-07-24/26 — v2 mapping user-verified on hardware; terrain-locomotion arc: research → Stage-1b policy DEPLOYED (sim Spot walks ramps + dunes, user-teleop-approved)

**Project:** spot | **Session:** `fable_orchestrator_custom_explorer4` | **CWD:** `/home/nggyu69/handoff/spot/realbot_port/` → pivoted to `~/Code/Projects/master_project/spot_isaac*`
**State at handoff:** ALL STOPPED (isaac-sim, isaaclab_train, webots_sim containers stopped; spot_container Up/idle, audit clean; GPU 19 MiB). Robot OFF (joint faults, user repairing).
**Process model (user-set this session, durable):** main thread ORCHESTRATES ONLY — sonnet agents for trivial changes, opus agents for everything else; main debugs/judges agent outputs. See memory `feedback_orchestrator_delegation_model`.

## PART A — Hardware morning (robot was up, then died)

1. **State verification** passed (docker ps, stray audit empty, 8 protected md5s == checklist §8). 4 NEW-file md5s differ from the stale §8 table but host==container with `.pre-*` backups — legitimate 07-23 revisions; **§8 manifest is STALE and needs a refresh** (also for the new edits below).
2. **NVBLOX v2 floor-relative band: user-verified CLEAN + sub-38cm box RESTORED** (the v2 headline test PASSED). Got there via a speckle-fix ladder run live on hardware (map3→map6):
   - Diagnosed speckles with 3 purpose-built probes (now in realbot_port/: `map_speckle_probe.py`, `map_speckle_height_probe.py`, `map_H_outlier_probe.py`): cluster histogram + churn; speckle mesh-height dz≈0 (floor leak, not band noise); H-outlier enrichment 18% vs 7% control.
   - Root causes: (a) ESDF floor-proximity — `obstacle_thresh` 0.15 makes band bottom sense to floor+0.15; (b) per-column support-H under-estimates >0.15 m leak real floor into band.
   - Fixes: env `OBSTACLE_THRESH=0.10` (−27% speckle) + TWO new flag-gated filters in `nvblox_live_v2.py` (backup `.pre-cmspeckfix`): `median_filter_support_height` (3×3 median on H, param `cm_h_median_k`) and `remove_small_occ_clusters` (2D despeckle on published grid, param `cm_despeckle_max_cluster`). `run_map_real.sh` gained `CM_H_MEDIAN_K` / `CM_DESPECKLE` env knobs (backup `.pre-cmspeckfix`). 14/14 new synthetic checks + existing `test_floor_band.py` suite all pass. Result: **zero 1–6-cell clusters** in /map.
   - **PROVEN REAL MAPPING CONFIG:** `docker exec -e PREFIX=mapN -e NVBLOX_VARIANT=v2 -e OBSTACLE_THRESH=0.10 -e CM_H_MEDIAN_K=1 -e CM_DESPECKLE=6 spot_container bash /root/run_map_real.sh`
3. **nav2r14 chain NEVER LAUNCHED** — robot shut down (joint faults) as map7 came up. Hardware thread parked: nav chain sanity, far-field costmap verdict, §4/§4a/§5 gates, explorer-on-real all still open (task list has exact resume commands).
4. 8 protected files remain untouched (re-verify on resume).

## PART B — Webots ramp probe (decision input)

- Opus agent(s) built `ramp_probe_{5,10,15,20}.wbt` (+ launcher/driver/stop scripts in webots_sim:/root/) and measured: **10° CLIMBED stable (reproduced to 2 mm); 15°/20° FELL by lateral roll-over mid-ramp** (roll ~115°) — not slip (friction bump via ContactProperties coulombFriction 3.0 didn't help; user watched it fall live via GUI teleop).
- First probe agent wedged (dual webots instances + foreground sleeps) → killed, sim restarted, second agent finished clean. Report: `realbot_port/ramp_probe_report.md`. GUI launcher: `realbot_port/ramp_run_sim_gui.sh` (host X1, works on Hyprland).
- Teleop-in-webots recipe proven (teleop_twist_keyboard in webots_sim, /cmd_vel, stand via /Spot/stand_up).

## PART C — Terrain-locomotion research (4 opus agents + sub-sweep, all retired)

Reports in `~/handoff/spot/research/terrain_locomotion_2026-07-24/`: `SYNTHESIS.md` (the plan), `isaac_policy_landscape.md`, `rl_training_feasibility.md`, `webots_gait_options.md`, `local_stack_audit.md`. Headlines:
- Isaac T2b failure root cause: shipped `SpotFlatTerrainPolicy` is BLIND + flat-trained (48-dim, `height_scanner: null`, zero slope/stair training) — read from shipped `spot_env.yaml`.
- **Isaac Lab ships NO Spot rough env** (only quadruped without one; verified 404) and no rough checkpoint exists anywhere.
- Webots gait = open-loop Bézier (spot_mini_mini lineage), NO attitude feedback (roll/pitch vars never written), stock physics (32 ms step, bounce 0.5, zero ContactProperties) → 15° rollover over-determined. Stairs-in-Webots: no published precedent; ODE worst-of-5 on quadruped PD benchmark. Webots Option A (timestep 10 ms + bounce 0 + attitude loop, 1–3 d) documented but NOT done.
- One webots-scout claim ("Isaac Lab ships Spot rough envs") was FALSE — caught by cross-check. Lesson: cross-validate agent claims.

## PART D — Stage 1 execution (user-directed: evaluation = USER TELEOP in GUI, NOT TARE)

1. **Dune world** (`dune-world` agent): `spot_isaac/dune_world.py` → `dune_world.usd` (deterministic, WORLD_VERSION 1, SEED 20260724). Irregular smooth dunes 0.10–0.35 m, max slope 15.8° (≤18 spec), max seam step 6.4 mm (<10), flat spawn disc, 792/792 raycast collision==visual. Screenshots + launch recipe: `dune_world_report.md`, `dune_screens/`. Agent died once on API error mid-task; resumed via SendMessage with disk-state snapshot — worked.
2. **Isaac Lab setup + training** (`rough-trainer` agent): Isaac Lab v2.3.2 at `~/Code/Projects/master_project/spot_isaac_rl/IsaacLab`, running in DISPOSABLE container `isaaclab_train` (from existing 5.1.0 image; golden `isaac-sim` container NEVER started/touched; <2 GB disk total). Two install bugs recorded in report (flatdict/pkg_resources; GitPython needs git binary).
   - **GATE: PhysX GPU solver WORKS on driver 590.48.01 / sm_120** (zero fallback lines) — permanently settles rl_feasibility §5.2. Driver untouched.
   - Custom `Isaac-Velocity-Rough-Spot-v0` (BLIND, 48-dim): slope-weighted curriculum incl. `hf_wave` (dunes), warm-start from shipped flat `spot_policy.pt` via donor checkpoint.
   - Stage-1: 1500 iters, 2048 envs, 73.7 M steps, 1h35m wall (incl. 40-min battery-charge CPU clamp at 400 MHz — lifts at ~68% battery; plug in before training). terrain_levels 1.95→5.04.
3. **Stage-1 DRIFT BUG** (found by `deploy-stage1` agent): 0.64 m/s uncommanded forward walk at zero command. **Root cause = reward THRESHOLD EXPLOIT**: three shipped terms (air_time +5, GaitReward +10, joint_position_penalty) share gate `cmd>0 OR body_vel>0.5` → drifting just over 0.5 m/s farms +10/step vs ~2.4 tracking loss. Drift speed 0.64 ≈ threshold+margin is the fingerprint. **Fix = command-only gates (a discontinuity cannot be re-weighted away)** + stand_still vel penalty −3.0, rel_standing_envs 0.1→0.25, symmetric vx, tracking 5→8, action_rate −1.0→−2.5, joint_acc all joints, GaitReward 10→5.
   - **Eval lesson (durable): distance-per-episode scored the drift as SUCCESS.** New `eval_spot_cmd.py` measures per-axis tracking and was validated by REPRODUCING the bug on stage-1 first.
4. **Stage-1b**: 500 more iters (~15 min), **7/7 gates PASS**: zero-hold 12.5 m→0.022 m; backward/lateral/yaw all tracked (user's complaints from stock-policy drive: falls-sideways-backward FIXED); ~25% smoother; terrain retained (−6%).
5. **Deployed + USER-APPROVED ("this looks good")**: deploy = env-var mechanism `SPOT_POLICY_PT` added to `spot_lidar_ros2.py` (host+container md5 `882af5d4…`, orig backup `06224244…` in `deploy_backups/`; NOTE: `SpotFlatTerrainPolicy(policy_path=…)` ctor arg DOESN'T EXIST in this build — swap is `self._spot.policy = torch.jit.load(...)` post-construction, stricter anyway). Camera now targets spawn (`SPOT_CAM_EYE` override). Verified: zero-hold 0.000 m/40 s, all 6 axes, backward no-fall, climbed 0.34 m dune crest and HELD it (0.001 m drift). Full battery + teleop block in `deploy_stage1_report.md` addendum.
   - **DEPLOY THIS POLICY:** `spot_isaac_rl/IsaacLab/logs/rsl_rl/spot_rough_omni/2026-07-25_19-59-08_stage1b/exported/policy.pt` (in-container copy exists; stage-1 kept for A/B). Contract: blind 48-dim; NEVER substitute train-dump env.yaml (different schema).
   - **Launch for teleop:** start isaac-sim container → in it: `DISPLAY=:1 SPOT_HEADLESS=0 SPOT_ENV_USD=/isaac-sim/dune_world.usd SPOT_POLICY_PT=/isaac-sim/<stage1b>.pt ./python.sh /isaac-sim/spot_lidar_ros2.py`; teleop from spot_container (`fastdds_udp_only.xml`, domain 0). Exact block in deploy report.

## PART E — Host maintenance

- **ccstatusline hang-trigger regression FIXED** (user-authorized, opus agent): settings.json statusLine was `bunx -y ccstatusline@latest` @2 s (= the btrfs-hang trigger pattern reinstalling itself in a loop at 266% CPU). Now absolute binary `/home/nggyu69/.bun/bin/ccstatusline` (bun global install); backup `settings.json.bak-ccstatusline-2026-07-25`; verified no respawn, config live.
- Battery-charge CPU clamp diagnosed (all cores 400 MHz while fast-charging a near-empty pack; ~3× training slowdown; self-resolves).

## Known open items (priority per user: ramps > uneven > stairs; all 3 wanted)

1. **Leftward veer while translating** (~0.22 m/s lateral on straight-back; ~25° heading drift/18 s open-loop). Repeatable; closed-loop correction works. First fine-tune target if user cares at the sticks.
2. **Lateral holds on rough regress** vs stage-1 (46/64 vs 56/64 survive 19 s left-hold).
3. **Stairs = Stage 3**: perceptive variant (RayCaster height scan 187 rays, obs 48→~235, extend `_compute_observation` — ray ordering is the classic silent failure). Stage-1b trained with stairs only 10% / capped 0.15 m.
4. **T2b autonomous ramp climb re-run** (ramp_world.usd + TARE) — the old acceptance test, now user-deprioritized in favor of teleop but still the stricter bar.
5. Hardware thread (Part A §3) parked until robot repaired; **checklist §8 manifest refresh needed** (4 stale entries + cmspeckfix edits + v2 files).
6. isaaclab_train container stopped, disposable, everything on host bind mounts — `docker rm -f` safe if 2 GB needed, but keeping it = fastest Stage-3 start.

## Agent-ops lessons (this session)

- Fire-and-forget GPU clearances DON'T coordinate — message latency meant the hold protocol never functioned (harmless here). Use explicit ack-before-proceed.
- Resume dead agents via SendMessage with a disk-state snapshot (worked twice: dune-world API death, first ramp prober).
- Monitor digests: strip ANSI before parsing (`[1m` prepends "1" to numbers — caused a wrong iteration report to the user).
- Verify agent completion claims against disk (reports/files), not just their messages; cross-check factual claims between agents.

## Context-load order for next agent

1. `~/handoff/spot/spot_exploration_handoff.md` (top = 2026-07-26 update)
2. This file
3. Sim/policy work: `research/terrain_locomotion_2026-07-24/{SYNTHESIS.md, rough_env_training_report.md, deploy_stage1_report.md, dune_world_report.md}`
4. Hardware work: `realbot_port/HARDWARE_PORT_CHECKLIST.md` + `sessions/2026-07-23_nav2-hardware-port-and-costmap-debug.md`
5. Memory: `project_isaac_spot_terrain_policy`, `feedback_orchestrator_delegation_model`, `project_isaac_spot_blackwell_blocked`

Suggested skills: `handoff` at session end; Monitor for training/run digests (ANSI-stripped, change-only, 15–20 min cadence).
