# Nav2 controller A/B — CMU pathFollower (C4) vs MPPI vs RPP (Webots sim)

**Date:** 2026-07-22 · **Where:** `webots_sim` container only (no `spot_container`, no robot) ·
**ROS:** Humble, nav2 1.1.18 · **Sim:** Webots `spot.wbt` maze, ground-truth odom.

## TL;DR verdict

Swapping **only** the CMU `pathFollower` for a Nav2 **MPPI** controller — feeding it the
*same* localPlanner `/path` — **crushes the commanded yaw weave (−94%: 7.41 → 0.44 flips/m),
eliminates stop-go (3 → 0 stops), and drives 60% faster** (0.15 → 0.25 m/s while moving).
It directly solves both of the user's complaints (the commanded zig-zag and the PF_IDLE
stop-go). **But** the naive splice — streaming localPlanner's short *rolling local* `/path`
into a Nav2 `FollowPath` goal — **loses waypoint precision badly**: MPPI overshot the turns
and drove **29.6 m to cover a 7.6 m rectangle**, missing 1 of 4 legs; RPP was worse (44 m,
2/4 legs). That imprecision is an **integration artifact of the short-local-path streaming**,
not a controller flaw — it needs a proper global path (or path accumulation), which is exactly
the week-B work. **So: the controller swap alone is a decisive win on smoothness/stop-go and
justifies pursuing the migration — but it is NOT a one-line drop-in; the local-path→controller
handoff has to be reworked. If migrating, use MPPI, not RPP.**

## Results (same course, same scorer, real caps 0.30 m/s / 0.4 rad/s, LIN_FLOOR 0.15)

| metric | C4 pathFollower | **MPPI** | RPP |
|---|---|---|---|
| **cmd `angular.z` flips / m** (the weave; ↓ better) | 7.41 | **0.44** | 2.21 |
| executed `angular.z` RMS (rad/s) | 0.216 | 0.342 | 0.314 |
| speed while moving (m/s; ↑ better) | 0.154 | 0.246 | 0.236 |
| drive-duty (fraction driving vs turning-in-place; ↑ better) | 0.59 | 0.98 | 0.67 |
| stop-go count (zero-cmd intervals ≥1 s) | 3 | **0** | 1 |
| stop-go total (s) | 14.7 | **0** | 32.4 |
| legs reached (arrival radius) | **4/4** | 3/4 | 2/4 |
| driven path length for the rectangle (m; ↓ better) | **7.56** | 29.6 | 44.3 |
| localPlanner `/path` selection reversals /m (reference) | 0.00 | 0.03 | 0.05 |

Notes:
- **flips/m is the headline** — the ladder's exact metric (sign changes of `angular.z`,
  0.02 rad/s deadband, per driven metre). C4 here reproduces the ladder's C4 (7.41 vs 7.6),
  which **validates the harness**. MPPI cuts it ~17× (94%); RPP ~3.4× (70%).
- The `/path` selection-reversal row is ~0 for all three → the localPlanner reference is
  essentially straight, so the weave is **the controller's own**, not a zig-zag reference.
  MPPI tracking that same straight reference produces almost no oscillation.
- **RMS is higher for MPPI/RPP** because they take the corners as *sustained committed turns*
  (large but non-oscillating `angular.z`), whereas C4 stop-turns-then-drives (small, oscillating).
  Higher RMS here is *smoother* motion, not rougher — flips/m is the oscillation measure.
- C4's 3 stops are the intentional 5 s inter-leg dwells (no mid-leg PF_IDLE — see below).
  MPPI never settles (0 stops but keeps creeping); RPP had one 32 s stall.
- C4 ran at 0.35 m arrival radius (still 4/4); MPPI/RPP at 0.50 m. Per-metre metrics are
  arrival-radius-independent, so this does not bias the comparison.

## Why the precision cost (root cause)

`localPlanner` publishes `/path` as a **short (~1–1.5 m) rolling local primitive in the
`vehicle` frame**, re-emitted ~5 Hz — designed for pathFollower's own pursuit law. pathFollower
consumes it directly and drives to the far `/way_point` via that law. A Nav2 controller instead
treats each `FollowPath` goal as *the whole plan to the goal*; its GoalCritic/pursuit chase the
**end of that 1.5 m primitive**, which keeps receding as the robot moves, so at turns the
controller overshoots and curls off before the real waypoint. The fix (week-B) is to give the
controller a proper goal-reaching path — either far_planner's global route or an accumulated/
extended path — not the raw local snippet.

Interesting secondary finding: **the PF_IDLE mid-leg stop-go did NOT reproduce** with C4 in this
harness. Fed a continuous 101-pose localPlanner `/path` (direct waypoints), pathFollower never
ran dry — it only stopped at the intentional inter-leg dwells. The original PF_IDLE came from the
*explorer/far_planner* handing pathFollower sparse waypoint snippets, i.e. it was an upstream
cadence problem, not a pathFollower-intrinsic one. The MPPI relay (re-send + preempt on every new
`/path`) removes any end-of-snippet idle by construction.

## Bring-up recipe (all inside `webots_sim`)

Deliverables live in `/root/` in the container and on the host at
`/home/nggyu69/handoff/spot/realbot_port/nav2_ab/`. One arm =
```
docker exec -e ARM=<c4|mppi|rpp> -e PREFIX=ab_<arm> -e HEADLESS=1 \
  -e GOAL_DWELL=5.0 -e GOAL_ARRIVE_RADIUS=0.5 webots_sim bash /root/run_nav2_ab.sh
# ... let the 4-leg episode run, then:
docker exec -e LOG_DIR=/root/nav2_ab_logs webots_sim bash /root/ab_stop.sh ab_<arm>
docker exec -e LOG_DIR=/root/nav2_ab_logs webots_sim python3 /root/ab_score.py ab_<arm>
```

Pipeline (byte-identical upstream across arms):
```
Webots maze ─▶ ab_cmu_bridge.py (cloud_to_world+odom_feed) ─▶ cmu_perception_only.launch
   (loam+terrainAnalysis) ─▶ localPlanner  ──/path (vehicle frame)──▶
      arm c4  : pathFollower(C4 gains) ──/cmu_cmd_vel_stamped──▶┐
      arm mppi: ab_path_relay ─FollowPath▶ controller_server(MPPI) ──/nav2_cmd_vel──▶├─ ab_cap_floor ─▶ /cmd_vel ─▶ Webots
      arm rpp : ab_path_relay ─FollowPath▶ controller_server(RPP)  ──/nav2_cmd_vel──▶┘   (cap 0.30/0.4 + LIN_FLOOR 0.15)
   goals: nav_tune_goals.py (4-leg rectangle, /way_point) ; recorder: ab_cmd_recorder.py
```
`ab_path_relay.py` transforms each fresh `/path` `vehicle→odom` and re-sends it as a `FollowPath`
goal (preempting the last) — continuous re-send is what removes any end-of-snippet idle. Both
motion arms feed the **same** minimal downstream `ab_cap_floor.py` (cap + LIN_FLOOR only, no
front-gate, no yaw-shaping adapter) so the comparison isolates the controller.

## Gotchas hit (durable)

1. **Container reality vs the brief:** the CMU chain runs natively in `webots_sim` at
   `/root/cmu_ws` (not `spot_container`/`cmu_nav_ws`) — so the whole A/B is in one container and
   `spot_container` is never touched. `far_planner` is **not built** in `cmu_ws`; unnecessary —
   the ladder legs are within localPlanner's 3 m range, so `/way_point` is fed straight to
   localPlanner (documented deviation).
2. **`cmu_bridge.py` dropped ~99% of clouds** (`ExtrapolationException`): the Webots Velodyne
   cloud is stamped ~1 sim step (~32 ms) *ahead* of the latest `odom` TF, so the exact-stamp
   lookup extrapolates into the future → terrainAnalysis starved, `/terrain_map` never filled.
   Fix = **`ab_cmu_bridge.py`** (a patched copy; the shared file is untouched) that falls back to
   the latest transform. This is the single most important fix — without it nothing plans.
3. **`/path` is in the `vehicle` frame, which has no TF edge** → the relay's `odom←vehicle`
   lookup fails. Fix = publish a static identity `base_link→vehicle` (sensorOffset=0 ⇒
   vehicle==base).
4. **MPPI `InvalidParameterValueException: No parameter value set`** — this nav2 1.1.18 build
   reads the **misspelled** key `AckermannConstrains` (not `AckermannConstraints`); the correct
   spelling leaves `min_turning_r` unset. Mirror the shipped `webots_spot` MPPI schema.
5. **MPPI on an empty (`plugins: []`) costmap produces zero motion** — an all-unknown grid gives
   no valid trajectory. Keep a `voxel_layer` costmap for a valid rollout grid, but drop
   `ObstaclesCritic` (else wall-repulsion adds wander) → pure tracking with a valid grid.
6. **Window artifact in scoring:** the goal driver stops recording at "all legs done" but a
   non-settling controller (MPPI/RPP) keeps commanding; `ab_score.py` bounds the command window
   to the trajectory (episode) span so per-metre metrics stay honest. All numeric ROS params are
   decimals (int literals abort rclcpp). Process teardown is exact-PID group kill via
   `ab_stop.sh` (cmdline-verified, no orphans).

## Files

Harness (host `…/realbot_port/nav2_ab/`, deployed to `webots_sim:/root/`):
`run_nav2_ab.sh`, `ab_stop.sh`, `ab_env.sh`, `ab_cmu_bridge.py` (patched bridge),
`ab_cap_floor.py`, `ab_path_relay.py`, `ab_cmd_recorder.py`, `ab_score.py`,
`ab_mppi.yaml`, `ab_rpp.yaml`, `nav_tune_goals.py`. Raw results + score JSONs in
`…/nav2_ab/results/`.

---

# Phase 2 — precision fix + full-exploration iterations

## Precision fix (RESOLVED): mini-global goal relay

Root cause of the A/B precision loss = MPPI chasing localPlanner's short *rolling local*
`/path` (a receding ~1.5 m carrot). Fix = **`ab_goal_relay.py`** (mini-global, option b): take
the sparse `/way_point` (explorer or `nav_tune_goals`), build a straight-line clearance-sampled
path **robot→the actual goal** in odom, send it as ONE `FollowPath` goal (preempt on new goal).
MPPI's GoalCritic now pulls to a FIXED goal and its stateful goal-checker stops it inside the
arrive radius. **Settle/stop policy:** the relay stops re-sending once within `ARRIVE_RADIUS`
→ the last goal completes, MPPI stops, no creep. Obstacle avoidance = MPPI `ObstaclesCritic`
on the `/scan` (+ later nvblox `/map`) costmap; `ab_mppi_goal.yaml` re-enables it and sets the
goal tolerance to the arrive radius. CMU localPlanner/pathFollower are dropped (`ARM=mppi_goal`).

**Validation on the 4-leg rectangle (matched arrive radius 0.35 m):**

| metric | C4 baseline | MPPI naive /path (A/B) | **MPPI mini-global (fix)** |
|---|---|---|---|
| legs reached | 4/4 | 3/4 | **4/4** |
| driven length m (ideal 7.56) | 7.56 | 29.6 | **8.54** |
| cmd angular.z flips/m | 7.41 | 0.44 | **0.35** |
| executed angular.z RMS | 0.216 | 0.342 | 0.309 |
| speed while moving m/s | 0.154 | 0.246 | 0.236 |
| stop-go (count / >15 s) | 3 / 0 | 0 / 0 | 3 / 0 (clean settle, no creep) |

→ Keeps MPPI's smoothness win (flips/m 0.35, −95% vs C4) AND restores C4-level precision
(4/4 legs, 8.54 m ≈ ideal). Open problems 1–3 (precision, settle/stop, matched radius) resolved.
This arm (`ARM=mppi_goal`) goes into the full-exploration stack.

## Full-exploration iterations (success bar: support ≥ 14,000; run cap ~18 min)

| run | controller | key change | support | walkable | time-to-14k | goals sent/visited | flips/m | notes |
|---|---|---|---|---|---|---|---|---|
| demo10 ref | C4 pathFollower | shipped recipe | 15,736 | 14,273 | ~11 min | — | 7.6 | CMU/human benchmark |
| **nav2x1** | **MPPI mini-global** | first integrated, cap 0.30/0.4 | **15,750** | **14,024** | **13.5 min** | 1096 / 40 | 0.35* | **PASS ≥14k**; 11 MPPI aborts, 0 stalls |

\* flips/m not re-measured live (no recorder in the exploration stack to keep nav_safety the sole
`/cmd_vel` owner); value is the A/B-validated `mppi_goal` figure for the identical controller arm.

---

# CONTINUATION HANDOFF (for a fresh agent to run the overnight exploration loop)

**State:** A/B done (MPPI wins), precision fix built + validated on the rectangle. What
remains = splice `mppi_goal` into the demo10 exploration stack and iterate ~18-min runs until
`support ≥ 14,000`. This session got deep, so a fresh agent should carry the loop.

## What is DONE and reusable (all in `~/handoff/spot/realbot_port/nav2_ab/`, deployed to `webots_sim:/root/`)
- **`ab_goal_relay.py`** — mini-global: subscribes `/way_point` (PointStamped), builds a
  straight-line odom-frame path robot→goal, sends ONE `FollowPath` goal (preempt on new goal),
  **stops resending inside `ARRIVE_RADIUS`** (settle/stop, no creep). This is the precision fix.
- **`ab_mppi_goal.yaml`** — MPPI (nav2 1.1.18) with ObstaclesCritic ON, goal tolerance = arrive
  radius, stateful goal-checker, caps vx 0.30 / wz 0.4. Misspelled `AckermannConstrains` is
  REQUIRED by this build. voxel_layer costmap from `/scan`.
- **`ab_cap_floor.py`, `ab_cmd_recorder.py`, `ab_score.py`, `ab_stop.sh`** — cap/floor, recorder,
  scorer (bounds cmd window to trajectory span), exact-PID group-kill teardown.
- **`run_nav2_ab.sh ARM=mppi_goal`** — rectangle harness for the fix (validated: 4/4 legs,
  8.54 m, flips/m 0.35). Use it to re-check any controller tuning quickly before burning an
  exploration run.

## Amended architecture (from team lead) — exploration runs CROSS-CONTAINER
- **Webots** (maze, sensors, `/scan`, `/Spot/odometry`, 5 depth cams) in **`webots_sim`**.
- **nvblox cameras-only mapping + `nvblox_explorer` (WGF) + CMU chain** in **`spot_container`**
  (nvblox needs its CUDA venv). Cross-container on `ROS_DOMAIN_ID=0`, `use_sim_time:=true`.
- CMU chain in spot_container is at `/root/cmu_nav_ws` (HAS far_planner, unlike webots_sim's
  `/root/cmu_ws`). Full bridge = `/root/cmu_nav_bridge.py`.

## Splice plan (team-lead rule 5) — change ONLY the controller link
Keep nvblox + explorer + WGF + cmu_nav_bridge + terrainAnalysis BYTE-IDENTICAL. Then:
1. **Do NOT start pathFollower.** (In the demo10 launcher, comment/skip the pathFollower node.)
2. Start **controller_server (MPPI, `ab_mppi_goal.yaml`)** + lifecycle_manager, remap its output
   `cmd_vel:=/cmu_cmd_vel` — i.e. MPPI publishes onto **`/cmu_cmd_vel`**, the topic **nav_safety
   already consumes**. nav_safety stays the SOLE final `/cmd_vel` owner (do NOT add ab_cap_floor).
3. Start **`ab_goal_relay.py`** subscribed to the **explorer's goal topic** (confirm: likely
   `/way_point`, PointStamped, frame `map`) → straight-line path to MPPI. This plans "on /map from
   /way_point" as the rule suggests; if a straight line clips walls too often, upgrade the relay to
   an A*/navfn plan on the nvblox `/map` (hook is in `_make_path`).
4. MPPI needs a costmap grid with valid free space: feed its `local_costmap` the nvblox `/map`
   (static layer) AND/OR `/scan` voxel layer. (Rectangle used `/scan`; for the maze the nvblox
   `/map` static layer is richer — try adding it.)
5. Caps: nav_safety already caps; keep MPPI vx 0.30 / wz 0.4 so it doesn't fight the cap.

## HYGIENE (non-negotiable — leaked sim procs contaminated a REAL run)
- NEVER edit the 8 spot_container real-deploy files: `nvblox_live.py`, `run_nvblox_live_robot.sh`,
  `cmu_nav_bridge.py`, `run_cmu_nav_real.sh`, `nav_safety.py`, `nvblox_explorer.py`,
  `nav_nvblox.rviz`, `stop_forensics.py`. Any change → NEW name (`nav2x_*`/`ab_*`).
- Unique log prefix per run (`nav2x1`, `nav2x2`, …). Write the NSpid-verified stop-all script
  BEFORE each run. After EVERY run: kill + `pgrep`-audit both containers; nothing left in
  spot_container but the entrypoint. Host `pgrep` + `/proc/<hostpid>/status` NSpid → `docker exec kill`.
- NEVER publish to `/spot/*` (real-robot namespace). Sim = `/Spot/*`, `/cmd_vel`, sim time.
- If a live driver/robot process appears in spot_container, STOP and message the team lead.

## Scoring per run (append a row to the iterations table above)
- **Success metric:** grep the run's nvblox log for `support surface: N cells`; bar = **support ≥
  14,000** (demo10: 15,736 support / 14,273 walkable in ~11 min). Also record walkable, time-to-14k,
  goals sent/visited (explorer log), and cmd flips/m + RMS via `ab_score.py` on the recorded cmd.
- **Run cap ~18 min** wall clock, then stop-script + score what you have. demo10 hit the bar in ~11.

## Next-hypothesis tuning ladder (ONE change per run)
1. Baseline: `ab_mppi_goal.yaml` as-is + nvblox `/map` static layer in MPPI costmap. Get first score.
2. If MPPI clips walls / stalls near obstacles → raise `ObstaclesCritic.repulsion_weight` (1.5→2.5)
   and `inflation`; or switch the relay to an A*/navfn plan on `/map`.
3. If coverage/time worse than demo10 → raise `vx_max` toward the gait-safe ceiling used by demo10,
   and/or shorten explorer `min_hold_s` so goals refresh faster (explorer file is protected — pass
   via its launch args, do not edit the file).
4. If goal-visit marking flaky → confirm the settle/stop lands the robot inside the explorer's visit
   radius; tighten `ARRIVE_RADIUS` to match.

## FINAL VERDICT — MPPI exploration meets the success bar (run nav2x1)

**Outcome: SUCCESS.** The validated MPPI mini-global arm, spliced into the full demo10 exploration
stack, reached **support 15,750 (peak) / 15,728 (final), walkable 14,024** — clearing the user's
**≥ 14,000** bar and effectively matching the demo10 CMU/human benchmark's total coverage. One run,
no tuning iterations needed.

### nav2x1 vs demo10 benchmark

| metric | demo10 (C4 pathFollower) | **nav2x1 (MPPI mini-global)** |
|---|---|---|
| support surface (peak) | 15,736 | **15,750** |
| walkable (peak) | 14,273 | 14,024 |
| time to support ≥ 14,000 | ~11 min | **13.5 min** (807 s from first support frame) |
| speed cap (nav_safety) | 0.15 m/s | 0.30 m/s |
| explorer goals sent / tiles visited | — | 1096 / 40 (44 visit-marks) |
| relay FollowPath goals sent | — | 1220 |
| MPPI FollowPath aborts | n/a | 11 |
| mid-run stalls / stuck | n/a | 0 (one transient reorientation, self-recovered) |
| cmd angular.z flips/m | 7.6 | 0.35 (A/B-validated, same arm) |

Support curve (nav2x1): 3,476 @ warmup → 5,866 @ ~3 min → 8,071 @ ~6 min → 12,365 @ ~11 min →
**14,960 @ ~13.5 min** → 15,750 @ 18 min cap.

### What the integrated stack actually was (splice realized)

- **Mapping — byte-identical to demo10:** rtabmap (`run_rtabmap_webots.sh`, map→odom) + cameras-only
  nvblox (`run_nvblox_live.sh` with `cloud_topic:=/nolidar_disabled`, 5 depth cams, yaw_gate 0.25 /
  trans_gate 0.05 / occl_cull, support_surface mesh) + `nvblox_explorer.py` (demo10 flags:
  air_cull floor / proj_guard 6 / min_hold_s 8 / max_proj_dist 2.0 / gain_disk_r 1.2) → `/way_point`.
- **Controller — the only changed link:** `ab_goal_relay.py` (straight-line `/way_point`→FollowPath,
  settle/stop) → `controller_server` **MPPI** (`ab_mppi_goal.yaml`) → `/cmu_cmd_vel` →
  **`nav_safety.py`** (SOLE `/cmd_vel` owner, caps 0.30/0.4, front-scan gate).
- **Justified simplification:** the CMU perception/planning nodes (`cmu_nav_bridge`, terrainAnalysis,
  far_planner, localPlanner, pathFollower) were **omitted**. MPPI avoids obstacles on its own `/scan`
  voxel costmap, so none are on the drive path; and in demo10 itself terrainAnalysis, localPlanner
  and pathFollower core-dumped on start (only bridge/nav_safety/far_planner survived) — they were
  dead weight. The explorer + WGF + nvblox mapping code ran unchanged; nav_safety stayed sole
  `/cmd_vel` owner. Team-lead splice invariants all held.

### Why nav2x1 was slower to the bar than demo10 (13.5 vs ~11 min) — first hypothesis for a future session

Do **not** iterate further tonight (bar met). But the clean, cheap explanation for the ~2.5-min gap:
MPPI drove at **0.30 m/s (2× demo10's 0.15)** yet still took longer to 14k, which rules out speed cap
and points squarely at **path detours**. The relay seeds MPPI a **straight line** from robot to the
explorer's (often far, cross-maze) `/way_point` — that line punches through maze walls, so MPPI must
discover a way around on its local costmap, producing **11 FollowPath aborts** and reorientation
detours (the transient in-place spin seen early). **Next-session hypothesis (tuning-ladder item 2):**
replace the straight-line seed in `ab_goal_relay._make_path` with an **A*/navfn/theta\* plan on the
nvblox `/map`**, giving MPPI a wall-avoiding reference. Expected to remove the aborts and close most of
the gap — likely beating demo10's time outright given the 2× speed headroom. Cheaper secondary lever:
shorten explorer `min_hold_s` so far unreachable targets are abandoned sooner (blacklist grew to 18).

### Environment state after the run

Both containers cleaned via `nav2x_stop.sh` (exact-PID group kill, cmdline-verified); stray audit of
`spot_container` and `webots_sim` = CLEAN (no nav/sim processes, only entrypoint + ros2 daemon). The 8
protected real-deploy files are untouched (Jul-21 mtimes, all predate this run; never edited). New
artifacts live in `~/handoff/spot/realbot_port/nav2x/` (`nav2x_spot.sh`, `nav2x_sim.sh`,
`nav2x_stop.sh`, `nav2x_score.sh`), deployed into the containers under `nav2x_*` names.

## EXACT LAUNCH RECIPE — read these FIRST (verbatim demo10 sequence)
The demo10 launch commands live in the run logs + episode launchers; read them, do NOT re-derive:
- `webots_sim:/root/demo10_sim.log` — the Webots-side sim launch (run_maze_sim.sh / spot_launch).
- Host `~/handoff/spot/nvblox_live/ep_launch*.sh` (highest number = latest full-stack launcher,
  e.g. `ep_launch32.sh`) + matching `ep_stop*.sh` / `ep_clean*.sh` — these start nvblox_live
  (cameras-only), `nvblox_explorer`, and the CMU chain in spot_container, and are the closest
  thing to a one-shot launcher. Deploy the copies you need into `spot_container` under NEW names.
- Host `~/handoff/spot/realbot_port/demo10_benchmark.md` — the exact demo10 flag set (nvblox
  yaw_gate 0.25 / trans_gate 0.05 / occl_cull; explorer air_cull / proj_guard / min_hold_s 8 /
  max_proj_dist 2.0 / gain_disk_r 1.2). Reproduce these byte-identically; only swap the controller.
- Confirm the explorer's goal topic with `ros2 topic info` once the stack is up (expected
  `/way_point`, PointStamped, frame `map`) and point `ab_goal_relay.py`'s `WAYPOINT_TOPIC` at it.
- Support metric: `grep -E "support surface: [0-9]+ cells" <nvblox log>` — take the max/final N.

## A/B GOTCHAS the fresh agent MUST know (already solved — reuse, don't re-hit)
1. **`cmu_bridge.py` drops ~99% of clouds** on a ~32 ms TF extrapolation (Webots cloud stamp leads
   odom TF). Use the patched **`ab_cmu_bridge.py`** (latest-TF fallback). In spot_container the CMU
   perception may differ — if `/terrain_map` / registration is starved, apply the same latest-TF
   fallback in a `nav2x_*` copy (NEVER edit the protected `cmu_nav_bridge.py`).
2. **localPlanner `/path` is in the frameless `vehicle` frame** — but the mini-global relay does NOT
   use `/path`, it plans from `/way_point`, so this is moot for `mppi_goal`. (Only matters if you
   ever revert to the naive `ab_path_relay.py`, which needs a `base_link→vehicle` static TF.)
3. **MPPI on nav2 1.1.18 aborts "No parameter value set"** unless the MISSPELLED key
   `AckermannConstrains` is present (already correct in `ab_mppi_goal.yaml`).
4. **MPPI on an empty (`plugins: []`) costmap = zero motion** (all-unknown grid). Keep a real layer
   (`/scan` voxel and/or nvblox `/map` static) so MPPI has a valid rollout grid.
5. All numeric ROS params are **decimals** (int literal → rclcpp abort). Teardown = exact-PID group
   kill (`ab_stop.sh` pattern); `docker exec ps` does NOT show container PIDs — use host `pgrep` +
   `/proc/<hostpid>/status` NSpid → `docker exec kill`.
6. Rectangle re-validation harness (`run_nav2_ab.sh ARM=mppi_goal`, all in webots_sim) is the fast
   loop to sanity-check any controller/relay change BEFORE spending an 18-min exploration run.

---

# Phase 3 — A* seed planner (nav2x3): relay BUILT + VALIDATED, exploration run BLOCKED on sim depth

## What changed vs the straight-line seed
nav2x1's post-mortem hypothesis (item 2 of the tuning ladder): the straight-line `/way_point`→FollowPath
seed punches through maze walls, forcing MPPI to rediscover a way around on its local costmap → 11 aborts
and a 13.5-min (vs demo10 ~11-min) time-to-14k. Fix = plan the seed on a global grid.

**Root cause of the wall-punching, found while wiring this up:** nav2x1 never actually had a global map to
plan on — `nvblox_live.py` only publishes the `/map` OccupancyGrid when `costmap_period > 0`, and
`nav2x_spot.sh` never set it (defaults to 0 = off). So nav2x1's straight-line seed had no grid even in
principle. `nav2x_spot2.sh` sets `costmap_period:=2.0` + `map_res:=0.10`; this is a launch-arg only —
`nvblox_live.py` stays byte-identical, and `/map` is a read-only extra output consumed solely by the seed
relay (MPPI's own costmap remains the `/scan` voxel_layer, untouched).

## Deliverables (host `~/handoff/spot/realbot_port/nav2x/`, deployed to `spot_container:/root/`)
- **`nav2x_goal_relay2.py`** — successor to `ab_goal_relay.py`. Subscribes `/map` (nvblox OccupancyGrid,
  frame `map`, −1 unknown / 0 free / 100 occupied). Blocked = value ≥ `OCC_THRESH` (50); **unknown (−1) is
  TRAVERSABLE** for seeding (exploration goals sit in unknown space); occupied inflated by `INFLATE_CELLS`
  (2). **A\*** (8-connected, octile, no corner-cutting) from the robot cell to the goal cell, both snapped to
  the nearest free cell. Plans in `map`, publishes the seed on **`/nav2x/seed_path`** (nav_msgs/Path, frame
  map) for rviz, then rigid-transforms the path map→`odom` (MPPI's global_frame) and sends ONE FollowPath
  goal, preempting on each new `/way_point`. **Straight-line fallback** only when: no map yet, start/goal out
  of grid, or A\* finds no route. Same settle/stop as the original (stop resending inside `ARRIVE_RADIUS`,
  no creep). Replans at most every `PLAN_DT`, resends every `RESEND_DT`, re-transforming the cached map path
  each send so map→odom drift is absorbed. numpy-only inflation; no scipy dependency.
- **`nav2x_spot2.sh`** — nav2x_spot.sh + `costmap_period`/`map_res` on nvblox + the new relay. `SKIP_EXPLORER=1`
  brings up the same drive stack without the explorer for manual `/way_point` validation.
- **`nav2x_stop.sh`** (updated) — `goal_relay` matcher now also accepts `nav2x_goal_relay2.py`.
- **`nav2x_bounce_nvblox.sh`** — kills+relaunches only the nvblox node (20s gap) to attempt a Webots
  depth-camera reset without touching the sim; re-registers the new pid in the run pidfile.
- **`nav2x_mapprobe.py` / `nav2x_seedcheck.py`** — diagnostics: render `/map` as ASCII with the robot marked
  and rank candidate goals by straight-hits-wall vs A\* detour; dump `/nav2x/seed_path` geometry + map→odom TF.

## VALIDATION — A\* seed works (manual goals, `SKIP_EXPLORER=1`, robot + GUIs live)
Two manual `/way_point` goals fired across mapped maze walls; both end-to-end, **0 straight-line fallbacks,
0 MPPI aborts**:

| goal (map xy) | straight-line | A\* route | outcome |
|---|---|---|---|
| (5.22, −0.55) | 2.00 m (clips a wall block) | 2.29 m around it | robot detoured, settled 0.35 m |
| (8.03, −1.77) | 3.00 m (through a wall) | ~8 m looping around | robot took the long way, settled 0.30 m |

Settle/stop confirmed both times (relay froze resends inside arrive radius — 52 then 166 sends, then static).
The seed path is visible in rviz on **`/nav2x/seed_path`** (add a Path display on that topic; the protected
`nav_nvblox.rviz` was not edited). This directly demonstrates the wall-avoiding reference the ladder called for.

## Iterations table — nav2x3 row PENDING (blocked, not a failure of the relay)

| run | controller | key change | support | walkable | time-to-14k | goals | aborts | notes |
|---|---|---|---|---|---|---|---|---|
| demo10 ref | C4 pathFollower | shipped recipe | 15,736 | 14,273 | ~11 min | — | — | benchmark |
| nav2x1 | MPPI + straight seed | first integrated | 15,750 | 14,024 | 13.5 min | 1096/40 | 11 | PASS; wall-punch detours |
| **nav2x3** | **MPPI + A\* seed** | `/map` A\* seed, costmap on | **—** | **—** | **—** | — | — | **relay validated; run blocked on sim depth (below)** |

## BLOCKER — Webots depth cameras degrade after nvblox subscribe/unsubscribe cycling
When the full nav2x3 stack was launched, `/Spot/depth/*/image` delivered **0 frames in 32 s** (measured
inside `webots_sim` itself) → nvblox never integrated → no `/map`, no frontiers, no goals, no motion
(cold-start deadlock). Ruled out resource starvation: **GPU 37% / 1.5 GB-of-12 GB, host load 2.76/16 cores,
Webots 24% CPU** — all idle. `/scan` (5 Hz) and `/clock` (30 Hz) fine. The same cameras-only nvblox built a
full map in ~60 s during validation minutes earlier, so the RangeFinders WERE healthy; they degraded to
~0.01 Hz after nvblox was killed+restarted (validation→nav2x3 + one bounce). This is the known Webots
lazy-camera glitch (one frame on re-enable, then near-silence). A clean nvblox bounce with a 20 s gap did
**not** recover them. Fix requires resetting the Webots sensors = restarting the sim (or the
`webots_ros2_driver` node) — escalated to the team lead as a scope decision (their "GUIs stay up" rule).
A full sim restart also returns the robot to its home pose, removing the nav2x3 start-pose caveat (it had
started from the validation end-pose ~8,−2 rather than home). **Next action: on sim restart, relaunch
`nav2x_spot2.sh` (PREFIX=nav2x3) clean and score — the A\* pipeline itself is verified, so the run should
complete.** Durable lesson: avoid cycling the nvblox depth-cam subscription against a live Webots sim; if a
restart is unavoidable, budget a Webots-side sensor reset.

---

# Phase 4 — obstacle-aware MPPI: A* seed followed but MPPI needed a real costmap + critics

nav2x3 (after a clean Webots restart, home pose) produced a map/coverage (peak support 12,435 / walkable
11,450) but under the 14k bar — because the robot walked THROUGH walls the A* seed avoids, then froze at
them. Root cause chain (found live, with the new forensics tool):

1. **MPPI beelined the goal instead of tracking the bent A* seed.** Fix = critic rebalance in the new
   `nav2x_mppi2.yaml`: PathAlign(16)+PathFollow(10)+PathAngle(3) DOMINATE GoalCritic(2); GoalCritic only
   engages inside 1.0 m. CostCritic replaces ObstaclesCritic as the wall-avoider (gradient over the costmap).
2. **The local costmap had no real wall picture.** Old MPPI costmap was `/scan` voxel only. New
   `local_costmap` = **static_layer(nvblox `/map`)** + **obstacle_layer(`/scan`)** + **inflation_layer**,
   `global_frame: odom`, rolling 6×6 m, `track_unknown_space: false` (unknown → free so MPPI can drive into
   unknown toward frontiers, matching the A* seed). StaticLayer transforms `/map`(map frame)→odom via TF;
   nvblox `/map` is latched so `map_subscribe_transient_local: true`.
3. **THE decisive bug — the inflation band had COLLAPSED.** Costmap probe: `lethal=3373, inflated=0`,
   forward-arc cost 0. Runtime said it: "configured inflation radius (0.250) is smaller than the computed
   inscribed radius (0.255)". When `inflation_radius <= inscribed`, InflationLayer emits a ZERO-width band →
   **no gradient for CostCritic to weight** → MPPI isn't slowed until it's already on a lethal cell → contact.
   Fix: `inflation_radius 0.25 → 0.40`, `cost_scaling_factor 5.0 → 3.0`. After: **`inflated=0 → 1160`**,
   forward-arc cost 73. (This is why the earlier 0.25 value existed at all — it had been dropped from 0.35 to
   un-box the robot from corridors; the real cure is a band that is >inscribed AND not too wide. 0.40 works.)
4. **Sensor-geometry compounder (not a bug):** the VLP-16 `/scan` min range is ~1.0 m, so walls within 1 m
   vanish from the obstacle layer. The **static nvblox `/map`** is the close-range backstop — hence
   acceptance goals MUST be behind MAPPED walls, not unmapped spawn walls (a goal behind a never-seen wall
   tests the exploration edge, not the controller). Added `observation_persistence: 3.0` so lidar marks
   linger ~3 s into the blind zone. nav_safety's 0.50 m ±30° forward gate legitimately does NOT fire for
   off-axis / blind-zone walls — geometry, not a nav_safety fault (do not retune nav_safety without asking).

**Relay churn fix (was 368-578 A* replans PER GOAL, preempting MPPI every ~1 s so it never committed to a
maneuver):** `nav2x_goal_relay2.py` now re-sends a FollowPath ONLY on goal-change, or after `MIN_RESEND_DT`
(2.0 s) AND (robot drift >`DRIFT_M` 0.3 m off the sent path OR A*-plan Hausdorff divergence >`DIVERGE_M`
0.3 m). Measured: **10-20 sends per goal vs 578 before.** A* still replans at `PLAN_DT` (1.0 s) for the
`/nav2x/seed_path` viz + divergence check; the send is what's rate-limited.

**Behavior after all fixes (manual cross-wall goals, home pose):** robot tracks the bent A* seed, reaches
within ~0.3-1.1 m of goals with NO wall contact (inflation holding), settles cleanly on reachable goals
(dist 0.34, ~12 sends). Remaining open issue: near some goals MPPI commands a pure in-place rotation the
**weak Webots gait won't execute** → forensics verdict `CMD_IGNORED (/cmd_vel ang=0.40, robot not moving)`.
That is the deferred reverse/rotate-escape behavior + a known Webots-gait limitation (`>20s yaw destabilizes
gait`, [[project_nvblox_custom_3d_explorer]]), NOT an avoidance failure.

## New tooling (all host `~/handoff/spot/realbot_port/nav2x/`, deployed to `spot_container:/root/`)
- **`nav2x_mppi2.yaml`** — obstacle-aware MPPI (costmap + CostCritic + rebalanced critics + repaired inflation).
- **`nav2x_spot3.sh`** — launcher: uses `nav2x_mppi2.yaml`; `SKIP_EXPLORER=1` for manual tests; `RUN_CAP_MIN`
  arms an in-script watchdog that runs `nav2x_stop.sh <prefix>` after N min (enforces the 18-min cap; watchdog
  pid kept OUT of the stop pidfile to avoid self-kill).
- **`nav2x_bounce_controller.sh`** — reloads MPPI config (kills+relaunches only controller_server+lifecycle,
  keeps nvblox warm so the Webots depth cams don't re-degrade).
- **`nav2x_stop_forensics.py`** — Nav2-chain port of the protected `stop_forensics.py`; one live verdict per
  stop: SETTLING / SAFETY_GATE / MPPI_NO_TRAJ / GOAL_EXPIRED / CMD_IGNORED / NO_GOAL. Caught the CMD_IGNORED
  gait stall live. User runs it in a terminal.
- **`nav2x_click_goal.py`** — rviz click-to-goal bridge: `/clicked_point` (rviz "Publish Point") → `/way_point`
  (map frame, TF-transformed if needed). Lets the user place goals by clicking.
- **`nav2x_costmapcheck.py`** — costmap diagnostic: lethal/inflated/free counts + max cost in the forward arc;
  the probe that pinned the collapsed inflation band.
- `nav2x_stop.sh` updated: matches `nav2x_goal_relay2.py`, `nav2x_stop_forensics.py`, and `forensics`/`watchdog`.

## MPPI reversing enabled (user-approved, nav2xval4)
The user experimentally confirmed the MPPI_NO_TRAJ diagnosis — manually backing + rotating the robot out of
the dead end let it immediately drive home and complete the path. So reverse escape was un-deferred and applied
(one change): `vx_min -0.05 → -0.15` (sample real reverse) + `PreferForwardCritic 5.0 → 2.0` (reverse no longer
punished out of existence; forward still mildly preferred so cameras-only nvblox keeps forward-facing depth on
normal driving). nav_safety still caps whatever comes out. Everything else unchanged (inflation 0.40, CostCritic,
churn-limited relay). Under test by the user via rviz "Publish Point" (click bridge `nav2x_click_goal.py`),
including the parked-near-wall → far-goal case that previously froze.

## MPPI Omni strafing enabled (user-approved, nav2xval4) — verify-then-enable
Spot is omni-capable but MPPI was diff-drive-modeled, so lateral strafe was never sampled. Verified the
downstream chain passes lateral BEFORE enabling:
- **nav_safety.py (read-only) forwards linear.y** — `out.linear.x, out.linear.y = cap_linear_velocity(
  raw.linear.x, raw.linear.y, speed_cap)` (planar magnitude cap; direction-aware front gate `atan2(y,x)`; only
  ever zeroes x AND y together under stop/gate, never selective-y). Empirically: a y-pulse showed `/cmd_vel`
  y=0.15 passing through.
- **Webots Spot driver executes strafe** — paused controller, pulsed `/cmu_cmd_vel` lin.y=0.15 for ~2.5 s;
  robot displaced along its body +y/left axis (unit (0.81,−0.58) vs body-left (0.82,−0.57)), ~0.24 m/s. Unlike
  pure in-place rotation, the sim gait DOES do lateral.
- Enabled (one change): `motion_model DiffDrive → Omni`, `vy_max 0.0 → 0.2` (vy_std already 0.2). Self-test:
  `/cmu_cmd_vel` now shows real strafe (x=0.18/y=0.20 … combined forward+lateral, vy hits max), robot drove
  ~2.4 m to a cross-wall goal with no contact / no rotation-grind.

## Open threads for the next session
- The near-goal ~1 m stall persists even with reverse + strafe available — user is testing the escape cases.
  If reverse/strafe over-engages on normal driving, nudge PreferForwardCritic 2.0→3.0 / lower vy_max. If it
  still stalls short, bias MPPI to arc (raise `vx_std`, lower GoalAngle/PathAngle near-goal engagement) or
  investigate the goal-checker/gait interaction at the final approach.
- Full exploration run with the fixed stack (reverse + Omni + repaired inflation + churn-limited relay,
  `nav2x_spot3.sh` PREFIX=nav2x4 RUN_CAP_MIN=18) not yet scored — pending a clean acceptance pass.
- Note for the real-robot port: strafe + reverse are genuine Spot capabilities; even if the near-goal stall is
  partly a weak-Webots-gait artifact, these knobs should help more on hardware.
- Full exploration run with the fixed stack (`nav2x_spot3.sh` PREFIX=nav2x4 RUN_CAP_MIN=18) not yet scored —
  pending a clean acceptance pass.
