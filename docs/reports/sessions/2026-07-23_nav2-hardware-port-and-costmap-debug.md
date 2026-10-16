# 2026-07-22/23 — Nav2 sim campaign, GF explorer, hardware port + costmap debugging

**Project:** spot | **CWD:** `/home/nggyu69/handoff/spot/realbot_port/` | **Containers:** `spot_container` (real stack), `webots_sim` (STOPPED since the hardware phase)
**Covers:** the full Nav2 migration arc — overnight sim A/B → ground-frontier explorer → real-robot port → two hardware sessions of costmap debugging.
**State at handoff:** user stopped mid-hardware-tuning; robot side shut down by user; laptop stacks presumed down but UNVERIFIED — audit before anything.

## 1. SIM CAMPAIGN (Webots, 2026-07-22) — Nav2 migration validated

- **Controller A/B** (`nav2_ab_report.md`): MPPI kills CMU pathFollower weave 7.41→0.44 flips/m, stop-go 3→0, +60% speed. RPP worse. Naive local-`/path` splice loses precision → fixed by **mini-global relay** (A* on nvblox `/map` → one FollowPath goal + settle-stop).
- **Runs nav2x1–8** (all scored in the report's iterations table): nav2x1 15,750 (13.5 min to 14k), nav2x4 15,777/14,355 @12.4 min, **nav2x7 = record 15,810/14,340 @~10.5 min (beats demo10 ~11)** after the **footprint fix** (`consider_footprint:true` + rect 0.96×0.36 replaces the 0.25 circle — parallel-to-thin-wall false collisions killed) + `CostCritic critical_cost 300→100` (escape tolerance in the soft band; can't help inside the inscribed ring).
- **Ground-frontier explorer** `nvblox_explorer_gf.py` (protected original untouched): v1 = nav2x8: **top room finally visited**, 0 re-pick loops, `wgf_validate` **807/807**, 14,600 support but slower (16.7 min) — cost traced to box-top/slot-under-wall/island lures. **Round 2 BUILT + GREEN (44/44 adapted AST suite) but NEVER A/B'd — nav2x9 never ran** (sim frozen for the robot). Round 2 = `/map` unknown-volume flood scoring (box/slot lures→0, doorway 3889), segment merge + 1.0 m position cooldown, 0.55 m wall standoff. Launch delta: `EXPLORER_PY=/root/nvblox_explorer_gf.py, gf_enable:=true, min_hold_s:=60.0` (wiring identical to nav2x8; see report CONTINUATION HANDOFF).
- **AST-suite finding**: v1/v2/v3 suites are snapshot-locked (even live fails v2+v3); the standing invariant = `test_wgf_contract_ast_is_unchanged_from_live_source` (WGF gates + `_wgf_filter` byte-identical). GF suite = `test_nvblox_explorer_gf_ast.py`.
- Sim gotchas recorded: Webots depth cams die after nvblox subscriber cycling (sim restart = fix); ledger/forensics tools built (`nav2x_goal_ledger.py`, `nav2x_stop_forensics.py` — sim-targeted).
- Design principle (user-validated, used twice): **VALUE measured in robot-height world (`/map` occupancy flood); PLACEMENT in floor world (walkable support + standoff).**

## 2. HARDWARE PORT (nav2r_*, 2026-07-22/23)

Staged by checklist: `realbot_port/HARDWARE_PORT_CHECKLIST.md` (bring-up order, TF gate, go/no-go §5, rollback = untouched CMU chain). Files (host `realbot_port/` ↔ `/root/`, md5 in checklist §8): `nav2r_mppi.yaml` (frames `spot/odom`/`spot/body`, sim-identical tuning, `inf_is_valid:true` added), `nav2r_goal_relay.py`, `nav2r_cap_floor.py` (passes+floors linear.y — lateral floor UNTESTED on BD), `nav2r_forensics.py`, `nav2r_ledger.py`, `nav2r_click_goal.py`, `nav2r_cloud_merge.py`, `run_nav2_real.sh`, `stop_nav2_real.sh`, `run_map_real.sh`, `stop_map_real.sh`, plus v2: `nvblox_live_v2.py`, `run_nvblox_live_robot_v2.sh`, `test_floor_band.py`.
8 PROTECTED originals unchanged (deploy-table md5s re-verified repeatedly; see checklist §8).

**Current launch commands (all fixes baked):**
```
# mapping+nvblox (one cmd; NVBLOX_VARIANT=v2 for floor-relative band):
docker exec -it -e PREFIX=mapN spot_container bash /root/run_map_real.sh
# nav chain:
docker exec -e PREFIX=nav2rN -e SCAN_SOURCE=merged spot_container bash /root/run_nav2_real.sh
# last hardware state also used: -e CAM_Z_MIN=-0.38 -e DEPTH_CAM_MAX=1.8 -e CAM_EDGE_JUMP=0.10
# stops: stop_nav2_real.sh <prefix> FIRST, then Ctrl-C mapping / stop_map_real.sh <prefix>
# audit (EVERY stop): ps aux | grep -E 'nvblox|rtabmap|velodyne|controller|nav_safety|cloud_merge|laserscan|relay' | grep -v -E 'grep|defunct'
```

## 3. HARDWARE FINDINGS (chronological, each with its fix)

1. **DEPTH_CAM_TOPICS is mandatory** for nvblox camera fusion (comma-separated STRING, no brackets — STRING_ARRAY aborts). Omission = walls-no-floor. Baked into `run_map_real.sh`.
2. **TF gate passed**: odom frame is literally `spot/odom`; tree `map→spot/odom→spot/body`.
3. **BD odom z drifts**: ~0 standing (3 mm/min), **−11 cm per ~100 s walking, stepwise** (measured, `zdrift_recorder.py` → `/root/nav2x_logs/zdrift_live.csv`); persists across driver restarts (robot-side state; only robot power-cycle/battery resets it). Body z belief reached 1.57 vs real 0.68.
4. **rtabmap closures failed** at revisit ("Missing visual features…") → mapping now launches `use_camera:=true` (the June-productionized visual closure path). GlobalClosure on hardware NOT yet observed — verify next session.
5. **Multi-publisher disease (the day's true villain, three costumes)**: rtabmap grid fighting nvblox on `/map` (+ `/octomap_grid` masquerading in the user's rviz display — display must point at `/map`); a day-1 floor-scooping p2l + up to 4 stale `cloud_merge` instances on `/scan`; **two nav_safety instances on `/spot/cmd_vel` for a full day**. Fixes: rtabmap remaps → `/rtabmap/*` (in `spot_nvblox_mapping.launch.py`, backed up `.pre-mapfix`); **stale-family sweeps at launch AND stop** in both launchers/stop scripts; audit habit. Lesson memorialized: verify publisher counts, never trust one kill path.
6. **Scan-band geometry**: body-frame height crops tilt with gait → floor rings. Fix = gravity-aligned crop in `nav2r_cloud_merge.py` (`_gravity_axis()`, odom z-axis in body coords). Walking body also DIPS ~10 cm → crop margins raised (CAM_Z_MIN −0.38).
7. **Camera evidence filter** added to merge node (6-of-8 neighbors valid + ≤0.15 m agreement) — same corroboration principle as nvblox's own filters.
8. **`inf_is_valid:true`** in obstacle layer — band-cropped merged scan has empty directions; false discarded them → no clearing rays → marks accumulated forever (the phantom field).
9. **Costmap band anchor saga**: absolute → breaks on drift; body-relative −0.38 → floor floods while walking; −0.30 → floor safe but 30–38 cm features invisible. **Resolution = `nvblox_live_v2.py` floor-relative band** (per-column `H(x,y)+0.30..0.80`, body-band fallback for unknown columns; flag-off = byte-equivalent to original; synthetic tests 20/20 incl. drift-epoch + walking-dip + 0.35 m box). **NOT yet live-tested.**
10. **End state of tuning**: `/map` CLEAN (map2: middle noise bundle + body band −0.30). Local costmap: near-field phantoms fixed; **far-field camera noise partially fixed** (CAM caps: range 1.8, edge 0.10) — user verdict "better near robot, not far / near far obstacles"; **nav2r13 with those caps was prescribed but its result was never reported — UNVERIFIED.**

## 4. PROCESS RULES ESTABLISHED (user-set, durable)

- **Agent lifecycle**: end agents at task-completion OR ~400k context; fresh agent + written handoff for continuation (nav2-astar hit ~720k/862 turns and burned a 5 h window via compaction churn).
- **Usage guard**: 5-hour window only (stop new work ≥90%); weekly is NOT a stop condition.
- Main-session hygiene: screenshots are token-heavy; prefer fresh sessions per day.

## 5. NEXT AGENT — FIRST ACTIONS (priority order)

1. **Audit runtime state** (docker ps; the ps-audit above in `spot_container`; expect everything down, trust nothing).
2. **Hardware session A (when robot available)**: bring up with `NVBLOX_VARIANT=v2` (floor-relative band — should give clean `/map` AND 30 cm features simultaneously; watch `[run_map_real] nvblox variant=v2` line). Then nav chain with the three CAM caps. Verify: (a) far-field local-costmap noise verdict (the unfinished thread), (b) GlobalClosure lines on revisit, (c) checklist §4/§4a click-goal protocol + lateral-floor test, (d) §5 go/no-go gates, then (e) explorer on real (`run_explorer_real.sh` unchanged, §6).
3. **Sim session B (no robot needed)**: restart `webots_sim`, run **nav2x9** = GF round-2 A/B (wiring in `nav2_ab_report.md` CONTINUATION HANDOFF; headline: top room + beat nav2x7 15,810/~10.5 min; coordinate wgf_validate audit).
4. If far-field noise persists on hardware: next lever is dropping cameras from the far scan entirely (lidar-only beyond ~1.5 m) or porting the floor-relative principle into the merge node's crop.

## 6. CONTEXT-LOAD ORDER FOR NEXT AGENT

1. `~/handoff/spot/spot_exploration_handoff.md` (top section, 2026-07-23 update)
2. This file
3. `~/handoff/spot/realbot_port/HARDWARE_PORT_CHECKLIST.md` (operational bible for hardware)
4. `~/handoff/spot/realbot_port/nav2_ab_report.md` (sim campaign + GF CONTINUATION HANDOFF — only when doing sim work)
5. Memory: `project_nav2_controller_ab.md`, `feedback_subagent_context_cap.md`, `feedback_webots_depthcam_subscription_cycling.md`

Suggested skills: `handoff` at session end; Monitor tool for run digests (change-only pattern, 5-min cadence per user preference).
