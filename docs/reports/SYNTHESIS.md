# Terrain-capable simulated Spot — combined verdict (4-agent research synthesis)

**Date:** 2026-07-24 · **Question:** get sim Spot walking on (priority) ramps > uneven ground > stairs, in Webots or Isaac.
**Inputs:** `local_stack_audit.md`, `rl_training_feasibility.md`, `isaac_policy_landscape.md`, `webots_gait_options.md` (+ one literature sub-sweep). Cross-checked; one webots-scout claim ("Isaac Lab ships Spot rough envs") corrected — verified false by two other agents.

## The answer: YES — all three terrains are achievable, in Isaac, in about a week

**Confidence: high.** Nothing required is research-grade; the missing piece is one config file plus one
overnight training run, on machinery that ships tested for 10 other robots.

### Why every past failure is now explained (three independent root causes, all found)

| Failure | Root cause (verified in code) |
|---|---|
| Isaac T2b: Spot froze/sank on 12° wedge | `SpotFlatTerrainPolicy` is **blind + flat-trained**: 48-dim proprioceptive obs, `height_scanner: null`, training terrain = flat + ±2–5 cm noise, `curriculum: false` (read from shipped `spot_env.yaml`). It cannot represent a slope. |
| Webots: rollover at 15° | Open-loop Bézier gait with **no attitude feedback** (`roll_inst`/`pitch_inst` never written; commanded roll/pitch forced 0), on **stock physics defaults**: 32 ms timestep, `bounce 0.5` elastic feet, no ContactProperties. Friction was never the failure mode — lateral energy/attitude divergence was. |
| "Friction didn't help" | Correct observation — rollover ≠ slip. |

### The chosen path: Isaac Lab rough-terrain retrain (blind-first), drop into existing stack

Assets already owned that make this cheap:
- Working Isaac Sim 5.1 Spot + ROS2 + RTX lidar + nvblox + TARE stack (warm shader cache; the expensive part is paid).
- **Terrain already built**: `ramp_world.usd` v5 — 12°/20° ramps, 12° solid earthwork, 15-step staircase, all collision-validated. Downstream nav proven (T5: 3,751 goals / 0 failures).
- Policy swap surface is tiny: `SpotFlatTerrainPolicy(policy_path=..., env_config_path=...)` — **constructor args**. A blind retrained policy is a literal file swap; obs contract unchanged (48-dim).
- Warm-start checkpoint: shipped `spot_policy.pt` (public S3, MLP [512,256,128]) + the AI-Institute Spot env with hardware-validated actuator models (delayed PD hips, measured knee torque table).

Gap to close (the entire project):
1. **Author `SpotRoughEnvCfg`** (~150 lines, mirrors the 10 other robots) — swap terrain to a slope-weighted
   `ROUGH_TERRAINS_CFG` variant, enable `terrain_levels_vel` curriculum.
   Reward surgery (the real porting cost, isaac-scout §1.4): fix `foot_clearance_reward` world-Z bug
   (same defect class as IsaacLab #1698), down-weight `base_orientation_penalty` (−3.0 fights slope pitch),
   loosen `GaitReward` trot lock (+10.0) on rough tiles, relax 1 N `body_contact` leg termination.
2. **Curriculum per our priority** (rl-scout §4): slopes 0.25+0.25 (up+down), rough 0.20, boxes 0.10, stairs 0.10+0.10;
   slope range 0→0.4 rad (22.9°), optionally 0.5 (26.6°). One policy for all terrains is the standard result
   (Rudin CoRL 2021: 0–25° slopes + 5–20 cm stairs, single policy, ~20 min on a workstation GPU).
3. **Train on the 5070 Ti** — VRAM verified fine (G1 *humanoid* rough @4,096 envs measures 6.1 GB; we have 12 GB;
   run 2,048 envs). Est. 4–8 h overnight for the ramps-first blind policy; 12–25 h for the full perceptive ladder.
   **Gate check first (15 min, non-negotiable):** grep training log for `GPU solver pipeline failed / switching
   to software` — PhysX GPU on driver 590.48.01 is unconfirmed in the wild; silent CPU fallback = 100× slow.
   Do NOT change the driver (590.48.01 is load-bearing for the whole Isaac stack).
4. **Deploy**: blind policy = path swap into `spot_lidar_ros2.py`. Perceptive (stairs) variant later: add RayCaster
   height scan (GridPattern 0.1 res, 1.6×1.0 m, 187 rays) + extend `_compute_observation` 48→~235 dims
   (ray ordering must match Isaac Lab exactly — the classic silent failure).
5. **Test on `ramp_world.usd`** — the same world where T2b failed; success criterion is the autonomous climb the
   exit report demands (surrogate evidence explicitly doesn't count).

### Staged delivery matching the priority order

| Stage | Deliverable | Cost | Risk |
|---|---|---|---|
| 0 | Boundary measurement: drive existing flat policy at 5–10° in Isaac (never tested below 12°) | hours | none |
| 1 | **Ramps + uneven** — blind retrain (slope-heavy curriculum, no height scan, no obs plumbing), file-swap deploy | 0.5–1 day config + 1 overnight GPU | low |
| 2 | T2b re-run: autonomous TARE exploration up the 12° earthwork | 0.5 day | low (nav side already proven) |
| 3 | **Stairs** — perceptive variant (+height scan, obs plumbing, fine-tune from stage-1 checkpoint) | 1–2 days + 1 overnight | medium (obs ordering; reward tuning) |

Total: **~3–5 working days + 1–2 GPU nights.** Uneven ground ±5 cm works *today* with the shipped policy (it's the training terrain).

### Constraints honored
- 12 GB VRAM (fits with 2.5× headroom at 2,048 envs); 60 W power cap → trust measured FPS, not estimates.
- **Disk: 50 GB free on a 94%-full filesystem** — Isaac Lab install + checkpoints is a real budget item; install into the existing isaac-sim container or a venv, not a new 15 GB image.
- Never `docker rm` the isaac-sim container (un-mounted writable layer holds the stack).
- TiledCamera/replicator is Blackwell-broken — irrelevant (height scan is raycast, headless training), but forecloses "add depth cameras to the policy."
- Pin Isaac Lab **v2.3.2** (built on Isaac Sim 5.1; Spot task tree identical to main).

### What we deliberately do NOT do
- **No sim2sim to Webots** — no published precedent, actuator-model mismatch (Webots motors are velocity-PID, policies assume torque-PD), PhysX↔ODE contact gap, zero payoff (rl-scout §8.2, webots-scout §D).
- **No CHAMP / OCS2-MPC ports** — blind controllers or Gazebo-only, poor terrain payoff on ODE (worst of 5 engines on the ANYmal PD benchmark).
- **No stairs in Webots** — no published Webots quadruped stair demo exists; ElevationGrid has open collision bugs.

### Optional cheap side quest (independent, 1–3 days): make Webots honest
webots-scout Option A: `basicTimeStep 32→10 ms` (+ `BezierGait dt`), `ContactProperties bounce 0`, feed measured
roll/pitch into the IK `orn` (supervisor ground truth is already available in the driver), raise 1.5 cm foot
clearance. Likely recovers 15° ramps in Webots and keeps it useful as the lightweight nav testbed — but the
terrain program lives in Isaac. Escalation if ever needed: D²GMBC residual RL — our Webots gait IS spot_mini_mini,
and `/Spot/inverse_gait_input` (15 params) is a zero-edit action interface.

### Calibration that the target is realistic
Real Spot hardware spec: 30° slopes, 300 mm steps. The Isaac curriculum envelope (22.9–26.6° slopes, 23 cm stairs)
sits just under hardware spec; literature shows RL exceeding it (35° slopes, 50-step staircases, DreamWaQ++).
Our test assets (12°/20° ramps, standard stairs) are comfortably inside the envelope.
