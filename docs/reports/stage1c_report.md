# Stage 1c — leftward veer, lateral-on-rough, gait smoothness

**Date:** 2026-07-26 · **Agent:** stage1c-trainer
**Warm start:** `spot_rough_omni/2026-07-25_19-59-08_stage1b/model_2297.pt`
**Predecessors:** `rough_env_training_report.md` (stages 1 and 1b), `deploy_stage1_report.md` (§A4 veer)
**Status:** see §5 — results and gate table.

Stage-1b passed all seven per-axis gates and was deployed and user-approved. Deployment then found
three things those gates do not cover, and this stage targets exactly those three:

1. a **repeatable leftward veer** — ~0.22 m/s of lateral drift under a straight-back command, and
   ~25° of heading drift over an 18 s open-loop forward run (`deploy_stage1_report.md` §A4);
2. **sustained lateral holds on rough terrain regressed** against stage-1 — 46/64 envs survived a
   19 s left hold versus 56/64, with a 0.181 m/s left tracking error;
3. a **visibly busy gait** — 7–9° of roll/pitch against the stock policy's ~2°, plus a constant
   +4.4° roll while standing.

---

## 1. The invariant that was not touched

Every reward gate stays **command-only**. The stage-1 drift bug was a threshold exploit: three
shipped terms gated on `cmd > 0 OR body_vel > 0.5`, so at zero command the robot's own speed picked
the branch. Stage-1b replaced those gates with command-only variants. Nothing added in stage-1c
reads body velocity to decide whether a term applies, and the run's own config dump confirms
`air_time_reward_cmd_gated`, `GaitRewardCmdGated` and `joint_position_penalty_cmd_gated` are all
still in place. The `velocity_threshold: 0.5` parameter still appears in the dump — those functions
accept it for signature compatibility and ignore it.

Also unchanged: `stand_still` −3.0, `rel_standing_envs` 0.25, tracking weights 8.0, `gait` 5.0, the
terrain mix, physics, actuators, action scale, decimation, and the **blind 48-dim observation**. The
deployment contract is identical to stage-1b: policy-path swap only, `spot_env.yaml` untouched.

## 2. Config deltas from stage-1b

New classes, all additive — `SpotRoughOmniEnvCfg` and both earlier run directories are untouched and
still reproducible.

| File | Change |
|---|---|
| `spot/mdp/commands.py` | **new** — `SpotStructuredVelocityCommand` + `…Cfg` |
| `spot/mdp/__init__.py` | export the new module |
| `spot/rough_env_cfg.py` | **added** `SpotRoughStage1cEnvCfg`, `…_PLAY` |
| `spot/agents/rsl_rl_ppo_cfg.py` | **added** `SpotRoughStage1cPPORunnerCfg` |
| `spot/__init__.py` | registered `Isaac-Velocity-Rough-Spot-Stage1c-v0` / `-Play-v0` |
| `eval_spot_cmd.py` | **extended** — veer, heading drift, roll/pitch statistics (§4) |

### 2.1 Veer

| lever | stage-1b | stage-1c | why |
|---|---|---|---|
| `base_linear_velocity.std` | 1.0 | **0.5** | `exp(-e/std)` charges a 0.22 m/s veer only exp(−0.22)=0.80 of the term at std 1.0; at 0.5 it is exp(−0.44)=0.64 and the marginal cost per m/s of error rises ~1.6× |
| `base_angular_velocity.std` | 2.0 | **1.0** | heading drift is the angular half of the same complaint; std 2.0 charges a 0.15 rad/s yaw error only 7 % of the term. Kept looser than the linear kernel because yaw on sloped ground is genuinely noisier |
| command sampling | uniform | **20 % of moving envs pure-straight** (vy = wz = 0, \|vx\| ∈ [0.3, 1.5], sign 50/50) | see below |

The command-sampling change is the larger of the two and is the part that is not obvious.
`UniformVelocityCommand` draws vx, vy and wz independently, so with `lin_vel_y = (−1.0, 1.0)` only
about **5 % of samples have |vy| < 0.05** — the policy was essentially never asked to hold a
straight line. That also explains why the tracking reward failed to suppress the veer on its own:
the reward is `exp(-‖v_xy − cmd_xy‖ / std)`, an **L2 norm over both axes**, so when vx already
carries error a small vy error adds sub-linearly and is cheap. Under a genuinely straight command
the same vy error is the *whole* error and is expensive. Half the straight samples are negative vx,
i.e. the exact deployment complaint (backing up in a straight line).

**No dedicated lateral-drift penalty was added**, deliberately. At weight 8.0 with std 0.5 the
tracking term already dominates every penalty in the set by roughly an order of magnitude, so once
straight commands are actually sampled it is by far the strongest available gradient on the veer. A
separate term would have been redundant and one more weight to balance.

### 2.2 Lateral on rough

| lever | stage-1b | stage-1c | why |
|---|---|---|---|
| command sampling | uniform | **15 % of moving envs pure-lateral** (vx = wz = 0, \|vy\| ∈ [0.3, 1.0], sign 50/50) | a uniform draw nearly always mixes a large vx in, so a *sustained pure strafe* — precisely what the eval holds for 19 s and what a teleop operator does — is off-distribution |
| `max_init_terrain_level` | 2 | **5** | stage-1b restarted the curriculum at level 2 and only reached 2.26 in 500 iterations against stage-1's 5.04. Starting the spread at 0–5 begins the run near stage-1's difficulty instead of spending the budget re-climbing to it |

The two modes are drawn from one partition, so they never overlap and the probabilities add. Standing
envs are excluded from both budgets — their command is forced to zero every step anyway, so spending
the budget on them would silently shrink both fractions.

**Known tension, stated up front:** the terrain curriculum promotes/demotes on distance travelled
(`distance < ‖cmd_xy‖ · episode_len · 0.5` demotes). Pure-lateral envs have to strafe ~6.5 m in 20 s
to avoid demotion, which is harder than the same distance forward, so lateral practice puts downward
pressure on `terrain_levels`. Raising `max_init_terrain_level` partly offsets this. Expect the same
early dip the stage-1 smoke run showed.

### 2.3 Smoothness

Magnitudes were chosen against the **measured stage-1b episode-reward breakdown** (final iteration
2297), not guessed:

```
base_angular_velocity +7.20   base_linear_velocity +6.83   gait +3.56   air_time +2.92
action_smoothness     -3.58   joint_pos      -1.16   base_motion -0.29   joint_vel -0.08
joint_acc             -0.07   foot_slip      -0.12   base_orientation -0.09   stand_still -0.07
```

| term | stage-1b | stage-1c | why |
|---|---|---|---|
| `action_smoothness` | −2.5 | **−4.0** (briefed: −5.0) | **documented deviation.** At −2.5 this is already the dominant penalty at −3.58. −5.0 puts it near −7.2, level with the *entire* linear-tracking reward — which is simultaneously being reduced by the sharper std (a policy tracking as well as stage-1b scores ~5.8 instead of 6.83 under std 0.5). Stacking both invites the policy to buy stillness with tracking error, failing the retention and per-axis gates. −4.0 is a 60 % stronger action-rate gradient with the tracking terms still clearly dominant |
| `joint_acc` | −2.5e-4 | **−5.0e-4** | as briefed; a small term (−0.07), so there is headroom |
| `joint_vel` | −1.0e-2, hips only (`.*_h[xy]`) | **−3.0e-2, all joints** | the knees are the fastest joints and were entirely unpenalised. At −0.08 this was among the smallest terms in the set; the change lands it around −0.5, third behind `action_smoothness` and `joint_pos` rather than competing with them |
| `base_motion` | −2.0 | **−4.0** | **the body-oscillation instrument.** `base_motion_penalty` is `0.8·v_z² + 0.2·Σ\|ω_roll,pitch\|` — it penalises the roll/pitch *rate* and vertical bounce, i.e. the 7–9° oscillation itself, and is exactly zero for a body sitting still at a tilt |
| `base_orientation` | −1.0 | **−1.5** | mild symmetric pull towards level, which also nudges the constant +4.4° standing roll |

**Why not a `flat_orientation_l2`-style push back to the shipped −3.0.** `base_orientation` penalises
`‖projected_gravity_xy‖`, i.e. **static tilt**. On a 0.4 rad ramp a correctly slope-aligned body
scores sin(0.4) = 0.39, so at −3.0 the term directly opposes the pitch a climb requires — that is
precisely why stage-1 lowered it to −1.0, and re-raising it would trade the ramp capability that is
the whole point of this policy line. The 7–9° figure is an *oscillation*, a rate phenomenon;
`base_motion` above owns it, and that is the technically correct instrument.

## 3. Training run

```
task        Isaac-Velocity-Rough-Spot-Stage1c-v0
num_envs    2048        max_iterations 1000  (counter runs 2297 -> 3297)
warm start  --resume --load_run 2026-07-25_19-59-08_stage1b --checkpoint model_2297.pt
run dir     ~/Code/Projects/master_project/spot_isaac_rl/IsaacLab/logs/rsl_rl/spot_rough_omni/2026-07-26_11-24-58_stage1c/
stdout log  ~/Code/Projects/master_project/spot_isaac_rl/train_logs/stage1c_20260726_132450.log
```

`experiment_name` deliberately stays `spot_rough_omni`: `train.py` resolves `--load_run` inside
`logs/rsl_rl/<experiment_name>/`, so keeping the name puts the stage-1b checkpoint one plain
directory name away and makes the resume unambiguous. The stage-1b directory is only ever read.

Health at launch: `Using device: cuda:0`, checkpoint loaded from the stage-1b path, **0 CPU-fallback
lines**, host on AC at 100 % battery with cores at 5.1 GHz (the 400 MHz fast-charge clamp that cost
stage-1 forty minutes was checked for and is not present).

Every delta above was verified **in the run's own `params/env.yaml` dump**, not just in the source.

### 3.1 Training curve

1,000 iterations in **31 m 37 s**, mean 1.90 s/iteration (max 3.67), 0 CPU-fallback lines,
0 tracebacks.

| iter | mean reward | `terrain_levels` | mean ep. length | `body_contact` | `error_vel_xy` | `error_vel_yaw` |
|---:|---:|---:|---:|---:|---:|---:|
| 2297 (resume) | 0.06 | 3.41 | 12 | 0.001 | 0.020 | 0.008 |
| 2320 | 121.0 | 3.18 | 530 | 0.046 | 0.251 | 0.125 |
| 2350 | 228.7 | 3.30 | 942 | 0.087 | 0.353 | 0.187 |
| 2500 | 246.0 | 4.03 | 954 | 0.088 | 0.335 | 0.165 |
| 2800 | 232.0 | 4.75 | 901 | 0.111 | 0.286 | 0.149 |
| 3000 | 253.1 | 4.91 | 960 | 0.117 | 0.325 | 0.157 |
| **3296 (final)** | **244.7** | **5.01** | **947** | **0.108** | **0.334** | **0.172** |

**The headline number is `terrain_levels` 5.01.** Stage-1b ended at 2.26 against stage-1's 5.04;
stage-1c recovers full parity with stage-1 while carrying stage-1b's station-keeping and
omnidirectional behaviour. The predicted early dip from lateral practice is visible and small
(3.41 → 3.18 by iteration 2320) and the curriculum climbs from there without stalling.

Mean reward (245–253) is **not** comparable to stage-1b's 305: the reward function itself changed
(sharper tracking kernels return less for the same behaviour, and three penalties were raised).
The comparable quantity is `error_vel_xy`, which is **0.334 against stage-1b's 0.343 — at terrain
level 5.01 instead of 2.26.** Equal tracking error on substantially harder ground is the healthy
signature, the same one stage-1 showed.

### 3.2 Reward-term breakdown, and what it says about the smoothness levers

Dividing each episode-reward total by its weight recovers the raw behavioural quantity, which is
what makes stage-1b and stage-1c comparable despite the weight changes:

| term | stage-1b total | stage-1c total | raw value 1b → 1c | reading |
|---|---:|---:|---|---|
| `action_smoothness` | −3.58 @ −2.5 | −4.60 @ −4.0 | 1.432 → **1.149** | **−20 % action rate** |
| `base_motion` | −0.29 @ −2.0 | −0.52 @ −4.0 | 0.147 → **0.129** | −12 % body oscillation |
| `base_orientation` | −0.09 @ −1.0 | −0.15 @ −1.5 | 0.092 → 0.103 | +12 % static tilt — expected, see below |
| `joint_vel` | −0.08 @ −1e-2 (hips) | −0.21 @ −3e-2 (all) | not comparable | different joint set |
| `base_linear_velocity` | +6.83 @ std 1.0 | +6.11 @ std 0.5 | — | lower by construction (sharper kernel) |
| `base_angular_velocity` | +7.20 @ std 2.0 | +7.10 @ std 1.0 | — | nearly held at **double** the kernel sharpness |

The `base_orientation` rise is not a smoothness regression: it is static tilt, and stage-1c spends
its time at terrain level 5.01 where a correctly slope-aligned body is *supposed* to be tilted.
That is exactly the quantity §2.3 argued should not be forced down, and the oscillation metric that
was the actual complaint (`base_motion`) fell.

## 4. Eval methodology

`eval_spot_cmd.py` per-axis, as established in stage-1b — never distance-per-episode, which scored
the stage-1 drift as a success. Extended this session with the metrics the stage-1b gates were blind
to:

- **signed body-frame `v_y`** during the ±vx holds. This is the veer. The existing per-axis gate uses
  `‖v_xy − cmd_xy‖`, a magnitude that cannot resolve a *consistent direction*, which is why stage-1b
  passed every gate and still veered left on hardware. New gate: worst |mean `v_y`| ≤ 0.05 m/s.
- **open-loop heading drift** over the hold, in degrees (`wrap_to_pi` of the heading change).
- **roll and pitch** from the body-frame gravity vector: signed mean (catches the +4.4° standing
  roll), standard deviation over the hold (the oscillation amplitude) and per-env max (directly
  comparable to the deploy report's "|roll| max 7–9°").

Both policies are evaluated under the **same** task (`Isaac-Velocity-Rough-Spot-Stage1c-Play-v0`),
flat and rough, 64 envs, 950-step (19 s) holds, 100-step warm-up discarded. The stage-1c and
stage-1b play configs have identical terrain, physics, observation and event settings, and the eval
forces `vel_command_b` every step, so the differing command term and reward weights cannot influence
the measurement — this is a stronger like-for-like than running each policy under its own task.

## 5. Results

**11 of 12 gates pass.** The one failure is the gate this stage was built to fix: 19 s left-hold
survival on rough terrain is **50/64 against the ≥56/64 stage-1 parity bar**. Everything else —
per-axis tracking on both terrains, the new veer gate, retention, and action-rate smoothness —
passes, several by a wide margin.

Sources: `train_logs/eval_stage1{b,c}_{flat,rough}.log`, all four under
`Isaac-Velocity-Rough-Spot-Stage1c-Play-v0`, 64 envs, 19 s holds. Stage-1b is `model_2297.pt`,
stage-1c is `model_3296.pt`.

### 5.1 Gate table

| # | gate | criterion | stage-1b | stage-1c | |
|---|---|---|---:|---:|---|
| 1 | zero-hold displacement (flat) | ≤ 0.10 m | 0.014 | **0.007** | PASS |
| 2 | forward `vx=+0.8` (flat) | lin err ≤ 0.15 | 0.084 | **0.055** | PASS |
| 3 | backward `vx=−0.8` (flat) | lin err ≤ 0.15 | 0.097 | **0.050** | PASS |
| 4 | left `vy=+0.5` (flat) | lin err ≤ 0.15 | 0.098 | **0.081** | PASS |
| 5 | right `vy=−0.5` (flat) | lin err ≤ 0.15 | 0.073 | **0.061** | PASS |
| 6 | yaw+ `wz=+1.0` (flat) | ang err ≤ 0.15 | 0.042 | 0.058 | PASS |
| 7 | yaw− `wz=−1.0` (flat) | ang err ≤ 0.15 | 0.067 | 0.068 | PASS |
| 8 | **veer** — worst \|mean `v_y`\| over ±vx holds | ≤ 0.05 m/s | 0.046 flat / 0.034 rough | **0.017 flat / 0.016 rough** | PASS |
| 9 | **left-hold survival, rough** | ≥ 56/64 | 48/64 | **50/64** | **FAIL** |
| 10 | left lateral tracking, rough | lin err ≤ 0.15 | 0.187 | **0.118** | PASS |
| 11 | retention — forward `vx=+0.8` distance, rough | within 10 % of 13.332 m | 13.077 | **13.236** (−0.7 %) | PASS |
| 12 | smoothness — action rate on rough driving holds | ≤ stage-1b | 0.947–1.252 | **0.812–1.071** | PASS |

Roll/pitch oscillation is reported in §5.5 as a diagnostic rather than scored. No numeric threshold
for it was fixed before the run, and inventing one after seeing the numbers would not be a gate.

### 5.2 Per-axis tracking

Stage-1c passes 7/7 on **both** terrains. Stage-1b passed 7/7 on flat but **5/7 on rough**, failing
backward (0.159) and left (0.187) — the rough failures the stage was aimed at.

| phase | flat err 1b → 1c | rough err 1b → 1c | rough valid 1b → 1c |
|---|---|---|---:|
| zero-hold (disp m) | 0.014 → **0.007** | 0.036 → **0.007** | 64 → 64 |
| forward `vx=+0.8` | 0.084 → **0.055** | 0.141 → **0.118** | 57 → 57 |
| backward `vx=−0.8` | 0.097 → **0.050** | 0.159 *FAIL* → **0.127** | 59 → 60 |
| left `vy=+0.5` | 0.098 → **0.081** | 0.187 *FAIL* → **0.118** | 48 → **50** |
| right `vy=−0.5` | 0.073 → **0.061** | 0.144 → **0.117** | 55 → **62** |
| yaw+ `wz=+1.0` (ang) | 0.042 → 0.058 | 0.059 → 0.068 | 64 → **63** |
| yaw− `wz=−1.0` (ang) | 0.067 → 0.068 | 0.071 → **0.070** | 59 → **61** |

Two honest regressions in this table, both small: the yaw angular errors rose slightly on both
terrains (0.042 → 0.058 flat, 0.059 → 0.068 rough) and yaw+ lost one env on rough (64 → 63). Both
sit at roughly 40 % of the gate and are the expected price of a `base_angular_velocity` kernel
sharpened from std 2.0 to 1.0 while lateral and straight practice took sampling budget. On flat,
stage-1c also lost one env on the right hold (64 → 63); every other flat hold is 64/64 for both.

Zero-hold displacement fell 5× on rough (0.036 → 0.007 m) and standing action rate fell 8×
(0.0081 → 0.0010). Station-keeping — the thing stage-1b was built for — did not regress; it improved.

### 5.3 Veer and heading drift

The veer metric moved decisively in the right direction: worst |mean `v_y`| over the ±vx holds fell
**0.046 → 0.017 m/s on flat and 0.034 → 0.016 on rough**, a ~2.7× reduction on both terrains. The
straight-command sampling change (§2.1) is the plausible cause — it is the only lever that makes a
pure-vy error the whole error.

**This does not certify the hardware veer is gone, and the report should not be read that way.**
Stage-1b passed this same gate on both terrains (0.046 and 0.034, both under 0.05) and then produced
**0.22 m/s of lateral drift on the robot** — the sim metric under-reported the hardware behaviour by
roughly 5×. Note also that flat was the *more* conservative of the two terrains for stage-1b
(0.046 vs 0.034), so this is not a case of flat under-detecting and rough catching it: both terrains
under-detect relative to hardware, and the gap is a sim-to-real gap, not a terrain-selection one. The
correct reading of the 2.7× is *directional evidence*, to be confirmed on the robot by repeating the
`deploy_stage1_report.md` §A4 straight-back and 18 s open-loop runs.

Heading drift is genuinely mixed and did not improve as a whole:

| hold | flat drift 1b → 1c | rough drift 1b → 1c |
|---|---|---|
| forward `vx=+0.8` | −12.4° → **+6.9°** | +4.3° → **+3.5°** |
| backward `vx=−0.8` | +8.1° → −16.3° | +12.2° → −19.0° |

The forward axis — the one the deploy report measured at ~25° over 18 s — improved on both terrains,
to 3.5° rough / 6.9° flat. The backward axis got **worse on both**, roughly doubling to 16–19°, and
flipped sign. Since the drift sign is no longer consistent between the two directions, this looks
less like a fixed bias than like residual noise the sharpened angular kernel has not removed. The
yaw-hold drift figures (−60.6°, +70.2° and so on) are `wrap_to_pi` of a commanded ~1088° rotation and
carry no information; ignore them.

### 5.4 Survival on rough — the failed gate

Left-hold survival is **50/64, six envs short of the 56/64 stage-1 parity bar.** Stage-1b measured
48/64 under this identical eval (§1 quotes 46/64 from the stage-1b report, taken under that report's
own eval configuration; 48/64 is the like-for-like re-measurement). So the gain from all of §2.2 is
**+2 envs**, which is not a fix.

What *did* move on that same hold is the quality of the strafe, substantially:

- lateral tracking error 0.187 → **0.118** (a gate failure turned into a pass);
- achieved `v_y` 0.447 → **0.506** against a 0.5 command;
- roll standard deviation 3.04° → **1.69°** and roll max **15.66° → 10.05°**;
- mean upright fraction 0.959 → **0.998**.

The honest summary is that stage-1c fixed how well the robot strafes on rough ground without fixing
how often it falls over doing it. Right-hold survival did improve materially (55 → 62), so the
residual failure is specifically **left**-biased — consistent with the leftward asymmetry that
started this whole stage, and worth suspecting as one unresolved root cause rather than two
independent problems. Across all seven rough holds stage-1c banks 417 surviving env-holds against
stage-1b's 406.

### 5.5 Smoothness and attitude

Action rate is **lower on every single rough driving hold**, by 7–20 %:

| hold | act rate 1b → 1c | ang acc 1b → 1c |
|---|---|---|
| forward | 1.252 → **1.071** (−14 %) | 12.08 → **10.13** |
| backward | 1.161 → **1.046** (−10 %) | 10.94 → **10.55** |
| left | 1.102 → **1.026** (−7 %) | 12.66 → **10.78** |
| right | 1.088 → **0.964** (−11 %) | 10.77 → **10.12** |
| yaw+ | 1.035 → **0.824** (−20 %) | 10.40 → **8.46** |
| yaw− | 0.947 → **0.812** (−14 %) | 7.82 → **7.02** |

This matches the −20 % raw `action_smoothness` value measured in training (§3.2) and confirms the
−4.0 weight was sufficient without the briefed −5.0.

Roll/pitch oscillation improved on rough but **did not clear the 7–9° band the deploy report
complained about** — the peaks are still 8–12°:

| hold (rough) | roll sd 1b → 1c | roll max 1b → 1c | pitch sd 1b → 1c | pitch max 1b → 1c |
|---|---|---|---|---|
| forward | 1.78 → 1.70 | 10.27 → 11.73 | 2.11 → 1.63 | 9.88 → 8.17 |
| backward | 2.04 → 1.61 | 8.35 → 7.94 | 2.18 → 1.97 | 8.50 → 7.64 |
| left | 3.04 → **1.69** | 15.66 → **10.05** | 1.27 → 1.16 | 6.37 → 5.68 |
| right | 1.81 → 1.32 | 9.11 → 8.18 | 1.41 → 1.63 | 6.65 → 8.52 |
| yaw+ | 1.91 → 1.29 | 9.26 → 9.21 | 1.06 → 1.01 | 5.66 → 7.03 |
| yaw− | 0.96 → 0.82 | 6.78 → 7.18 | 0.94 → 0.99 | 5.66 → 6.14 |

Roll standard deviation — the amplitude of the oscillation, which is what `base_motion` actually
instruments — fell on **all six** driving holds, and the worst-case roll peak fell 15.66° → 11.73°
(−25 %). Against that, **forward roll max rose 10.27° → 11.73°**, and pitch max regressed on three
holds (right 6.65 → 8.52, yaw+ 5.66 → 7.03, yaw− 5.66 → 6.14). On flat the amplitudes are
essentially unchanged (worst roll max 8.78 → 8.95, worst pitch max 5.30 → 6.04, both marginally
worse). So: the *body-oscillation* lever worked where it was aimed — rough terrain, lateral holds —
and did nothing visible on flat ground, where roll and pitch peaks are as busy as before.

**Standing attitude did not resolve; it partly rotated.** The +4.4° constant standing roll is now
**+3.05° on rough / +3.20° on flat** (from +4.71 / +4.49), a ~1.4° reduction. But standing pitch
moved the other way, from −2.13° / −2.18° to **−3.65° / −3.45°**. The total standing tilt magnitude
therefore only fell from 5.17° to 4.76° on rough (−8 %) and 4.99° to 4.70° on flat (−6 %). The
−1.5 `base_orientation` weight redistributed the bias between axes rather than removing it; the
robot still stands measurably off-level, and a −1.5 static-tilt penalty is evidently too weak to
zero it without the ramp-capability cost §2.3 rules out. Treat the standing-attitude bias as **open**.

## 6. Verdict

Stage-1c is a **partial success and is the better policy of the two**, but it does not close all
three deployment complaints.

- **Veer (complaint 1) — improved, unproven.** 2.7× better on the sim metric, but that metric under-
  reported stage-1b's hardware veer by ~5×, so only a robot run settles it. Forward heading drift
  improved; backward heading drift regressed to 16–19°.
- **Lateral on rough (complaint 2) — half fixed, gate failed.** Tracking error 0.187 → 0.118 and roll
  stability on the left hold improved sharply, but survival is 50/64 against a 56/64 bar. Right-hold
  survival improved (55 → 62) while left did not, pointing at a leftward asymmetry that is probably
  the same root cause as complaint 1.
- **Gait smoothness (complaint 3) — improved on rough, unchanged on flat.** Action rate down 7–20 %
  on every rough hold, worst-case roll swing down 25 %; but the peaks are still 8–12° rather than
  under the 7–9° band, flat is unchanged, and the standing tilt only shifted between roll and pitch.

Against that, the run also **recovered full terrain-curriculum parity with stage-1** (`terrain_levels`
5.01 vs 2.26) at equal tracking error, and passes 7/7 per-axis on rough where stage-1b passed 5/7.
Retention held (−0.7 % on forward distance) and station-keeping improved.

Recommended next step is a **hardware A/B on the veer specifically** — repeat `deploy_stage1_report.md`
§A4 with the stage-1c policy, since that is the only measurement that can resolve the one claim this
report cannot. The rough left-hold survival gate should stay open and be the target of a stage-1d;
the leftward asymmetry shared by the failed survival gate and the original veer complaint is the most
promising single thread to pull.
