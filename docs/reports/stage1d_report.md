# Stage 1d — levelness: keeping the body parallel to the ground

**Date:** 2026-07-27 · **Agent:** stage1d-trainer
**Warm start:** `spot_rough_omni/2026-07-26_11-24-58_stage1c/model_3296.pt`
**Predecessors:** `stage1c_report.md`, `rough_env_training_report.md` (stages 1 and 1b)
**Status:** see §5 — results and gate table.

Stage-1c was deployed and teleoperated on `ramp_world`. The user's verdict: it walks well and is very
stable, but the body "does not stay parallel to the ground — a lot of the time it is a little tilted
in the roll axis." That is the whole target of this stage.

The measurements agreed with the complaint. Stage-1c stands +3.05°/+3.20° in roll and −3.65°/−3.45°
in pitch (rough/flat) — the stage-1b +4.4° roll bias had largely *rotated* into pitch rather than
resolved — and peaks at 8–12° of roll on rough driving holds against the stock flat policy's ~2°.

---

## 1. The invariant that was not touched

**Every reward gate stays command-only.** The stage-1 drift bug was a threshold exploit: three
shipped terms gated on `cmd > 0 OR body_vel > 0.5`, so at zero command the robot's own speed picked
the branch. Nothing added in stage-1d reads body velocity to decide whether a term applies — the one
new gated term (`terrain_orientation_standing`) gates on `‖cmd‖ < 0.05` and nothing else.

Also unchanged: the **blind 48-dim observation**, the network, the structured command sampling and
sharpened tracking kernels from stage-1c, `stand_still` −3.0, `rel_standing_envs` 0.25, tracking
weights 8.0, `gait` 5.0, `base_motion` −4.0, the terrain mix, physics, actuators, action scale and
decimation. The deployment contract is identical: **policy-file swap only, `spot_env.yaml`
untouched**. Stage-1b and stage-1c run directories were only ever read.

## 2. Why the previous attitude term could not do this job

Stage-1c's only attitude instrument was `base_orientation_penalty`, which measures
`‖projected_gravity_xy‖` — tilt against **world** level. On a 0.4 rad ramp a correctly slope-aligned
body scores sin(0.4) = 0.39, so the term charges the robot for exactly the pitch a climb requires.
That is why stage-1 had to weaken it from the shipped −3.0 to −1.0 and why stage-1c could only lift
it to −1.5, which was far too weak to remove a ~4.7° standing bias. Raising it further would have
traded away the ramp capability that is the entire point of this policy line.

The resolution is that **"parallel to the ground" never meant world-level in the first place.** It
means parallel to the local support surface. Measured against *that* reference the two goals stop
competing, and the penalty can carry real weight at no cost to slope walking.

This is not a hypothetical distinction. Measured live during the stage-1d run at iteration ~20, the
stage-1c policy's mean **terrain-relative** tilt (raw 0.100, ≈5.7°) is *larger* than its mean
**world-frame** tilt (raw 0.068, ≈3.9°). The policy holds itself closer to world level than to the
ground it is standing on — which is precisely the thing the user sees.

### 2.1 Estimating the support surface

The policy is blind, but the *reward* may use simulator ground truth, and doing it reward-side keeps
the 48-dim observation and the deployment contract untouched. Two candidates were considered:

- **A ray-cast height probe under the base.** Exact and gait-independent, but requires re-enabling a
  `RayCaster` sensor in the scene. Rejected: the flat eval path sets `terrain_type = "plane"`, and a
  ray caster against a ground-plane prim is a known failure mode, so this would have put the flat
  half of the evaluation at risk for a benefit that only materialises on rough ground.
- **A plane through the four feet.** Needs no sensor at all, behaves identically in training, play,
  flat and rough, and is *exact* on flat ground. Chosen.

The normal is taken as the cross product of the two **diagonals** (fl→hr and fr→hl) rather than by a
least-squares fit. That is exact for four coplanar feet, and — the reason it is the right choice for
this robot — it is unusually insensitive to Spot's trot. `GaitReward` synchronises exactly the pairs
(fl, hr) and (fr, hl), so a trot lifts each diagonal's two endpoints *together*, and raising both
ends of a diagonal by the same amount leaves that diagonal's **direction** unchanged. Swing height
therefore largely cancels out of the estimate.

There is deliberately **no contact gating**. A `≥3 feet down` branch would fire only intermittently
during a trot (which normally has two feet down), so the fallback would carry most of the traffic
anyway — and it would reintroduce exactly the class of discontinuous reward gate that produced the
stage-1 drift exploit. All four feet always contribute.

The resulting penalty is `‖n_body,xy‖` where `n_body` is the unit surface normal in the body frame:
deliberately the **same functional form** as the shipped `base_orientation_penalty`, so the two are
directly comparable, the magnitude reads in familiar units (0.026 is 1.5°), and on level ground the
new term reduces to the old one identically. Linear rather than squared, because the target is a
constant few-degree *bias* and a squared penalty's gradient vanishes exactly where the remaining
error lives.

## 3. Config deltas from stage-1c

All additive — `SpotRoughStage1cEnvCfg` and both earlier run directories are untouched and still
reproducible.

| File | Change |
|---|---|
| `spot/mdp/symmetry.py` | **new** — left/right mirror for the 48-dim obs and 12-dim action |
| `spot/mdp/rewards.py` | **added** `terrain_relative_orientation_penalty`, `terrain_relative_orientation_standing_penalty`, `_support_surface_normal_b` |
| `spot/mdp/__init__.py` | export the new module |
| `spot/rough_env_cfg.py` | **added** `SpotRoughStage1dEnvCfg`, `…_PLAY`, `SPOT_FEET_ORDERED_CFG` |
| `spot/agents/rsl_rl_ppo_cfg.py` | **added** `SpotRoughStage1dPPORunnerCfg` (symmetry augmentation) |
| `spot/__init__.py` | registered `Isaac-Velocity-Rough-Spot-Stage1d-v0` / `-Play-v0` |
| `eval_spot_cmd.py` | **extended** — terrain-relative attitude columns and levelness gates (§4) |
| `run_stage1d_evals.sh` | **new** — like-for-like 1c/1d evaluation driver |

### 3.1 Reward weights

| term | stage-1c | stage-1d | why |
|---|---|---|---|
| `terrain_orientation` | — | **−8.0** | see below |
| `terrain_orientation_standing` | — | **−10.0** | see below |
| `base_orientation` | −1.5 | **−0.5** | now the redundant and slope-hostile half of the pair |
| `base_motion` | −4.0 | −4.0 | unchanged, on purpose |

**`terrain_orientation` at −8.0.** Sized against the measured stage-1c episode-reward breakdown,
where the penalty set runs `action_smoothness` −4.60, `joint_pos` −1.16, `base_motion` −0.52,
`joint_vel` −0.21, `base_orientation` −0.15, against tracking rewards of +6.11 and +7.10. The raw
quantity is the sine of the deviation angle, which the live measurement puts around 0.10 for
stage-1c behaviour, so −8.0 lands the term near −0.8: second only to `action_smoothness` among the
penalties, and still ~8× below either tracking term. That margin is what stops the policy buying
levelness with tracking error. Against stage-1c's effective attitude force (−1.5 × 0.10 = −0.15)
this is roughly a 5× stronger gradient on the quantity the user is complaining about.

**`terrain_orientation_standing` at −10.0.** Standing is the case with no excuse: no command to
track, no swing legs to place, and stage-1c still stood 4.7° off. It stacks on the always-on term
for the 25 % of envs under a zero command and costs a driving env exactly zero.

**`base_orientation` down to −0.5, not to zero.** A weak world-level anchor is still worth keeping on
the box and stair tiles, where a four-foot plane is a poorer estimate of a walkable surface than it
is on ramps and dunes.

**`base_motion` held at −4.0.** It is the roll/pitch *rate* instrument and it demonstrably worked in
stage-1c (raw body oscillation −12 %, roll standard deviation down on all six driving holds). Raising
it would compete with the two attitude terms for the same budget and invites the "buy stillness with
tracking error" failure the stage-1c report argued against. The residual complaint is a static bias,
which is a *position* phenomenon, and the terms above are the ones that own it.

### 3.2 Symmetry — the decision, and why it went in

**It went in, combined with the orientation change in a single run.**

The case for it: stages 1b and 1c both produced a policy with *signed* left/right defects — a
repeatable leftward veer on hardware, a constant **positive** roll while standing, and a rough left
hold surviving 50/64 while its mirror image, the right hold, survived 62/64. Those read as three
complaints but they are most plausibly one: nothing in the training setup ever told PPO that Spot is
left/right symmetric, so it was free to learn a different controller per side, and whatever asymmetry
the seed handed it survived to convergence. Data augmentation states the symmetry directly — every
transition is presented to the optimiser mirrored as well as original, so a policy that behaves
differently on the two sides is penalised by construction. The orientation terms treat the symptom;
this is the only lever aimed at the cause.

The case for deferring it was the risk of a silently-wrong joint mapping, which would train on
physically impossible mirrored states while looking perfectly healthy. That risk was **removed rather
than accepted**:

- the permutation is resolved **by joint name at runtime**, not hard-coded — Isaac Sim's articulation
  ordering is a property of the USD parse, not something to assume;
- it is then **verified against the robot's own nominal stance**. Spot's default stance is
  `[fh]l_hx = +0.1` against `[fh]r_hx = −0.1` with side-independent `hy` and `kn`, so mirroring
  `default_joint_pos` must reproduce `default_joint_pos` exactly. It only does if both the
  permutation and the `hx` sign flip are right, and the code raises if it does not.

A 512-env smoke run confirmed the whole path before the real run was launched: mapping resolved and
verified, both new reward terms live in the episode breakdown, 0 tracebacks, 0 CPU-fallback lines.

**Only the left/right mirror is implemented.** Isaac Lab's ANYmal reference implementation
(`velocity/mdp/symmetry/anymal.py`) also applies a front/back mirror. That is valid for ANYmal's
fore-aft symmetric leg layout but **not** for Spot, whose nominal stance sets `f[rl]_hy = 0.9`
against `h[rl]_hy = 1.1` — the front and hind legs are not mirror images, so a front/back
augmentation would feed the optimiser transitions the robot cannot physically produce.

Resolved mapping (printed by the run itself):

```
joint order    : ['fl_hx','fr_hx','hl_hx','hr_hx','fl_hy','fr_hy','hl_hy','hr_hy','fl_kn','fr_kn','hl_kn','hr_kn']
mirror perm    : [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]
sign flip (-1) : ['fl_hx','fr_hx','hl_hx','hr_hx']
```

Observation mirror (48-dim, blind, layout unchanged — the transform only permutes and sign-flips
existing entries):

| slice | term | mirror |
|---|---|---|
| `[0:3]` | base linear velocity | `(vx, −vy, vz)` |
| `[3:6]` | base angular velocity | `(−ωx, ωy, −ωz)` |
| `[6:9]` | projected gravity | `(gx, −gy, gz)` |
| `[9:12]` | velocity command | `(vx, −vy, −ωz)` |
| `[12:24]` | joint positions | leg swap + `hx` sign flip |
| `[24:36]` | joint velocities | leg swap + `hx` sign flip |
| `[36:48]` | previous action | leg swap + `hx` sign flip |

Data augmentation only, no mirror loss — the route Isaac Lab's own ANYmal configuration uses, needing
no extra loss coefficient to balance, and leaving the network, observation and checkpoint format
untouched so the stage-1c warm start loads unchanged. With `use_mirror_loss = False` rsl_rl still
**logs** the mirror loss, which is a free direct read-out of exactly the asymmetry this stage is
attacking; it is tracked in §4.1.

The symmetry function is referenced as a `"module:attribute"` string rather than imported, so rsl_rl
resolves it at runtime. That avoids importing the task's `mdp` package from inside its sibling
`agents` package, and makes the reference dump readably into the run's own `params/agent.yaml`.

## 4. Training run

```
task        Isaac-Velocity-Rough-Spot-Stage1d-v0
num_envs    2048        max_iterations 1000  (counter runs 3296 -> 4295)
warm start  --resume --load_run 2026-07-26_11-24-58_stage1c --checkpoint model_3296.pt
run dir     ~/Code/Projects/master_project/spot_isaac_rl/IsaacLab/logs/rsl_rl/spot_rough_omni/2026-07-26_22-16-14_stage1d/
stdout log  ~/Code/Projects/master_project/spot_isaac_rl/train_logs/stage1d_20260727_001608.log
smoke run   train_logs/stage1d_smoke_20260727_001408.log  (512 envs, 5 iters, pre-flight only)
```

`experiment_name` deliberately stays `spot_rough_omni`, as in stage-1c, so `train.py` resolves
`--load_run` against a sibling directory and the resume is unambiguous.

1,000 iterations in **30 m 35 s**, 0 CPU-fallback lines, 0 tracebacks. Per-iteration cost is
**unchanged** from stage-1c (1.84–1.91 s against 1.90 s): the doubled PPO minibatch costs almost
nothing because learning is ~0.08 s of a ~1.9 s iteration and collection dominates.

### 4.1 Training curve

| iter | reward | ep. len | **sym loss** | `terrain_levels` | `error_vel_xy` | `terrain_orientation` | `base_orientation` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3296 (resume) | 0.06 | 12 | 1.327 | 3.40 | 0.020 | −0.011 | −0.001 |
| 3350 | 235.2 | 927 | 0.937 | 3.32 | 0.268 | −1.069 | −0.044 |
| 3500 | 238.6 | 971 | 0.819 | 4.14 | 0.328 | −0.868 | −0.037 |
| 3700 | 228.2 | 940 | 0.751 | 4.58 | 0.279 | −0.639 | −0.032 |
| 3900 | 230.9 | 942 | 0.697 | 4.72 | 0.338 | −0.693 | −0.032 |
| 4100 | 218.7 | 915 | 0.628 | 4.77 | 0.295 | −0.602 | −0.029 |
| **4295 (final)** | **228.3** | **914** | **0.567** | **4.92** | **0.269** | **−0.495** | **−0.027** |

Three things to read off this table.

**The symmetry loss fell monotonically, 1.327 → 0.567 (−57 %).** This is rsl_rl's own measurement of
how differently the policy behaves on mirrored states, taken on the on-policy distribution, and it is
the most direct evidence available that the root-cause lever did what it was supposed to.

**Terrain-relative tilt fell 39 %** — raw `terrain_orientation` 0.101 (iteration 3400) → 0.062, i.e.
≈5.8° → ≈3.5° averaged over every env and every terrain level. World-frame tilt fell further, raw
0.103 → 0.054, *despite* its weight being cut from −1.5 to −0.5. On the mostly-ramp terrain mix the
two references correlate, so pulling hard on the correct one drags the other along for free.

**Terrain difficulty and tracking both held.** `terrain_levels` recovered to 4.92 against stage-1c's
5.01, and `error_vel_xy` finished at **0.269 against stage-1c's 0.334** — a 19 % *improvement* in
tracking error at effectively the same terrain difficulty. Mean reward (228 vs 245) is not comparable
across the two runs because the reward function itself changed.

## 5. Results

**13 of 15 gates pass.** All twelve stage-1c gates are retained and pass, including the one that
stage-1c **failed** — rough left-hold survival, now exactly at the 56/64 bar. Of the three new
levelness gates, standing levelness passes with a 6× margin of improvement; the two walking-roll
gates fail, both after large improvements, and §5.4 is honest about a methodology error in how one of
them was scored.

Sources: `train_logs/eval_stage1{c_rerun,d}_{flat,rough}.log`, all four under
`Isaac-Velocity-Rough-Spot-Stage1c-Play-v0`, 64 envs, 19 s holds. Stage-1c is `model_3296.pt`,
stage-1d is `model_4295.pt`.

### 5.1 Gate table

| # | gate | criterion | stage-1c | stage-1d | |
|---|---|---|---:|---:|---|
| 1 | zero-hold displacement (flat) | ≤ 0.10 m | 0.007 | **0.003** | PASS |
| 2 | forward `vx=+0.8` (flat) | lin err ≤ 0.15 | 0.055 | 0.056 | PASS |
| 3 | backward `vx=−0.8` (flat) | lin err ≤ 0.15 | 0.050 | 0.059 | PASS |
| 4 | left `vy=+0.5` (flat) | lin err ≤ 0.15 | 0.081 | **0.078** | PASS |
| 5 | right `vy=−0.5` (flat) | lin err ≤ 0.15 | 0.061 | 0.070 | PASS |
| 6 | yaw+ `wz=+1.0` (flat) | ang err ≤ 0.15 | 0.058 | **0.046** | PASS |
| 7 | yaw− `wz=−1.0` (flat) | ang err ≤ 0.15 | 0.068 | **0.066** | PASS |
| 8 | veer — worst \|mean `v_y`\| over ±vx holds | ≤ 0.05 m/s | 0.017 / 0.016 | 0.023 / 0.022 | PASS |
| 9 | **left-hold survival, rough** | ≥ 56/64 | 50 *FAIL* | **56** | **PASS** |
| 10 | left lateral tracking, rough | lin err ≤ 0.15 | 0.118 | 0.119 | PASS |
| 11 | retention — forward distance, rough | within 10 % of 13.236 m | 13.236 | **13.461** (+1.7 %) | PASS |
| 12 | smoothness — action rate, rough driving holds | ≤ stage-1c (0.812–1.071) | 0.812–1.071 | **0.688–0.939** | PASS |
| 13 | **standing tilt magnitude** | ≤ 1.5° | 4.70 / 4.44 | **0.79 / 0.89** | **PASS** |
| 14 | **walking roll peak** | ≤ 5.0° flat / 8.0° rough | 25.91 / 34.30 | 6.63 / 18.57 | **FAIL** |
| 15 | **walking roll bias** — worst \|mean roll\| | ≤ 1.0° | 11.68 / 12.37 | 2.36 / 1.54 | **FAIL** |

Paired values are flat / rough. Gates 13–15 are scored against the **terrain-relative** reference;
see §5.4 for why that matters for gate 14 in particular.

Stage-1d also passes **7/7 per-axis on rough**, as stage-1c did: forward 0.115, backward 0.125,
left 0.119, right 0.110, yaw+ 0.059, yaw− 0.086, zero-hold 0.004 m.

### 5.2 Levelness — the point of the stage

This is the result the stage was built for, and it is unambiguous.

**Standing.** Tilt magnitude at zero command collapsed from **4.70° to 0.79° on flat** and **4.44° to
0.89° on rough** — roughly a 5–6× reduction, comfortably inside the 1.5° gate. The stage-1c bias that
had merely *rotated* between roll and pitch between stages 1b and 1c is gone on both axes at once:
standing roll +3.20° → −0.05° and standing pitch −3.45° → −0.79° on flat.

**Walking.** Every driving hold improved on every attitude statistic, on both terrains. Mean roll
against the local surface, which is the "a little tilted in the roll axis" the user reported:

| hold | flat 1c → 1d | rough 1c → 1d |
|---|---|---|
| forward | +8.46 → **−2.36** | +8.29 → **−1.54** |
| backward | +6.07 → **+0.24** | +5.61 → **+0.38** |
| left | +4.96 → **+0.62** | +4.44 → **+0.11** |
| right | +8.52 → **−1.49** | +8.73 → **−0.66** |
| yaw+ | +11.68 → **−0.39** | +12.37 → **−0.37** |
| yaw− | +4.49 → **+0.32** | +5.14 → **+0.33** |

Note the **signs**. Stage-1c's mean roll is positive on all seven phases of both terrains, +3.05° to
+11.68° — a systematic lean to one side, exactly the signature of an unstated symmetry. Stage-1d's
signs are mixed and the magnitudes are 3–30× smaller. The constant lean is gone; what is left is
small residual noise with no consistent direction.

World-frame numbers tell the same story: worst driving-hold mean roll 7.16° → 1.97° on flat and
6.81° → 2.52° on rough, and worst world-frame roll peak 8.95° → **3.29°** on flat, 11.73° → **8.77°**
on rough.

### 5.3 Symmetry — did the root-cause lever actually work?

Three independent lines of evidence, and they do **not** all agree. Reported in full.

**1. Behavioural symmetry: yes, decisively.** Rough-terrain survival on the mirrored pair of holds:

| | left hold | right hold | gap |
|---|---:|---:|---:|
| stage-1c | 50/64 | 62/64 | **12 envs** |
| stage-1d | 56/64 | 57/64 | **1 env** |

The gap essentially vanished. Note *how* it closed: left rose by 6 and right fell by 5. Symmetry
augmentation **equalised** the two sides rather than lifting both, which is precisely what it is
supposed to do and is much stronger evidence for the mechanism than a uniform improvement would have
been. Total surviving env-holds across all seven rough phases is 421 against stage-1c's 417, so the
equalisation was not bought with net capability.

**2. On-policy symmetry loss: yes.** 1.327 → 0.567, −57 %, monotone (§4.1).

**3. Network-level mirror equivariance: barely.** Probing the *exported* policies directly:

| probe | stage-1c | stage-1d |
|---|---:|---:|
| mirror-consistency RMSE over 4096 random obs | 2.043 | 1.852 |
| …normalised by action RMS | 1.18 | 1.20 |
| single-step action asymmetry at a level standing state (rms) | 0.817 | 0.792 |

**These probes are essentially flat, and that is worth stating plainly rather than burying.** The
honest reading is that the augmentation changed the policy's behaviour *on the state distribution the
robot actually visits* — which is what the survival gap and the roll-bias signs measure, and what
matters for deployment — without making the network globally mirror-equivariant. The random-obs probe
in particular evaluates the network far off the manifold of physically realisable observations
(gravity vectors that are not unit norm, joint velocities inconsistent with joint positions), where a
network's behaviour says little about anything. It is reported because it was run, not because it is
a good measurement.

If a stronger guarantee is wanted, the lever is `use_mirror_loss = True` with a non-zero
`mirror_loss_coeff`, which adds the mirror term to the optimised loss instead of only logging it.
That is the natural stage-1e experiment and it is now one config line away.

### 5.4 The two failed gates, and a methodology error in one of them

**Gate 15, walking roll bias (≤ 1.0°): honest fail.** Worst |mean roll| over the six driving holds is
2.36° on flat and 1.54° on rough, against a 1.0° bar, from 11.68° and 12.37°. That is a 5–8×
improvement that still misses. The bar was set aggressively on purpose and the miss is real.

**Gate 14, walking roll peak: fail as scored, but the statistic is wrong.** This is my error and it
should not be glossed.

The thresholds (≤5.0° flat, ≤8.0° rough) were derived in §4 of the pre-registration from stage-1c's
**world-frame** roll maxima of 8.95° and 11.73°. The eval script scores them against the
**terrain-relative** roll maximum. Those are not the same quantity, and the terrain-relative
*maximum* is a bad statistic: it is the single most extreme instantaneous value of a gait-phase
dependent estimator over 950 steps. The tell is in stage-1c's own numbers — its terrain-relative roll
max reaches **34.30°** on rough while its world-frame roll max on the same hold is 11.73°. A ±34°
swing of the *body* is not physically happening; that is the four-foot plane estimator during swing
transitions, not body attitude. The estimator's mean and standard deviation are trustworthy (§2.1
argues why, and the flat-terrain columns confirm it — on flat ground the terrain-relative and
world-frame means agree to 0.01°); its extremum is not.

Scored against the world-frame maximum the thresholds were actually derived from:

| | criterion | stage-1c | stage-1d | |
|---|---|---:|---:|---|
| walking roll peak, flat | ≤ 5.0° | 8.95 | **3.29** | PASS |
| walking roll peak, rough | ≤ 8.0° | 11.73 | **8.77** | FAIL by 0.77° |

So the intended gate passes on flat and misses narrowly on rough. **The 13/15 headline count keeps
the stricter as-coded scoring** — it is not right to re-score a gate after seeing the numbers, and
gate 14 is recorded as a FAIL. But the fix for the next stage is to score the peak on the world-frame
maximum, or better, on the terrain-relative *standard deviation*, and to leave the terrain-relative
maximum out of the gate set entirely.

### 5.5 Smoothness — an unexpected win

Action rate is **lower on every single driving hold on both terrains**, by 3–21 %:

| hold | flat 1c → 1d | rough 1c → 1d |
|---|---|---|
| forward | 0.954 → **0.805** | 1.071 → **0.939** |
| backward | 0.947 → **0.825** | 1.046 → **0.928** |
| left | 0.935 → **0.723** | 1.026 → **0.823** |
| right | 0.846 → **0.704** | 0.964 → **0.842** |
| yaw+ | 0.775 → **0.614** | 0.824 → **0.688** |
| yaw− | 0.783 → **0.724** | 0.812 → **0.791** |

Base angular acceleration fell on 11 of the 12 driving holds too (e.g. rough forward 10.13 → 9.38,
flat yaw+ 7.33 → 4.45). This was **not** predicted — mid-run the raw training `action_smoothness`
value had gone the *wrong* way (1.149 → 1.292), which looked like a regression. It was not: the raw
training figure is averaged across the whole curriculum including harder terrain levels, while the
gate measures held commands on fixed terrain. The measured quantity is what the gate scores, and it
improved everywhere. Worth remembering as a case where the training-log proxy and the eval metric
disagreed and the eval was right.

### 5.6 Honest regressions

Small, and all inside their gates:

- **Veer got slightly worse**: worst |mean `v_y`| 0.017 → 0.023 flat and 0.016 → 0.022 rough. Still
  less than half the 0.05 gate, but the direction is wrong. Note the stage-1c report's warning still
  stands: this sim metric under-reported stage-1b's hardware veer by ~5×, so **neither stage-1c's nor
  stage-1d's veer number certifies anything about the robot.** Only a hardware run does.
- **Right-hold survival on rough fell 62 → 57** (discussed in §5.3 — this is the symmetry
  equalisation, not a capability loss).
- **Flat backward and right tracking rose slightly**: 0.050 → 0.059 and 0.061 → 0.070, both about
  40 % of the 0.15 gate.
- **Zero-hold on rough lost one env**, 64 → 63.
- Lateral hold distances fell (rough left 8.580 → 7.710 m, right 7.994 → 7.743 m) while lateral
  tracking error stayed flat, i.e. slightly slower strafing.

## 6. Verdict

Stage-1d is a **clear success on the complaint it was built for**, and the better policy on almost
every other axis as well.

- **Levelness (the user's complaint) — solved for standing, largely solved for walking.** Standing
  tilt 4.70° → 0.79° (flat) and 4.44° → 0.89° (rough). Walking mean roll against the local surface
  fell 3–30× on all twelve driving holds, and — the qualitative change — the systematic one-sided
  lean is gone: stage-1c leaned positive on all seven phases of both terrains, stage-1d's residual
  has no consistent sign. The two failed gates are both about how much *residual* roll remains, not
  about whether the bias was removed.
- **The left/right root cause — confirmed and largely fixed.** The rough left/right survival gap
  closed from 12 envs to 1, by equalisation rather than by uniform improvement, and the on-policy
  symmetry loss more than halved. The hypothesis that the veer, the standing roll bias and the weak
  left hold were one defect rather than three is now supported by evidence.
- **The stage-1c open gate is closed.** Rough left-hold survival reached 56/64, the stage-1 parity
  bar it had missed since stage-1b (48 → 50 → 56).
- **Nothing regressed materially.** All twelve retained gates pass, tracking error *improved* 19 % in
  training and per-axis tracking held on both terrains, terrain curriculum parity held at 4.92, and
  action rate improved on every driving hold.

**Recommended next steps**, in priority order:

1. **Hardware A/B on the veer**, repeating `deploy_stage1_report.md` §A4. This has been the
   outstanding unresolved claim since stage-1c and no amount of sim work will settle it. Stage-1d's
   sim veer is marginally worse than stage-1c's while its left/right asymmetry is far better, and
   since the leftward hardware veer was hypothesised to be an asymmetry symptom, this is now a
   genuinely informative experiment.
2. **Fix the gate-14 statistic** before any stage-1e: score the walking roll peak on the world-frame
   maximum or the terrain-relative standard deviation, never the terrain-relative maximum.
3. **`use_mirror_loss = True`** if the network-level equivariance in §5.3 is judged worth closing;
   it is one config line and the mapping is already built and verified.
4. The residual walking roll bias (2.4° flat / 1.5° rough) is the remaining levelness work, if the
   user still sees tilt on the robot. Given standing is now at 0.8°, the next teleop session should
   be the judge of whether this is still worth spending a run on.

## 7. Artefacts

```
policy (JIT)  IsaacLab/logs/rsl_rl/spot_rough_omni/2026-07-26_22-16-14_stage1d/exported/policy.pt
policy (ONNX) IsaacLab/logs/rsl_rl/spot_rough_omni/2026-07-26_22-16-14_stage1d/exported/policy.onnx
checkpoint    IsaacLab/logs/rsl_rl/spot_rough_omni/2026-07-26_22-16-14_stage1d/model_4295.pt
eval logs     train_logs/eval_stage1d_{rough,flat}.log, train_logs/eval_stage1c_rerun_{rough,flat}.log
eval driver   run_stage1d_evals.sh
```

Functional check on the exported JIT policy: `torch.jit.load` → input `(1, 48)` → output `(1, 12)`,
all finite, for both a zero observation and a random one (abs max 2.70). **Not deployed** — the
deployment contract is unchanged, so installing it is a `SPOT_POLICY_PT` path swap when wanted.

Stage-1b and stage-1c run directories were only ever read. The pre-flight smoke run left an extra
directory, `spot_rough_omni/2026-07-26_22-14-14_stage1d_smoke/` (512 envs, 5 iterations); it is
disposable.
