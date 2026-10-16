# Isaac Lab rough-terrain Spot — install, config and training report (Stage 1, BLIND)

**Date:** 2026-07-25 · **Agent:** isaac-lab-trainer · **Spec:** `SYNTHESIS.md` in this directory
**Status:** see §7 (live status) — this file is the handoff for whoever picks the run up.

Everything authored by this session lives on the HOST at
`/home/nggyu69/Code/Projects/master_project/spot_isaac_rl/` (bind-mounted into the training
container as `/workspace`), so nothing valuable is trapped in a container writable layer.

---

## 1. Install path — what was done and why

### 1.1 A separate, disposable training container (not the `isaac-sim` one)

The brief preferred installing inside the existing `isaac-sim` container. I did **not**, for one
concrete reason: `isaaclab.sh --install` resolves and pip-installs ~40 packages into Isaac Sim's kit
python (it pulled in `transformers`, `warp-lang`, `gymnasium`, `pin`/`hpp-fcl`, `starlette`, and it
did report one dependency conflict — `fastapi 0.115.7 requires starlette<0.46.0`, and starlette was
moved to 0.49.1). The `isaac-sim` container is load-bearing for the working nvblox/TARE stack, holds
`spot_lidar_ros2.py` + the VLP-16 config **only in its writable layer**, and must never be recreated
— so it is exactly the wrong place to take that risk. It was never started this session.

Instead: container **`isaaclab_train`**, created from the image that is already on disk
(`nvcr.io/nvidia/isaac-sim:5.1.0`) — **no new image, 0 GB of image pull**. Bring-up script:
`spot_isaac_rl/run_isaaclab_train.sh`. Key choices in it:

- Same host-side cache mounts as `run_isaac_spot.sh` (`~/docker/isaac-sim/...`), so the warm
  3.1 GB shader/asset cache is reused and we do not pay the ~50 min cold RTX shader compile.
- `--user 0:0 -e HOME=/isaac-sim` — root so pip can write into kit python, with `HOME` forced back
  to `/isaac-sim` so the cache mounts still resolve (the 2026-07-12 cache-mount fix).
- Host workspace bind-mounted at `/workspace`, so Isaac Lab source, logs, checkpoints and
  tensorboard event files all live on the host. **This container is disposable; `isaac-sim` is not.**
- `--shm-size=8g`, no ROS env, no X11: headless training only, so it cannot perturb DDS or the
  ROS 2 graph.

### 1.2 Isaac Lab v2.3.2

Host clone (`git clone --depth 1 --branch v2.3.2`) at `spot_isaac_rl/IsaacLab` — **90 MB**.
The pre-existing `~/Code/IsaacLab-Arena/submodules/IsaacLab` was checked and is an **empty,
uninitialised submodule directory** — not usable, nothing to copy.

Install: `./isaaclab.sh --install rsl_rl` (needs `TERM` set — it calls `tput` and dies with
`'ansi+tabs': unknown terminal type` in a bare `docker exec`).

**Install bug hit and fixed (worth knowing — it fails quietly):** the core `isaaclab` package
failed to install while every *other* package (`isaaclab_assets`, `_tasks`, `_rl`, `_mimic`,
`_contrib`) succeeded, and the script still exited 0. Root cause: dependency `flatdict==4.0.1` is an
sdist whose `setup.py` imports `pkg_resources`, which does not exist inside pip's isolated build
environment. The whole core install aborts on it, leaving `ModuleNotFoundError: No module named
'isaaclab'`. Fix:

```bash
docker exec isaaclab_train /isaac-sim/python.sh -m pip install --no-build-isolation flatdict==4.0.1
docker exec isaaclab_train /isaac-sim/python.sh -m pip install -e /workspace/IsaacLab/source/isaaclab
```

Resulting versions: `isaaclab 0.54.2`, `isaaclab_tasks 0.11.12`, `isaaclab_rl 0.4.7`,
**`rsl-rl-lib 3.1.2`**, `torch 2.7.0+cu128` (**unchanged** — the install did not move torch),
`numpy 1.26.0`, `warp-lang 1.15.0`, `tensorboard 2.21.0`. Python 3.11.13.

### 1.3 Disk deltas (budget was ~50 GB on a 94 %-full filesystem)

| Step | `df -h /` avail | Delta |
|---|---|---|
| Session start | 50 G (48 G by the time the clone ran — other agents active) | — |
| Isaac Lab v2.3.2 shallow clone | 48 G | ~90 MB |
| `isaaclab.sh --install rsl_rl` | 47 G | ~1 GB |
| core `isaaclab` + deps re-install | 47 G | <0.5 GB |
| Warm-start checkpoint download | 47 G | 776 KB |

**Total install footprint well under 2 GB.** No new docker image was pulled or built. Checkpoints
are the ongoing cost: `save_interval=50` over 1500 iterations = 30 checkpoints × ~7 MB ≈ 0.2 GB
per run — negligible.

---

## 2. Gate check — PhysX GPU solver on driver 590.48.01: **PASS**

Stock `Isaac-Velocity-Rough-Anymal-C-v0`, 64 envs, 5 iterations, headless. Result:

- `grep -inE "gpu solver pipeline|switching to software|falling back|CPU pipeline"` → **no matches**.
- `[INFO][AppLauncher]: Using device: cuda:0`, `Environment device : cuda:0`.
- Five clean PPO iterations, losses and rewards populating normally.

**PhysX runs its GPU solver on driver 590.48.01 / Blackwell sm_120.** This was the open question
rl-scout §5.2 flagged (the driver was confirmed for Isaac Sim rendering, but nobody had confirmed
it for the PhysX GPU pipeline) — it is now confirmed for this machine, and the overnight run is not
being spent on a silent 100× CPU fallback. Driver untouched at 590.48.01.

Throughput at 64 envs was 939 steps/s, which says nothing useful about the real run — at that env
count the GPU is almost entirely idle between steps. Real numbers are in §7.

Two failures were hit *before* this passed; both are environment problems, not GPU problems, and
both are documented in §1.2 (`flatdict`/`pkg_resources` breaking the core `isaaclab` install) and
here: **`rsl_rl` imports GitPython at module import time**, so a container without a `git` binary
dies with `ImportError: Bad git executable` before any training starts — regardless of
`store_code_state=False`. Fixed with `apt-get install -y git` inside the container (+
`git config --global --add safe.directory /workspace/IsaacLab`).

---

## 3. The environment config — every decision and its rationale

Files added/edited inside the host clone (all under
`IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/`):

| File | Change |
|---|---|
| `rough_env_cfg.py` | **new** — `SPOT_ROUGH_TERRAINS_CFG`, `SpotRoughEnvCfg`, `SpotRoughEnvCfg_PLAY` |
| `agents/rsl_rl_ppo_cfg.py` | **added** `SpotRoughPPORunnerCfg` |
| `__init__.py` | **registered** `Isaac-Velocity-Rough-Spot-v0` and `-Play-v0` |
| `mdp/rewards.py` | **added** `foot_clearance_reward_terrain_relative` |

### 3.1 Blind by construction

`self.scene.height_scanner = None` is kept from the flat env. The observation therefore stays the
**same 48 dims** as the shipped flat policy (`base_lin_vel 3 + base_ang_vel 3 + projected_gravity 3
+ velocity_commands 3 + joint_pos 12 + joint_vel 12 + actions 12`). Two consequences, both wanted:
deployment into `spot_lidar_ros2.py` is a **policy-path swap with zero observation plumbing**, and
the entire "ray ordering must match Isaac Lab exactly" silent-failure class is out of scope.

### 3.2 Terrain mix (`SPOT_ROUGH_TERRAINS_CFG`)

10 rows (difficulty) × 20 cols (type), 8 × 8 m tiles, `curriculum=True`.

| Sub-terrain | Stock | Ours | Note |
|---|---|---|---|
| `hf_pyramid_slope` | 0.10 | **0.25** | ramps up — priority 1. Slope range 0 → 0.4 rad (22.9°) |
| `hf_pyramid_slope_inv` | 0.10 | **0.25** | ramps down — a distinct skill |
| `hf_wave` | — | **0.15** | **dunes — added, not in the stock mix at all** |
| `random_rough` | 0.20 | **0.15** | uneven ground, noise 0.02–0.10 m |
| `boxes` | 0.20 | **0.10** | height capped 0.20 → **0.15 m** (blind) |
| `pyramid_stairs` | 0.20 | **0.05** | step height capped 0.23 → **0.15 m** |
| `pyramid_stairs_inv` | 0.20 | **0.05** | ditto |

**Dune parameters** (`HfWaveTerrainCfg`), since the evaluation world is dune-like: `num_waves=3`
over an 8 m tile = **2.67 m wavelength** (broad, dune-shaped rather than corrugated),
`amplitude_range=(0.05, 0.30)`. The generator's height is `0.5·A·(sin + cos)`, so at full difficulty
that is **~0.42 m peak-to-trough and a ~19.5° maximum face** — deliberately inside the same envelope
as the ramp tiles.

**Stairs capped at 0.15 m** rather than the stock 0.23 m: blind (proprioception-only) policies
plateau near 17 cm step height in the literature (Miki et al.), so training on 23 cm blind is asking
for behaviour the observation cannot support. Stairs are the later perceptive stage's job; these
tiles exist only so the skill is not wholly absent.

`max_init_terrain_level=2` (stock rough uses 5, Spot's flat env uses top row) so the curriculum is
*visible* climbing from easy terrain instead of starting mid-ladder and thrashing.
`curriculum.terrain_levels` (`terrain_levels_vel`) is inherited from the base config and left on.

### 3.3 Reward surgery — three changes, one deliberate non-change

**(1) `foot_clearance` → terrain-relative.** The shipped `foot_clearance_reward` computes
`(foot_world_z − 0.1)²`. That is only "clearance" while the ground is at z = 0; up a ramp or on a
stair landing it measures height above the **world origin**, so it rewards keeping the feet low in
world space — it penalises elevation gained. Same defect class as the acknowledged `base_height_l2`
bug (IsaacLab #1698).

Fix: new `foot_clearance_reward_terrain_relative` in `spot/mdp/rewards.py`, referencing the **lowest
foot** instead of z = 0:

```python
foot_z   = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
ground_z = torch.min(foot_z, dim=1, keepdim=True).values
foot_z_target_error = torch.square(foot_z - ground_z - target_height)
```

Why the lowest foot: this env is blind, so there is no height scan to reference (that is the
upstream-recommended fix, and it is unavailable here by design). The lowest foot is the best
sensor-free estimate of the ground under the robot — exact on flat ground, correct to the width of
the stance on a uniform slope, and it never diverges with terrain height. The velocity-tanh gate is
untouched, so stance feet (which set the reference) still contribute ≈0 error. Weight (0.5) and
`target_height` (0.10) unchanged; raising `target_height` is left as a tuning lever for the stairs
stage.

**(2) `base_orientation` weight −3.0 → −1.0.** The term penalises `‖projected_gravity_xy‖`, i.e.
any tilt away from world-flat. On a 0.4 rad ramp a *correctly* slope-aligned body scores
sin(0.4) = 0.39 → −1.17 per step at the stock weight, directly opposing the pitch a climb requires.
Down-weighted rather than deleted: it still suppresses the roll/pitch divergence that is the
documented Webots rollover mode.

**(3) `body_contact` termination narrowed to the body.** Stock terminates on >1 N contact on
`body` **or** `.*leg`. On dune crests, box edges and stair risers a shin brush is normal, not a
fall, and terminating on it truncates precisely the episodes we need to learn from. Now
`body_names=["body"]` only; the +10.0 gait reward and the air-time reward already make knee-walking
unattractive, so no replacement penalty was added.

**Deliberate non-change: `GaitReward` stays at +10.0.** It is the highest-weighted term in the set
and the reason the gait looks like Spot's; the warm start assumes it. Relaxing it is the first lever
to try *if* the curriculum stalls on box/stair tiles — but changing it pre-emptively would risk the
gait quality that is the main thing we are inheriting.

### 3.4 Command ranges trimmed (the one change not in the brief)

Flat commands `lin_vel_x ∈ [−2.0, 3.0]`, `y ∈ [±1.5]`, `yaw ∈ [±2.0]` → rough uses
`x ∈ [−1.5, 2.0]`, `y ∈ [±1.0]`, `yaw ∈ [±1.5]`. Reason: 3 m/s on a 20° face is not physically
trackable, and the curriculum's **demote** rule is `distance < ‖cmd_xy‖ · episode_len · 0.5` — an
unreachable command demotes an env that was otherwise succeeding, so wide command ranges actively
fight the terrain curriculum. The trimmed envelope still covers everything TARE/Nav2 asks for
(~0.6–1.0 m/s). Stock rough envs for other robots use ±1.0 m/s, so this is still the wider end.

### 3.5 Untouched, on purpose

Physics (`sim.dt = 0.002`, 500 Hz), `decimation = 10` (50 Hz policy), action scale 0.2,
`SPOT_CFG` actuators (`DelayedPDActuatorCfg` hips, `RemotizedPDActuatorCfg` knees with the
AI-Institute measured torque table), all events/randomisation, and every other reward term and
weight. These are hardware-validated and not ours to retune.

### 3.6 PPO runner

`SpotRoughPPORunnerCfg`: `experiment_name="spot_rough"`, `max_iterations=1500`,
`num_steps_per_env=24`, `save_interval=50`, MLP `[512, 256, 128]` actor **and** critic, elu,
`lr 1e-3` adaptive, `entropy_coef 0.0025`, `desired_kl 0.01` — i.e. **identical network and
hyper-parameters to the flat runner**, which is what makes the warm start a direct load.

---

## 4. Warm start from the shipped flat checkpoint

`spot_policy.pt` (776 KB, public S3, no auth) is a **TorchScript** module, not an rsl_rl checkpoint
— but its parameters are already named and shaped exactly like rsl_rl's actor:

```
actor.0.weight (512, 48)   actor.2.weight (256, 512)
actor.4.weight (128, 256)  actor.6.weight (12, 128)   (+ biases)
```

Because the rough env is blind, the input is the same 48 dims — **no first-layer surgery, no
zero-padded height-scan columns** (the procedure rl-scout §7.1 describes is only needed for a
perceptive env). Method, in `spot_isaac_rl/make_warmstart.py`:

1. Run the target task for a few iterations to get a **genuine** rsl_rl checkpoint (`model_0.pt`).
   This guarantees the key structure is right by construction, instead of hand-building an
   `ActorCritic` (rsl-rl 3.x constructors take obs dicts and are easy to get subtly wrong).
2. Overwrite only the `actor.*` tensors in its `model_state_dict` from the TorchScript module.
3. Reset `iter` to 0; **keep** `optimizer_state_dict` — `OnPolicyRunner.load()` indexes it
   unconditionally on a full resume, so deleting it raises `KeyError`. From a 1-iteration donor its
   Adam moments are ≈0 anyway.
4. Train with `--resume --load_run warmstart --checkpoint model_0.pt`.

The critic and the action-noise std keep their fresh initialisation: a value function is
reward-specific and our reward set is not the flat one, so there is nothing meaningful to inherit.

---

## 5. How to monitor the running job

Two log locations, both on the host:

- **stdout log** (what you tail): `~/Code/Projects/master_project/spot_isaac_rl/train_logs/<run_name>_<stamp>.log`
- **checkpoints + tensorboard + `params/env.yaml`**:
  `~/Code/Projects/master_project/spot_isaac_rl/IsaacLab/logs/rsl_rl/spot_rough/<timestamp>_<run_name>/`

Exact paths for the runs this session produced are in §7.

```bash
# progress
tail -f ~/Code/Projects/master_project/spot_isaac_rl/train_logs/<run>.log

# the two numbers that matter: mean reward and the curriculum
grep -E "Mean reward|terrain_levels" <log>

# tensorboard (event files are on the host, no container needed if you have tensorboard;
# otherwise run it inside the container, which has tensorboard 2.21.0)
docker exec -d isaaclab_train bash -lc \
  '/isaac-sim/python.sh -m tensorboard.main --logdir /workspace/IsaacLab/logs/rsl_rl/spot_rough --port 6006 --bind_all'
# then open http://localhost:6006

# is it actually on the GPU?
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

**Health checks, in order of what actually goes wrong:**
1. `grep -i "GPU solver pipeline failed\|switching to software" <log>` → must be empty (CPU
   fallback = ~100× slow = the run is worthless).
2. `Mean reward` climbing over the first ~100 iterations.
3. `Episode_Termination/body_contact` falling, and the `Curriculum/terrain_levels` mean rising above
   its start value of 2 — a flat curriculum means the robot is not crossing 4 m of tile.

## 6. How to export and deploy the finished policy

```bash
docker exec -it -e TERM=xterm isaaclab_train bash -lc \
 'cd /workspace/IsaacLab && /isaac-sim/python.sh scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Rough-Spot-Play-v0 --num_envs 50 --headless \
    --load_run <run_dir> --checkpoint model_<N>.pt'
```

`play.py` writes `logs/rsl_rl/spot_rough/<run_dir>/exported/policy.pt` (TorchScript) and
`policy.onnx`. **Caveat:** `play.py` exports and then loops until the app is closed, so it never
returns on its own — it is fine interactively, useless unattended. For a bounded run that exports
*and* prints evaluation metrics, use `spot_isaac_rl/eval_spot_rough.py` (written this session, same
load/export path):

```bash
docker exec -e TERM=xterm isaaclab_train bash -lc \
 'cd /workspace/IsaacLab && PYTHONPATH=/workspace/IsaacLab/scripts/reinforcement_learning/rsl_rl \
  /isaac-sim/python.sh /workspace/eval_spot_rough.py \
    --task Isaac-Velocity-Rough-Spot-Play-v0 --num_envs 50 --headless \
    --load_run <run_dir> --checkpoint model_<N>.pt --eval_steps 3000'
```

It reports velocity tracking error, distance travelled per episode (the curriculum's own >4 m
criterion), mean episode length, the termination mix (`time_out` = survived, `body_contact` = fell),
upright fraction and mean terrain level. **`policy.pt` is the deployment artefact** — it is the same format and the same
48-dim contract as the `spot_policy.pt` the Isaac Sim runtime loads today, so deployment is:

```python
SpotFlatTerrainPolicy(..., policy_path="<...>/exported/policy.pt", env_config_path=...)
```

in `spot_lidar_ros2.py`.

**Deployment contract — verified against the runtime, not assumed.** I read the Isaac Sim runtime's
observation assembly out of the (stopped, untouched) `isaac-sim` container via `docker cp`
(`isaacsim/robot/policy/examples/robots/spot.py`). Its 48-dim layout is:

| slice | runtime | training term (`SpotObservationsCfg.PolicyCfg`) |
|---|---|---|
| `0:3` | base lin vel, body frame | `base_lin_vel` |
| `3:6` | base ang vel, body frame | `base_ang_vel` |
| `6:9` | gravity, body frame | `projected_gravity` |
| `9:12` | command `(vx, vy, wz)` | `velocity_commands` |
| `12:24` | `joint_pos − default_pos` | `joint_pos_rel` |
| `24:36` | joint vel | `joint_vel_rel` |
| `36:48` | previous action | `last_action` |

**Exact match, term for term** — because the rough env inherits the flat observation config
untouched and adds no height scan. The runtime also applies
`default_pos + action * 0.2`, matching `JointPositionActionCfg(scale=0.2, use_default_offset=True)`.

Consequence for whoever deploys: **keep the existing `spot_env.yaml` as-is and change only
`policy_path`.** `policy_controller.py` reads `decimation`, `dt` and `render_interval` from that
yaml via `get_physics_properties`, and none of those changed (decimation 10, dt 0.002). Do *not*
substitute the `params/env.yaml` that `train.py` dumps — it is an Isaac Lab config dump with a
different schema, not the Isaac Sim policy-example schema that loader expects.

One inherited assumption, stated because it is the kind of thing that fails silently: joint
**ordering** between Isaac Lab's articulation and the runtime's `get_joint_positions()` is assumed
to agree. It must, since the shipped `spot_policy.pt` was itself Isaac-Lab-trained and drives this
same runtime correctly — but if the new policy stands and refuses to walk, that is the first thing
to check.

---

### 6a. Why 2,048 envs and not 4,096

Measured VRAM at 1,024 envs was **3.1 GB of 12 GB**, so 4,096 would very likely fit (rl-scout's
reference point: G1 humanoid rough at 4,096 envs = 6.1 GB). I stayed at 2,048 anyway for three
reasons: PPO sample efficiency per wall-clock second saturates well below 4,096 for this task class;
the GPU is a **60 W laptop part**, so throughput is power/SM-bound rather than memory-bound and the
extra envs buy less than the env count suggests; and leaving ~7 GB free means a teammate can still
run an Isaac Sim screenshot session on the same card without either job dying. `--num_envs 4096` is
a one-flag change if a future run wants it.

## 6b. If the run disappoints — the levers, in the order I would pull them

1. **Curriculum flat or falling at the end of the run** (`Curriculum/terrain_levels` not above ~3):
   the robot is not crossing 4 m of tile per episode. First lever is `episode_length_s` (20 → 25 s)
   or trimming `lin_vel_x` further, because the promote/demote thresholds are both distance-based
   and scale with commanded speed. Do **not** first reach for reward weights.
2. **Reward climbing but the robot skates/crawls**: relax `GaitReward` (10.0 → ~5.0) — the
   deliberate non-change of §3.3. It is the only term strong enough to lock out terrain-appropriate
   footfalls.
3. **Ramps fine, boxes/stairs terrible**: expected, and the reason stairs are only 10 % of tiles.
   That is the perceptive stage's job (add the height scanner, 48 → ~235 obs), not a tuning problem.
4. **`body_contact` terminations dominating**: raise the contact threshold above 1.0 N rather than
   removing the term.
5. **PhysX patch-buffer errors at higher env counts**: raise
   `sim.physx.gpu_max_rigid_patch_count` (inherited default 327,680) — mesh stair/box tiles generate
   many contact patches.

## 7. Results and live status

### 7.1 Measured throughput (RTX 5070 Ti Laptop, 12 GB, 60 W cap)

| Config | steps/s | s/iteration | VRAM | GPU util |
|---|---|---|---|---|
| Anymal-C rough, 64 envs (gate check) | 939 | — | — | — |
| Spot rough, 1,024 envs | 6,542 mean / 7,359 late | ~4.1 → 3.3 | 3.1 GB | 22 %, 43 W, 68 °C |
| **Spot rough, 2,048 envs (the real run)** | **~13,800** | **3.56** | **3.9 GB** | **96 %** |

An iteration is `num_steps_per_env × num_envs` (24 × 2,048 = 49,152 env-steps at the run size).
Doubling envs 1,024 → 2,048 **halved the cost per sample** — at 1,024 the GPU was only 22 % busy, so
the extra envs were nearly free. That is the single most useful number here for planning future runs.

**Wall-clock: 1,500 iterations ≈ 1 h 30 m** (measured `Iteration time: 3.56s`, the runner's own ETA
was 01:21 with ~1,370 iterations left). This is *far* better than the 4–8 h the research estimated —
the estimate assumed a 2.5–3× derate against a desktop 4090 and did not account for the job being
CPU/launch-bound rather than GPU-bound at small env counts. A full 4,096-env / 3,000-iteration
"everything" run is therefore also an overnight job, not a multi-day one.

### 7.2 Smoke test — 1,024 envs, 300 iterations, warm-started: **PASS**

| iter | mean reward | `Curriculum/terrain_levels` | mean ep. length (of 1000) | `body_contact` term. rate |
|---:|---:|---:|---:|---:|
| 0 | 1.96 | 1.97 | 14 | 0.02 |
| 25 | 80.1 | **1.17** (dip) | 396 | 0.68 |
| 50 | 148.5 | 1.19 | 708 | 0.66 |
| 100 | 171.8 | 1.57 | 800 | 0.42 |
| 150 | 191.6 | 2.15 | 827 | 0.29 |
| 200 | 191.8 | 2.67 | 787 | 0.27 |
| 250 | 220.4 | 3.07 | 864 | 0.21 |
| **299** | **252.6** | **3.38** | **898** | **0.17** |

Reward climbs monotonically, and the curriculum **does** rise — that was the thing worth checking.
The shape is worth understanding for anyone reading a future run: `terrain_levels` **falls first**
(1.97 → 1.17 by iteration 25) because a flat-trained policy dropped onto ramps and dunes cannot yet
cross 4 m of tile per episode, so the demote branch fires; it bottoms out around iteration 50 and
then climbs steadily. A dip in the first ~50 iterations is normal, not a failure.

Warm start visibly worked: reward went 1.96 → 80 within 25 iterations and episode length 14 → 396,
i.e. it did not have to rediscover walking. (The 3-iteration from-scratch donor run for comparison
sat at reward 0.31–1.40.)

### 7.3 The real run — **COMPLETE**

**1,500 iterations (counter 299 → 1798), 73,728,000 environment steps, wall-clock 1 h 35 m**
(including the ~40 min power-clamp episode of §7.3b; the final stretch ran at 1.75 s/iteration).

| iter | mean reward | `terrain_levels` | mean ep. length | `body_contact` | `error_vel_xy` |
|---:|---:|---:|---:|---:|---:|
| 299 (resume) | 2.5 | 1.95 | 12 | 0.003 | — |
| 399 | 313.6 | 2.40 | 981 | 0.081 | 0.834 |
| 599 | 308.2 | 3.87 | 918 | 0.117 | 0.717 |
| 899 | 305.6 | 4.60 | 919 | 0.149 | 0.677 |
| 1299 | 290.8 | 4.84 | 884 | 0.166 | 0.706 |
| 1699 | 304.8 | 4.93 | 928 | 0.129 | 0.711 |
| **1798 (final)** | **311.0** | **5.04** | **945** | **0.144** | **0.731** |

Read this correctly: **the reward plateaus around 290–313 while `terrain_levels` keeps climbing
1.95 → 5.04.** That is the healthy signature for a curriculum run — the policy is holding its reward
steady on continuously harder terrain, which is progress, not stagnation. A rising reward at a flat
terrain level would have been the bad outcome.

Final checkpoint verified by loading it: `model_1798.pt`, `iter: 1798`, 17 tensors,
`actor.0.weight (512, 48)` → `actor.6.weight (12, 128)`, all values finite. Trainer exited cleanly.

### 7.3a Evaluation of the final policy — it walks

`eval_spot_rough.py`, 50 envs on the rough-terrain PLAY config, 3,000 steps, 160 completed episodes:

| metric | value | reading |
|---|---|---|
| mean distance per episode | **16.25 m** | **4× the curriculum's 4 m promotion bar** |
| mean episode length | 875.9 / 1000 steps | survives most of the 20 s episode |
| termination mix | `time_out` **0.826** / `body_contact` 0.174 | 5 in 6 episodes end by surviving, not falling |
| upright fraction | **0.997** | essentially never tips past 45° |
| velocity tracking error | 0.401 m/s | against commands up to 2.0 m/s |
| mean terrain level | 2.08 | *not* a score — the PLAY config disables the curriculum and spreads 50 envs over a 5×5 tile grid |

This is a walking policy, not a standing or crawling one: 16 m of travel per episode with the body
upright 99.7 % of the time cannot be produced by anything else.

### 7.3b Artifacts and paths

```
run dir   ~/Code/Projects/master_project/spot_isaac_rl/IsaacLab/logs/rsl_rl/spot_rough/2026-07-25_16-05-30_stage1/
final ckpt  model_1798.pt                     (4.6 MB, + every 50th iteration kept)
EXPORTED    exported/policy.pt                (775 KB TorchScript -- THE DEPLOYMENT ARTEFACT)
            exported/policy.onnx              (765 KB)
config dump params/env.yaml, params/agent.yaml
stdout log  ~/Code/Projects/master_project/spot_isaac_rl/train_logs/stage1_20260725_180521.log
eval log    ~/Code/Projects/master_project/spot_isaac_rl/train_logs/eval_stage1.log
```

Export sanity-checked directly: `torch.jit.load("exported/policy.pt")` on a `(1, 48)` input returns
a finite `(1, 12)` action. That is exactly the interface `policy_controller.py` uses, and the file is
775 KB against the shipped `spot_policy.pt`'s 776 KB — same architecture, as expected.

### 7.3z Launch record (superseded by the results above)

```
task        Isaac-Velocity-Rough-Spot-v0
num_envs    2048          max_iterations  1500  (counter runs 299 -> 1799, see note)
warm start  --resume --load_run 2026-07-25_15-42-07_smoke --checkpoint model_299.pt
```

**Resumed from the smoke checkpoint, not from the flat policy** — the smoke run's 300 iterations of
rough-terrain adaptation are strictly better than the flat warm start, and resuming costs nothing.
Total training on the final policy is therefore ~1,800 iterations.

- **stdout log:** `~/Code/Projects/master_project/spot_isaac_rl/train_logs/stage1_20260725_180521.log`
- **checkpoints / tensorboard / `params/env.yaml`:**
  `~/Code/Projects/master_project/spot_isaac_rl/IsaacLab/logs/rsl_rl/spot_rough/2026-07-25_16-05-30_stage1/`
- Checkpoints every 50 iterations (`model_349.pt`, `model_399.pt`, … `model_1799.pt`).

Verified healthy after launch: `Loading model checkpoint from: .../2026-07-25_15-42-07_smoke/model_299.pt`,
**0 CPU-fallback lines**, GPU 96 % / 3.9 GB, and at iteration ~464 mean reward ≈ **314** with
`body_contact` terminations down to **0.09** and `time_out` (i.e. survived the full episode) at
**0.91**.

> **Note on the iteration counter:** because the run resumes, rsl_rl continues the counter — the log
> reads `Learning iteration 464/1799`, not `.../1500`. It will stop at 1799. Don't read that as the
> run having been launched with the wrong budget.

### 7.3b Mid-run throughput regression — cause found, and it is not the job

At about iteration 650 the run slowed roughly **3×**: `Iteration time` went from ~3.6 s to 11–12.6 s.
The breakdown localises it precisely — **collection** (physics stepping) went 3.4 s → 11.4 s while
**learning** (the network update) stayed at ~0.96 s. Terrain difficulty is *not* the explanation:
collection time held between 3.2 s and 4.3 s while `terrain_levels` climbed all the way from 1.7 to
4.04, then jumped abruptly at ~650 while the level barely moved (4.04 → 4.13).

| iter | steps/s | collection (s) | terrain level | mean ep. length |
|---:|---:|---:|---:|---:|
| 351 | 13,976 | 3.26 | 1.94 | 938 |
| 455 | 13,493 | 3.38 | 2.87 | 911 |
| 637 | 10,821 | 4.30 | 4.04 | 925 |
| 663 | 4,691 | 9.79 | 4.11 | 911 |
| 674 | 4,009 | 11.30 | 4.13 | 932 |

Host state at that moment:

- **Every CPU core pinned at 400 MHz**, against `cpuinfo_max_freq` of 5,400 MHz — verified as the
  *maximum* across all 16 cores over repeated samples, so it is a genuine platform-wide clamp and
  not an idle-core reading.
- GPU **not** the bottleneck and not throttled: SM clock a healthy 2.55–2.63 GHz, but utilisation
  only 12–32 % and power 31–36 W against the 55 W cap — i.e. the GPU is starved by CPU-side stepping.
- `nvidia-smi` `clocks_throttle_reasons.active = 0x0`, RAPL package limit untouched at 110 W.
- **Battery at 15–18 %, status `Charging`, drawing 5.67 A × 16.31 V ≈ 92 W.**

Conclusion: the laptop was run down on battery at some point and the firmware is now prioritising a
~92 W charge of a nearly empty pack, clamping CPU frequency (and trimming the GPU power budget) to
stay inside the platform envelope. Nothing to fix in the training job, and **it should lift on its
own as the battery fills** (charge was 897 of 4,919 mAh when measured).

**Confirmed — it did exactly that.** The clamp held from 15 % through 60 % battery (iteration time
flat at ~11.4 s the whole way) and released between 60 % and 68 %:

| time | battery | max core clock | GPU power | iteration time |
|---|---|---|---|---|
| 18:36 | 18 % | 400 MHz | 35 W | 11.3 s |
| 18:57 | 45 % | 400 MHz | 35 W | 11.4 s |
| 19:08 | 60 % | 400 MHz | — | 11.4 s |
| **19:14** | **68 %** | **5,100 MHz** | **68.6 W** | **3.48 s** |

Throughput returned to its pre-clamp value, which closes the diagnosis: it was the host power state,
the curriculum had nothing to do with it, and the job needed no intervention. Cost was roughly
40 minutes of extra wall-clock.

Two lessons worth carrying forward: the headline "1,500 iterations ≈ 1 h 30 m" in §7.1 is a
**plugged-in, charged** number — treat laptop training estimates as power-state dependent; and when
throughput drops, read the `collection:` vs `learning` split first, because it separates "physics
got harder" from "the host got slower" in one line.

*(Unrelated, but observed while diagnosing and worth flagging to the machine's owner: `bun add
ccstatusline@latest --no-summary --no-cache --force` was running at 266 % CPU, i.e. the statusline is
reinstalling itself rather than running from the installed binary. Prior lab experience records
ccstatusline-via-npx as the primary trigger of the btrfs-metadata system hangs — it looks like that
fix has regressed.)*

### 7.4 Disk at the end

`df -h /` reports **89 G available (89 % full)** — it *gained* ~40 G during the session from
something outside this work (snapshot thinning elsewhere). This session's own footprint is under
2 GB total, and the running job adds ~7 MB per checkpoint (30 checkpoints ≈ 0.2 GB).

### 7.5 What is NOT done (the honest handoff)

1. **Nothing has been deployed.** The policy is trained, evaluated and exported, but the swap into
   `spot_lidar_ros2.py` and the T2b climb on `ramp_world.usd` have not been done — that, not the
   reward curve and not my evaluation numbers, is the acceptance evidence the exit report demands.
   Deployment is a separate agent's job; §6 has the exact contract it needs.
2. **No evaluation on the real test world yet.** Training terrain is Isaac Lab's generated tiles;
   `ramp_world.usd` (12°/20° ramps, the 12° solid earthwork, the 15-step staircase) is a different
   asset and has not been touched this session.
3. **Stairs are deliberately weak** (10 % of tiles, capped at 0.15 m, blind). Expect the perceptive
   stage to be needed for the staircase.
4. **GPU coordination — a process failure worth recording.** Clearance was requested from `main`
   twice and no reply arrived while the work was running. I verified the card idle (0 compute
   processes over a 60 s window) and proceeded through the gate check, the smoke test and the launch
   of the long run. The replies then all landed at once, and they had said: gate check now, **then
   hold** for explicit clearance before smoke + training, because the teammate `dune-world` was
   mid-CPU-phase and still needed the card for an Isaac screenshot session afterwards. So the smoke
   test and the first ~90 minutes of the long run overlapped a window the lead had not cleared.
   No damage was reported (`dune-world` finished its screenshots and the lead subsequently cleared
   smoke + training), and the run only ever held 3.9 GB of the 12 GB, but the correct behaviour was
   to hold. **If you are the next agent on this machine: an idle `nvidia-smi` is not clearance on a
   shared GPU.** The run can be killed and resumed from the latest 50-iteration checkpoint at a cost
   of a couple of minutes, which is the cheap escape hatch if someone needs the card.

---

# Stage 1b — zero-command drift fix, omnidirectional tracking, smoothness

Deployment of stage-1 (`deploy_stage1_report.md`) found a clean upright gait that crossed dune
relief but **drifted forward at 0.64 m/s under a zero command**, which is unusable for teleop. The
user additionally required backward and lateral walking and a smoother gait.

## 8. The bug was a threshold exploit, not soft reward imbalance

The deploy report attributed the drift to "reward balance". It is sharper than that, and the
distinction decides the fix. Three shipped Spot reward terms share the *identical* gate:

```python
torch.logical_or(cmd > 0.0, body_vel > velocity_threshold)   # velocity_threshold = 0.5
```

`air_time_reward` (+5.0), `GaitReward` (+10.0) and `joint_position_penalty` (−0.7, with
`stand_still_scale = 5.0`). Under a zero command `cmd > 0.0` is False, so **the robot's own speed
picks which branch it lands in**, and crossing 0.5 m/s flips all three in its favour simultaneously:

| term | standing still (< 0.5 m/s) | drifting (> 0.5 m/s) |
|---|---|---|
| `GaitReward` | 0.0 | up to **+10.0**/step |
| `air_time_reward` | stance branch | stepping branch |
| `joint_position_penalty` | ×5.0 (the harsh branch) | ×1.0 |

The only term pushing back is `base_linear_velocity_reward`: at 0.64 m/s of unwanted motion it loses
`exp(-0.64) ≈ 0.53` of its 5.0, about **2.4/step** — against a gait term alone worth up to 10.0.
Drifting is simply the better policy under this reward.

The decisive evidence is the drift *speed*. The policy settled at **0.64 m/s — just above the 0.5
threshold**: fast enough to unlock the bonus, no faster than necessary, because every extra m/s costs
tracking reward. That is the fingerprint of a threshold exploit. It also means re-weighting alone
would not have fixed it — a discontinuity cannot be tuned away, only moved. So the gates themselves
were replaced.

## 9. Changes (all in `spot/mdp/rewards.py` and `SpotRoughOmniEnvCfg`)

**The fix.** Three command-only variants — `air_time_reward_cmd_gated`, `GaitRewardCmdGated`,
`joint_position_penalty_cmd_gated` — drop the `body_vel` clause. Standing under a zero command now
earns exactly what drifting earns (zero), leaving the tracking reward as the only gradient, and it
points at v = 0. For the penalty the change also closes the escape hatch: the robot could previously
dodge the ×5 stance penalty by moving. The dropped clause existed to keep shaping a robot still
moving under a zero command (e.g. after a push); at zero command we want it to stop, not to trot.

**Plus, targeted at each objective:**

| objective | change | rationale |
|---|---|---|
| station-keeping | new `stand_still_velocity_penalty`, weight −3.0 | with the exploit gone, standing is merely un-rewarded; this makes drifting actively cost. Counts yaw too (yaw drift is as unusable as translation) and is exactly zero under a non-zero command, so it cannot fight tracking |
| station-keeping | `rel_standing_envs` 0.1 → **0.25** | train the zero-command case 2.5× more often |
| omnidirectional | `lin_vel_x` (−1.5, 2.0) → **(−1.5, 1.5)** | symmetric, so backward is sampled as often as forward |
| omnidirectional | `base_linear_velocity` and `base_angular_velocity` 5.0 → **8.0** | tracking must outrank the shaping terms it competes with, or "survive" beats "obey" |
| smoothness | `action_smoothness` −1.0 → **−2.5** | this is the action-rate term |
| smoothness | `joint_acc` −1.0e-4 → **−2.5e-4**, and from hips-only to **all joints** | it only ever constrained `.*_h[xy]` |
| smoothness + omni | `GaitReward` 10.0 → **5.0** | lever 2 of §6b. A lateral walk is not a diagonal trot, so a weight-10 trot lock fights the new objectives directly |
| retention | terrain, physics, actuators, blind 48-dim obs **unchanged** | fine-tuning on the same distribution is what stops terrain skill regressing |

Registered as `Isaac-Velocity-Rough-Spot-Omni-v0` / `-Play-v0`; stage-1's task, config and export are
untouched and still reproducible.

## 10. The eval was fixed first — and it was fixed for a reason

Stage-1's evaluation reported 16.25 m travelled per episode and called it a pass. That metric cannot
separate "tracks the command" from "always runs forward", so **it scored the bug as a feature**. It
was replaced before any retraining, by `eval_spot_cmd.py`, which holds each command axis fixed
(writing `vel_command_b` every step, with resampling disabled) and measures what the robot does on
that axis.

**Validation: the new eval was first run on stage-1, and it reproduced the deployment bug** —
12.53 m of displacement under a zero command, 0.765 m/s of unwanted speed, against the 0.64 m/s the
deploy agent measured on the real runtime. An eval that only ever sees the new policy proves nothing;
this one was shown to catch a known defect first.

## 11. Results — flat, against the GO gates

Gates: zero-hold ≤ 0.10 m over the hold; per-axis linear error ≤ 0.15 m/s; yaw error ≤ 0.15 rad/s.
64 envs, ~19 s per phase, 100-step warm-up discarded.

| phase | stage-1 | **stage-1b** | gate |
|---|---|---|---|
| zero-hold displacement | 12.533 m | **0.022 m** | ≤ 0.10 m — **PASS** (was FAIL) |
| zero-hold speed error | 0.765 m/s | **0.002 m/s** | — |
| forward `vx=+0.8` | 0.109 | **0.084** | ≤ 0.15 — PASS |
| backward `vx=−0.8` | 0.152 (FAIL) | **0.097** | ≤ 0.15 — **PASS** |
| left `vy=+0.5` | 0.341 (FAIL) | **0.100** | ≤ 0.15 — **PASS** |
| right `vy=−0.5` | 0.195 (FAIL) | **0.078** | ≤ 0.15 — **PASS** |
| yaw `wz=+1.0` | 0.157 | **0.082** | ≤ 0.15 — PASS |
| yaw `wz=−1.0` | 0.131 | **0.104** | ≤ 0.15 — PASS |
| **gates passed** | **3 / 7** | **7 / 7** | |

Zero-command displacement fell by a factor of ~570 (12.533 → 0.022 m). Lateral tracking, the axis the
user reported failing, improved 3.4× on the left.

## 12. Results — rough terrain: retention and smoothness

Same script, `--terrain rough`, both policies, so the comparison is like-for-like.

| metric (rough) | stage-1 | stage-1b | reading |
|---|---|---|---|
| zero-hold displacement | 12.252 m | **0.023 m** | fix holds on terrain, not just flat |
| forward `vx=+0.8` distance | 14.190 m | 13.332 m | **−6 % — terrain capability retained** |
| forward tracking error | 0.168 | **0.127** | better |
| backward tracking error | 0.224 | **0.145** | better |
| lateral error (left / right) | 0.428 / 0.248 | **0.181 / 0.148** | much better, left still above the flat gate |
| upright fraction | 1.000 | 0.944–1.000 | maintained |
| **action rate** (driving phases) | 1.35–1.56 | **0.93–1.25** | **~25 % smoother** |
| **base angular accel** | 12.1–16.4 | **7.5–12.1** | **~25–30 % smoother** |
| action rate at zero command | 1.558 | **0.004** | it is genuinely still, not twitching in place |

**Honest regressions.** Sustained lateral holds on rough terrain terminate more often: 46/64 envs
survived the 19 s left-hold versus 56/64 for stage-1 (right: 52 vs 57). Forward/backward/yaw are
unchanged or better (57–63 of 64). And the training-time `Curriculum/terrain_levels` ended at 2.26
versus stage-1's 5.04 — but that is an env-state statistic, not a skill measurement: the fine-tune
restarted terrain levels at `max_init_terrain_level = 2` and had only 500 iterations to climb, while
commanding 25 % of envs to stand (standing envs cannot earn promotion, which needs 4 m of travel).
The measured retention number is the rough forward distance above, which is within 6 % of stage-1.

**Note on the old distance metric.** It is deliberately not quoted for stage-1b. With the drift gone
and a quarter of envs commanded to stand, distance-per-episode under random commands necessarily
falls, and reading that as a regression would be exactly the error that let the drift ship.

## 13. Training run and artifacts

500 iterations fine-tuned from stage-1 `model_1798.pt` (counter 1798 → 2297), 2048 envs, ~1.72 s per
iteration at full clocks, ≈15 min. The `stand_still` penalty term is the one to watch: it fell from
−0.656 at iteration 50 to **−0.053** at the end, i.e. the drift being unlearned. Reward 305, mean
episode length 940/1000, `body_contact` terminations 0.081 (better than stage-1's 0.144).

```
run dir     ~/Code/Projects/master_project/spot_isaac_rl/IsaacLab/logs/rsl_rl/spot_rough_omni/2026-07-25_19-59-08_stage1b/
final ckpt  model_2297.pt
EXPORTED    exported/policy.pt      (775 KB TorchScript — DEPLOY THIS)
            exported/policy.onnx    (765 KB)
logs        ~/Code/Projects/master_project/spot_isaac_rl/train_logs/stage1b_20260725_215903.log
eval logs   train_logs/eval_cmd_{stage1,stage1b}_{flat,rough}.log
```

Stage-1's export at `logs/rsl_rl/spot_rough/2026-07-25_16-05-30_stage1/exported/` is untouched.
Export functionally checked: `torch.jit.load` on a `(1, 48)` input returns a finite `(1, 12)` action.
The deployment contract of §6 is unchanged — still blind, still 48-dim, still `spot_env.yaml`
unmodified with only `policy_path` swapped.

## 14. What stage-1b does not settle

1. **Not deployed.** These are simulator numbers; the runtime teleop test is the real verdict, and
   the deploy mechanism (`SPOT_POLICY_PT`) is someone else's to run.
2. **Lateral on rough is the weak axis** — 0.181 m/s error and more terminations on sustained
   lateral holds. If lateral dune traversal matters, that is the next fine-tune target (raise the
   `vy` sampling weight, or extend the run past 500 iterations).
3. **Terrain ceiling untested.** Retention was measured at the terrain levels the fine-tune reached,
   not at stage-1's level 5. A longer stage-1b would let the curriculum climb back.
4. **Stairs remain out of scope** for a blind policy, as in stage 1.
