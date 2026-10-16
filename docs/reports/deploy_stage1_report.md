# Stage-1 rough-terrain policy — deployment into Isaac Sim + dune world

**Date:** 2026-07-25 · **Agent:** deployer · **Container:** `isaac-sim` (never `rm`'d or recreated)

## Verdict

**The deployment plumbing works; the stage-1 policy does not.** The policy swap mechanism is
in place and verified, the dune world loads, and the robot walks with a clean upright gait — but
the stage-1 policy **has a large uncommanded forward bias**: at a zero velocity command it walks
away at **0.64 m/s** and does not stop. In the 24×24 m dune arena it runs to the boundary curb in
~20 s, jams against it, and from there has no usable steering or stopping authority.

It is **not usable for teleop evaluation as-is**. The GUI session that is currently up has been
reverted to the **stock** flat policy, which stands and drives correctly on the dune world, so the
user has a working session to drive right now.

Isolation is conclusive: stock and stage-1 were run back to back in the **same container, same
world, same loader, same command plumbing**. Stock holds station; stage-1 does not. Nothing about
the harness, the dune world, or the `/cmd_vel` path is implicated.

---

## 1. Measurements

### 1.1 Zero-command stand test (40 s, no `/cmd_vel` publisher at all)

| | stock policy | stage-1 policy |
|---|---|---|
| planar displacement | **0.08 m** | **12.63 m** |
| end position | (0.27, 0.15) | (12.36, 4.03) — against the boundary curb |
| body z (min/mean/max) | 0.466 / 0.470 / 0.480 | 0.445 / 0.493 / 0.573 |
| \|roll\| max / \|pitch\| max | 0.5° / 1.3° | 14.3° / 9.7° |

Reproduced twice for stage-1, both times ending at the same curb position (12.36, 4.03). Verified
with `ros2 topic info /cmd_vel -v`: **Publisher count 0** — nothing was commanding the robot.

### 1.2 Scripted drive sequence (identical phases, both policies)

Forward/yaw response, measured along the body heading:

| phase | command | stock | stage-1 |
|---|---|---|---|
| A | zero | 0.04 m (still) | **5.10 m @ 0.64 m/s** |
| B | vx 0.3 | 0.46 m @ 0.06 m/s | 5.56 m @ 0.70 m/s |
| C | vx 0.5 | **4.06 m @ 0.41 m/s** | 0.63 m — jammed at the curb |
| D | zero | 0.18 m | 0.63 m — jammed |
| E | wz +0.5 | **+23.3 °/s (= +0.41 rad/s)** | +0.2 °/s — no authority, jammed |
| F | zero | 0.04 m (still) | 0.02 m — jammed |

Stage-1 phases C–F are not a measurement of command tracking: by then the robot had already run
itself into the arena rim and was pinned there, so those numbers say nothing except that it was
stuck. The only clean stage-1 readings are A and B, and they show the command barely matters —
0.64 m/s at zero command vs 0.70 m/s at a 0.3 m/s command.

**Incidental finding, useful for teleop:** the stock policy has a low-speed deadband. A 0.3 m/s
command produces only 0.06 m/s; 0.5 m/s produces 0.41 m/s. Drive it at **≥0.5 m/s**.

**Gotcha that invalidated a first attempt at this test:** the sim's OmniGraph Twist node **latches
the last received message**. Ceasing to publish is *not* a stop — you must publish an explicit
zero Twist. `teleop_twist_keyboard` does send zeros on its stop keys, so it is fine.

### 1.3 What stage-1 does well

It is a real walking policy, not a collapsing one: upright throughout (\|roll\| ≤ 14°,
\|pitch\| ≤ 10°), body height stable at 0.45–0.57 m, and the z variation over the traverse shows
it crossing dune relief rather than skating on flat ground. The defect is command tracking, not
locomotion.

---

## 2. Probable cause (for the trainer — not fixed here)

The training run's own numbers already contained the warning. `rough_env_training_report.md` §7.3
records `error_vel_xy` plateauing at **0.71–0.73** through the whole run, and §7.3a reports a
0.401 m/s velocity tracking error at evaluation. The eval's headline metric — 16.25 m travelled per
episode — cannot distinguish "tracks the commanded velocity" from "always runs forward", and a
policy with this defect scores *well* on distance-travelled.

Ruled out by inspection:

- **Observation contract** — verified 48-dim, term for term, and the same policy file drives the
  same runtime that the stock policy drives. A mismatch here produces collapse or garbage, not a
  clean gait.
- **Joint ordering** — a mismatch produces thrashing; this gait is clean and stable.
- **`rel_standing_envs`** — `SpotRoughEnvCfg` inherits `SpotFlatEnvCfg`, which sets
  `rel_standing_envs=0.1`, so 10 % of envs *were* commanded to stand. Standing was trained; it just
  was not learned strongly enough to beat the terms rewarding forward progress.
- **decimation / dt** — logged at load time as `decimation=10, dt=0.002`, unchanged.

The likely mechanism is reward balance: `GaitReward` at +10.0 (deliberately unchanged, §3.3 of the
training report) plus a distance-based curriculum that demotes envs which do not travel, against a
zero-command tracking reward that only reaches `exp(-0.41/0.25) ≈ 0.19` of penalty at 0.64 m/s of
unwanted motion. The trainer's own lever list (§6b item 2) already names relaxing `GaitReward` as
the first thing to try. Adding an explicit zero-command / standing-still reward term, raising
`rel_standing_envs`, or up-weighting `track_lin_vel_xy_exp` are the obvious candidates.

---

## 3. What was changed

### 3.1 `spot_lidar_ros2.py` — two edits, both env-var gated

Host file (`/home/nggyu69/Code/Projects/master_project/spot_isaac/spot_lidar_ros2.py`) and the
in-container copy were byte-identical before the change (md5 `06224244fc5d2861bd7e9126af2dcdcd`),
so the host copy was edited and pushed in with `docker cp`. Both were verified with `py_compile`,
the in-container one using the sim's own `/isaac-sim/python.sh`.

**Edit 1 — the policy swap (`SPOT_POLICY_PT`).** Placed immediately after the
`SpotFlatTerrainPolicy` constructor:

```python
policy_pt = os.environ.get("SPOT_POLICY_PT", "").strip()
if policy_pt:
    import torch
    print(f"[dbg] SPOT_POLICY_PT set -> loading override policy {policy_pt}", flush=True)
    self._spot.policy = torch.jit.load(policy_pt)
    print(f"[dbg] override policy loaded OK (decimation={self._spot._decimation}, "
          f"dt={self._spot._dt}, action_scale={self._spot._action_scale})", flush=True)
else:
    print("[dbg] SPOT_POLICY_PT unset -> stock flat-terrain policy", flush=True)
```

**Note on the contract:** the training report §6 suggests
`SpotFlatTerrainPolicy(..., policy_path=..., env_config_path=...)`. **That constructor signature
does not exist in this Isaac Sim build** — `SpotFlatTerrainPolicy.__init__` takes only
`prim_path, root_path, name, usd_path, position, orientation` and calls `load_policy()` internally
with hardcoded asset-root paths. Replacing `self._spot.policy` after construction is the narrower
equivalent: it swaps *only* the network and never re-parses any env yaml, so `decimation`, `dt`,
`render_interval`, gains and limits keep exactly the values the stock `spot_env.yaml` supplied.
This satisfies the "keep `spot_env.yaml` unchanged" requirement more strictly than `load_policy()`
would. Confirmed at runtime: `decimation=10, dt=0.002, action_scale=0.2`.

**Edit 2 — GUI camera.** The camera was hardcoded to `eye=[7,-7,12] target=[7,-7,0]`, which is
`ramp_world`'s RampC. In the dune world that framed empty terrain with the robot off-screen. It now
targets the resolved spawn, with `SPOT_CAM_EYE="x,y,z"` to override the viewpoint.

### 3.2 Files and checksums

| File | md5 |
|---|---|
| `/home/nggyu69/Code/Projects/master_project/spot_isaac/spot_lidar_ros2.py` (patched) | `882af5d47017e8188a855677860a2a60` |
| `isaac-sim:/isaac-sim/spot_lidar_ros2.py` (patched) | `882af5d47017e8188a855677860a2a60` |
| original, both sides, before the edit | `06224244fc5d2861bd7e9126af2dcdcd` |
| `isaac-sim:/isaac-sim/spot_rough_stage1_policy.pt` | `c1f25f343728518409ec8194a6563801` |
| `isaac-sim:/isaac-sim/dune_world.usd` | `e33625639940e2141a7d931e360e3733` |

Both container copies were md5-verified against their host sources after `docker cp`.

Backups and the test harness live in
`/home/nggyu69/handoff/spot/research/terrain_locomotion_2026-07-24/deploy_backups/`:
`spot_lidar_ros2.py.container-orig-20260725_200819` (pre-edit, pulled out of the container),
`spot_lidar_ros2.py.patched-final-20260725_202400`, plus `odom_probe.py` and `drive_test.py`.

Screenshot of the live session: `deploy_gui_stock_dune.png` (Spot standing on the spawn plaza,
dunes behind).

### 3.3 Rollback

**Unset `SPOT_POLICY_PT`** — that is the whole rollback, and it is what the running session already
does. To also revert the file itself:

```bash
docker cp ~/handoff/spot/research/terrain_locomotion_2026-07-24/deploy_backups/spot_lidar_ros2.py.container-orig-20260725_200819 \
  isaac-sim:/isaac-sim/spot_lidar_ros2.py
```

---

## 4. Current state and how to drive it

The sim is **running now** with the GUI on `DISPLAY=:1`, dune world, **stock** policy, camera framed
on the spawn. Spot is standing on the flat spawn plaza, holding position to within 0.04 m over 40 s
(and bit-identical odom over an 8 s window — it is genuinely motionless, not stale data; `/clock`
was confirmed advancing).

Responsiveness confirmed at handover: zero command → 0.00 m over 3 s; `vx=0.6` → 1.35 m over 6 s;
back to zero → stops within 0.20 m. Final resting position (1.83, 0.12), still on the flat plaza.

Teleop from `spot_container`:

```bash
docker exec -it spot_container bash -lc '
  source /opt/ros/humble/setup.bash
  export ROS_DOMAIN_ID=0 FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml
  ros2 run teleop_twist_keyboard teleop_twist_keyboard'
```

Suggested speeds: **linear 0.5–0.8 m/s** (below ~0.4 the stock policy barely moves), **angular
0.5 rad/s**. In `teleop_twist_keyboard`, `q`/`z` adjust both scales, `w`/`s` drive forward/back,
`a`/`d` yaw, and any other key sends a stop.

To relaunch the session (e.g. after a fall, to reset to spawn):

```bash
docker exec isaac-sim bash -lc 'pkill -f spot_lidar_ros2.py'   # or kill by exact PID
docker exec -d isaac-sim bash -lc '
  cd /isaac-sim &&
  export ROS_DISTRO=humble RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DOMAIN_ID=0 &&
  export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/isaac-sim/exts/isaacsim.ros2.bridge/humble/lib &&
  DISPLAY=:1 SPOT_HEADLESS=0 SPOT_LIDAR_CONFIG=Velodyne_VLP16 \
  SPOT_ENV_USD=/isaac-sim/dune_world.usd \
  ./python.sh /isaac-sim/spot_lidar_ros2.py > /isaac-sim/spot_stock_dune.log 2>&1'
```

To see the stage-1 failure yourself, add one line to that block:

```bash
  SPOT_POLICY_PT=/isaac-sim/spot_rough_stage1_policy.pt \
```

Expect the robot to walk off at ~0.64 m/s with no command and pin itself against the rim in ~20 s.

Logs: `/isaac-sim/spot_stock_dune.log` (current session) and `/isaac-sim/spot_stage1_dune.log`
(the stage-1 runs) inside the container.

---

# Addendum — stage-1b deployment (2026-07-25, later same day)

**Verdict: stage-1b passes. It is deployable and the GUI session is up with it loaded.** The
runaway is gone, all six axes track, it climbs a 0.34 m dune crest without falling, and it holds
station both on the flat plaza and on the crest. One real caveat found that the trainer's gates did
not cover: **a consistent leftward veer while translating** (details in §A4).

No code changed. The `SPOT_POLICY_PT` mechanism from the first deployment was reused unmodified —
this was a pure file-copy plus env-var change, which is what that mechanism was built for.

**Container note:** `isaac-sim` was found **stopped** at the start of this round
(`exit=137`, a SIGKILL, `OOMKilled=false`, finished 19:45 UTC). It was restarted with
`docker start`, never recreated. All writable-layer files survived and were md5-verified intact:
the patched `spot_lidar_ros2.py` (`882af5d4…`), `dune_world.usd`, and the stage-1 policy.

## A1. Files

| File | md5 |
|---|---|
| `…/spot_rough_omni/2026-07-25_19-59-08_stage1b/exported/policy.pt` (host) | `741c3f04f9ad7f883eb3d1b6492ebc73` |
| `isaac-sim:/isaac-sim/spot_rough_stage1b_policy.pt` | `741c3f04f9ad7f883eb3d1b6492ebc73` |
| `isaac-sim:/isaac-sim/spot_rough_stage1_policy.pt` (kept, unchanged) | `c1f25f343728518409ec8194a6563801` |

Stage-1 was left in place as requested. TorchScript sanity-checked in the sim's own python before
launch: `(1,48)` in → finite `(1,12)` out. Loader confirmed `decimation=10, dt=0.002,
action_scale=0.2` — `spot_env.yaml` untouched, as before.

## A2. Gate 1 — zero-command hold

| | stage-1 | stage-1b | trainer's gate |
|---|---|---|---|
| 40 s hold, no `/cmd_vel` publisher | **12.63 m** | **0.000 m** | 0.022 m |

Body z 0.508 m, flat to three decimals across all 2,700 samples. The failure that blocked the first
deployment is fully resolved. A 15 s re-check at handover: 0.004 m.

## A3. Gate 2 — all-axis battery on the flat plaza

Motion resolved in the body frame at each phase start; 5 s zero-hold between every pulse.

| phase | commanded | forward | lateral | yaw rate | \|roll\| max | \|pitch\| max |
|---|---|---|---|---|---|---|
| forward | vx +0.6 | **+3.15 m (0.63 m/s)** | +0.46 | +3.8 °/s | 7.0° | 8.6° |
| backward | vx −0.6 | **−2.42 m (−0.48 m/s)** | +1.49 | −3.5 °/s | 6.0° | 4.8° |
| strafe L | vy +0.5 | −0.07 | **+2.20 m (0.55 m/s)** | +1.0 °/s | 9.1° | 6.8° |
| strafe R | vy −0.5 | −0.40 | **−1.82 m (−0.46 m/s)** | +1.4 °/s | 7.5° | 7.0° |
| yaw L | wz +0.5 | −0.62 | −0.20 | **+23.6 °/s (+0.41 rad/s)** | 7.3° | 6.1° |
| yaw R | wz −0.5 | +0.33 | +0.28 | **−27.4 °/s (−0.48 rad/s)** | 7.5° | 6.6° |

Every axis tracks with the correct sign and roughly the commanded magnitude. Zero-holds between
pulses settled within 0.05–0.25 m (the larger values are coast-down after the translation pulses,
not drift). Attitude stayed well inside safe bounds throughout — worst case 9.1° roll.

Note stage-1b runs livelier than the stock policy (7–9° roll/pitch vs stock's ~2°), and it stands
with a constant **+4.4° roll**. Neither is a stability concern; it is a visibly more dynamic gait.

## A4. Gate 3 — backward walking, the user's specific complaint

Four repetitions of a 5 s backward pulse, forward return between reps:

| rep | backward | lateral veer | yaw drift | \|roll\| max | \|pitch\| max | min body z |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | −2.65 m | +1.11 m | −12.7° | 5.8° | 4.9° | 0.457 |
| 2 | −2.47 m | +0.98 m | −6.2° | 7.3° | 5.8° | 0.454 |
| 3 | −2.44 m | +1.14 m | −12.0° | 6.4° | 4.5° | 0.453 |
| 4 | −2.48 m | +1.18 m | −10.2° | 6.9° | 4.8° | 0.456 |

**It does not fall sideways walking backward.** Roll never exceeded 7.3° and body height never
dropped below 0.453 m across four reps — nothing resembling a stumble, let alone a fall.

**But it veers.** Every rep drifted **left by ~1.1 m per 5 s of reversing** (≈0.22 m/s lateral
against a straight-back command), with a small right-hand yaw drift. This is highly repeatable, not
noise. The same bias shows up driving forward: an 18 s open-loop forward run at a −13.6° heading
ended roughly 25° left of where that heading pointed.

**What this means for the user:** backing up or driving straight requires periodic corrective yaw —
the robot will not hold a line on its own. A closed-loop waypoint drive with proportional yaw
correction (i.e. what a human does with the turn keys) tracked to a target 9 m away and stopped
0.38 m from it, so the veer is easily corrected and does not impair teleop. Worth handing to the
trainer as the next thing to look at: it suggests a residual left/right asymmetry.

## A5. Gates 4 and 5 — dune climb and hold on a slope

Open-loop headings kept landing in the flat corridor lanes (the world's 5 lanes radiate through the
spawn plaza, so driving radially from spawn tends to follow one). Crest coordinates were computed
from the generator itself — `dune_world.plan_dunes()` + `field_at()` — and the robot was driven
closed-loop onto the tallest nearby crest at **(5.68, −2.40), 0.341 m**:

| metric | value |
|---|---|
| target reached | **yes**, 0.38 m final error, 20 s |
| body z, flat → crest | 0.480 m → **0.758 m** |
| **climb** | **0.278 m** |
| \|roll\| max / \|pitch\| max | 8.7° / 8.2° |
| fell | **no** |

Then a 20 s zero-command hold **on the crest** (the harder standing test — a sloped, uneven
support): **0.001 m of drift**, body z 0.777 m rock steady, attitude settling to roll +5.0° /
pitch −4.0°, i.e. slope-aligned rather than fighting the terrain.

## A6. Current state and teleop

Sim **running now**: GUI on `DISPLAY=:1`, dune world, **stage-1b** loaded, Spot standing on the
flat spawn plaza at (0.25, 0.11, 0.508), holding to 0.004 m. Screenshot:
`deploy_gui_stage1b_dune.png`.

```bash
docker exec -it spot_container bash -lc '
  source /opt/ros/humble/setup.bash
  export ROS_DOMAIN_ID=0 FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml
  ros2 run teleop_twist_keyboard teleop_twist_keyboard'
```

Suggested speeds: **linear 0.5–0.6 m/s**, **angular 0.5 rad/s**. Unlike the stock policy, stage-1b
has no low-speed deadband — it tracks 0.5–0.6 m/s closely on every axis, and strafing works
(`j`/`l` in `teleop_twist_keyboard`'s holonomic mode, toggled with shift). Expect to tap the turn
keys periodically to hold a straight line (§A4). The trainer's caveat about sustained lateral holds
on rough terrain was not exercised here; strafing on the flat plaza was clean.

Relaunch / rollback:

```bash
docker exec isaac-sim bash -lc 'pkill -f spot_lidar_ros2.py'
docker exec -d isaac-sim bash -lc '
  cd /isaac-sim &&
  export ROS_DISTRO=humble RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DOMAIN_ID=0 &&
  export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/isaac-sim/exts/isaacsim.ros2.bridge/humble/lib &&
  DISPLAY=:1 SPOT_HEADLESS=0 SPOT_LIDAR_CONFIG=Velodyne_VLP16 \
  SPOT_ENV_USD=/isaac-sim/dune_world.usd \
  SPOT_POLICY_PT=/isaac-sim/spot_rough_stage1b_policy.pt \
  ./python.sh /isaac-sim/spot_lidar_ros2.py > /isaac-sim/spot_stage1b_dune.log 2>&1'
```

Drop the `SPOT_POLICY_PT` line for the stock policy; point it at
`/isaac-sim/spot_rough_stage1_policy.pt` to reproduce the original runaway.

Test harness added this round, alongside the earlier scripts in `deploy_backups/`:
`axis_battery.py` (all-axis pulses), `back_repeat.py` (backward repeatability),
`waypoint_drive.py` (closed-loop drive with yaw correction), `dune_traverse.py` (open-loop
traverse with z profile).
