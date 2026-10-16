# Training the rough-terrain walking policy (optional)

The simulated Spot walks with a custom **blind** (48-dim observation, no height scan) PPO policy
trained in Isaac Lab, because the stock `SpotFlatTerrainPolicy` was trained on flat ground only and
Isaac Lab ships no Spot rough-terrain env. You do not need to retrain anything to run the
simulation: the deployed policy is `isaac_sim/assets/policy_stage1d.pt`.

> **Version constraint.** Training used **Isaac Lab v2.3.2 on Isaac Sim 5.1**
> (`nvcr.io/nvidia/isaac-sim:5.1.0`), on NVIDIA driver 590.48.01. **Isaac Sim 5.1 cannot run on
> NVIDIA drivers >= 595** (RTX renderer crash at startup), so on a current driver this exact setup
> will not start. Options: a host with a driver <= 590, or porting the patch to an Isaac Lab
> release built on Isaac Sim 6.x (not attempted; untested).

Reports: `docs/reports/rough_env_training_report.md` (stages 1 and 1b, the drift bug, warm
start), `docs/reports/stage1c_report.md`, `docs/reports/stage1d_report.md`,
`docs/reports/deploy_stage1_report.md` (deployment and teleop checks),
`docs/reports/SYNTHESIS.md` (why this route).

## What is in `training/`

| path | what |
|---|---|
| `isaaclab_v2.3.2_spot_rough.patch` | Every change to Isaac Lab, against tag `v2.3.2` (commit `37ddf626871758333d6ed89cf64ad702aef127d0`): Spot `rough_env_cfg.py`, `mdp/commands.py`, `mdp/symmetry.py`, reward and PPO-config edits, task registrations. Verified: applies cleanly to a fresh `v2.3.2` checkout and reproduces the training tree byte-for-byte. It is the stage-1d state of the code. |
| `configs/stage1{b,c,d}/env.yaml`, `agent.yaml` | The exact env and PPO configs Isaac Lab dumped at the start of each run. |
| `configs/stage1{b,c,d}/IsaacLab_tracked_diff_at_train_time.txt` | rsl_rl's record of the tracked-file diff at each run start (untracked new files are not in it). Stage 1b/1c code differs from the patch; these show how. |
| `policies/policy_stage1{b,c,d}.{pt,onnx}` | Exported actor (TorchScript + ONNX), input `(1, 48)`, output `(1, 12)`. Stage-1d = deployed; identical bytes to `isaac_sim/assets/policy_stage1d.pt`. |
| `checkpoints/stage1d_model_4295.pt` | Full rsl_rl checkpoint (actor, critic, optimizer) of the final stage-1d iteration, for further fine-tuning. |
| `scripts/` | `run_isaaclab_train.sh` (creates the disposable training container), `train_spot_rough.sh` (detached headless training), `make_warmstart.py`, `eval_spot_cmd.py` (per-axis command-tracking eval), `eval_spot_rough.py`, `run_stage1{c,d}_evals.sh`. |

The scripts are copied unchanged; they assume the training workspace layout
`~/Code/Projects/master_project/spot_isaac_rl/` (the folder holding `IsaacLab/`, the scripts and
`train_logs/`) mounted at `/workspace`, and Isaac caches in `~/docker/isaac-sim`. Edit the `WS` and
`CACHE` variables at the top of `run_isaaclab_train.sh` for your machine.

## Lineage

| stage | task id | warm start | iterations | target |
|---|---|---|---|---|
| 1 | `Isaac-Velocity-Rough-Spot-v0` | NVIDIA's flat `spot_policy.pt` actor via `make_warmstart.py` | 1500 (2048 envs, 73.7 M steps) | rough terrain incl. `hf_wave` dunes; **had a 0.64 m/s drift at zero command (reward threshold exploit)** |
| 1b | `Isaac-Velocity-Rough-Spot-Omni-v0` | stage 1 | 500 | command-only reward gates fix the drift; omnidirectional tracking; 7/7 per-axis gates |
| 1c | `Isaac-Velocity-Rough-Spot-Stage1c-v0` | 1b `model_2297.pt` | 1000 | leftward veer, lateral holds on rough, gait smoothness |
| 1d | `Isaac-Velocity-Rough-Spot-Stage1d-v0` | 1c `model_3296.pt` | 1000 (counter 3296 -> 4295, 30 min) | levelness: standing tilt 4.70° -> 0.79° (flat), terrain-relative orientation + L/R symmetry; 13/15 gates (the two walking-roll gates fail after large improvements) |

Every reward gate is command-only. The stage-1 drift came from shipped terms gated on
`cmd > 0 OR body_vel > 0.5`: the policy learned to drift just above 0.5 m/s to farm reward.
Never reintroduce a body-velocity gate. Score policies with `eval_spot_cmd.py` (per-axis
tracking), not distance per episode, which scored the drift as a success.

## Reproducing

```bash
git clone https://github.com/isaac-sim/IsaacLab.git && cd IsaacLab
git checkout v2.3.2
git apply /path/to/spot-3d-exploration/training/isaaclab_v2.3.2_spot_rough.patch
# then follow Isaac Lab v2.3.2's install (./isaaclab.sh --install) inside an Isaac Sim 5.1 container,
# e.g. with training/scripts/run_isaaclab_train.sh (edit WS/CACHE first)
```

Training (inside the container, from the IsaacLab folder; flags as used for stage-1d):

```bash
/isaac-sim/python.sh scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Rough-Spot-Stage1d-v0 --num_envs 2048 --max_iterations 1000 \
  --run_name stage1d --headless --resume --load_run <stage1c run dir> --checkpoint model_3296.pt
```

To continue from the shipped checkpoint, place `training/checkpoints/stage1d_model_4295.pt` as
`logs/rsl_rl/spot_rough_omni/<run>/model_4295.pt` and resume from it. Isaac Lab's `play.py`
writes `exported/policy.pt` (TorchScript) and `policy.onnx` next to the checkpoint; it then loops
until the app is closed (report §6 has a bounded alternative). Two install bugs hit on v2.3.2
(`flatdict`/`pkg_resources` breaking the core install, `rsl_rl` importing GitPython and needing a
`git` binary) and their fixes are in `docs/reports/rough_env_training_report.md` §1.2.

## Deploying a policy into the simulation

The deployment contract is a file swap: the observation stays the stock 48-dim layout read from
NVIDIA's `spot_env.yaml`, which the driver loads from the asset server. Never substitute the
training `env.yaml` (different schema).

```bash
cp new_policy.pt isaac_sim/assets/policy_new.pt
SPOT_POLICY_PT=/isaac-sim/policy_new.pt SPOT_ENV_USD=/isaac-sim/dune_world_small.usd isaac_sim/run_isaac_stack_v6.sh
```

The driver loads it with `torch.jit.load` after constructing `SpotFlatTerrainPolicy`. Remember the
nav chain is tuned to stage-1d's gait deadband (`LIN_FLOOR` 0.40, `WZ_MIN` 0.06); a new policy
needs those re-measured (`docs/reports/isaac_stack_integration_plan.md` §10.6).
