# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Per-axis command-tracking evaluation for Spot locomotion checkpoints.

WHY THIS REPLACES `eval_spot_rough.py`. That script's headline metric was distance travelled per
episode, which cannot tell "tracks the commanded velocity" from "always runs forward" — and the
stage-1 policy, which drifts at 0.64 m/s under a zero command, scored 16.25 m/episode and looked
excellent. A metric that rewards the bug is worse than no metric. This script instead **holds each
command axis fixed** and measures what the robot actually does on that axis.

Phases (each: reset, discard a warm-up window, then measure):
    zero-hold   cmd = 0            -> net displacement over 20 s, the station-keeping number
    +vx / -vx   forward / backward -> per-axis linear tracking error
    +vy / -vy   left / right       -> lateral, the axis the stock policy falls over on
    +wz / -wz   yaw both ways      -> angular tracking error
Plus, always: mean action rate and base angular acceleration (smoothness), upright fraction, and
— in `--terrain rough` — the old distance/episode number, kept purely as a terrain-retention check.

Commands are forced by writing `vel_command_b` every step; resampling is disabled by setting
`resampling_time_range` huge and `rel_standing_envs = 0`, so nothing overwrites the held command.

Usage (inside the isaaclab_train container, from /workspace/IsaacLab):
    /isaac-sim/python.sh /workspace/eval_spot_cmd.py \
        --task Isaac-Velocity-Rough-Spot-Omni-Play-v0 --num_envs 64 --headless \
        --terrain flat --load_run <run_dir> --checkpoint model_<N>.pt
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Per-axis command tracking evaluation.")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--terrain", type=str, default="rough", choices=["rough", "flat"])
parser.add_argument("--hold_steps", type=int, default=950, help="Steps per phase (50 Hz; 950 ~ 19 s).")
parser.add_argument("--warmup_steps", type=int, default=100, help="Steps discarded at the start of a phase.")
parser.add_argument("--export", action="store_true", help="Also export policy.pt / policy.onnx.")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnvCfg

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# name, vx, vy, wz
PHASES = [
    ("zero-hold", 0.0, 0.0, 0.0),
    ("forward  vx=+0.8", 0.8, 0.0, 0.0),
    ("backward vx=-0.8", -0.8, 0.0, 0.0),
    ("left     vy=+0.5", 0.0, 0.5, 0.0),
    ("right    vy=-0.5", 0.0, -0.5, 0.0),
    ("yaw+     wz=+1.0", 0.0, 0.0, 1.0),
    ("yaw-     wz=-1.0", 0.0, 0.0, -1.0),
]

# GO gates. Zero-hold is the deployment blocker; the per-axis numbers are what "omnidirectional"
# has to mean if teleop is going to work.
GATE_ZERO_HOLD_M = 0.10  # net displacement over the hold, metres
GATE_LIN_ERR = 0.15  # m/s, per linear axis
GATE_ANG_ERR = 0.15  # rad/s, yaw

# Stage-1c additions. Deployment of stage-1b passed all seven gates above and still veered left at
# ~0.22 m/s under a straight-back command, because none of these gates resolves the *sign* of the
# lateral velocity on a longitudinal phase — the +/-vx phases only ever check ||v_xy - cmd_xy||.
GATE_VEER_MS = 0.05  # mean signed body-frame v_y during the +vx / -vx holds, m/s

# Stage-1d additions: levelness. The user's complaint after teleoperating stage-1c is that the body
# does not stay parallel to the ground, visibly in roll. "Parallel to the ground" means parallel to
# the LOCAL SUPPORT SURFACE, so every attitude number below is reported twice: against world level
# (the stage-1c columns, kept unchanged) and against the plane through the four feet. On flat
# terrain the two are the same thing, which doubles as a check on the estimator.
#
# Thresholds are fixed here, before the stage-1d policy is measured, against these references:
#   * stage-1c standing tilt         4.70 deg flat / 4.76 deg rough
#   * stage-1c worst roll max        8.95 deg flat / 11.73 deg rough  (driving holds)
#   * stock flat Spot policy         ~2 deg roll, on flat ground, with no rough-terrain capability
GATE_STAND_TILT_DEG = 1.5
# Flat ground offers no terrain excuse for a roll excursion, but the stock ~2 deg reference belongs
# to a policy that only ever walks on flat ground; halving stage-1c is the honest target here.
GATE_ROLL_MAX_FLAT_DEG = 5.0
# On rough ground at curriculum level 5 some roll is required to place feet on an uneven surface,
# so this is a ~30 % cut from stage-1c's 11.73 deg worst case rather than a march to 2 deg.
GATE_ROLL_MAX_ROUGH_DEG = 8.0
# The constant component — a bias, not an oscillation, and the part with no physical justification
# at all once measured against the surface the robot is standing on.
GATE_ROLL_BIAS_DEG = 1.0


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed

    # hold the command: no resampling, no forced-standing envs overwriting it
    env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.debug_vis = False

    if args_cli.terrain == "flat":
        env_cfg.scene.terrain.terrain_type = "plane"
        env_cfg.scene.terrain.terrain_generator = None
        env_cfg.curriculum.terrain_levels = None

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    env_cfg.log_dir = os.path.dirname(resume_path)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    policy_nn = runner.alg.policy

    if args_cli.export:
        export_dir = os.path.join(os.path.dirname(resume_path), "exported")
        normalizer = getattr(policy_nn, "actor_obs_normalizer", None)
        export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.pt")
        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.onnx")
        print(f"[INFO]: Exported policy to: {export_dir}")

    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    device = base_env.device
    cmd_term = base_env.command_manager.get_term("base_velocity")
    dt = base_env.step_dt

    # stage-1d: the four feet, ordered (front-left, front-right, hind-left, hind-right). The terrain
    # normal is the cross product of the fl->hr and fr->hl DIAGONALS, so this order is load-bearing
    # and `preserve_order` must stay True. Same estimator as the training reward, deliberately.
    foot_ids, foot_names = robot.find_bodies(["fl_foot", "fr_foot", "hl_foot", "hr_foot"], preserve_order=True)
    print(f"[INFO]: terrain-relative attitude uses feet {foot_names} -> body ids {foot_ids}")

    def surface_normal_b() -> torch.Tensor:
        """Unit normal of the plane through the four feet, in the body frame."""
        p = robot.data.body_pos_w[:, foot_ids, :]
        normal_w = torch.cross(p[:, 1] - p[:, 2], p[:, 0] - p[:, 3], dim=-1)
        normal_b = math_utils.quat_apply_inverse(robot.data.root_quat_w, normal_w)
        return normal_b / torch.clamp(torch.linalg.norm(normal_b, dim=-1, keepdim=True), min=1.0e-6)

    results = []
    for name, vx, vy, wz in PHASES:
        # everything that touches sim tensors stays inside inference_mode: once env.step() has run
        # once, the buffers are inference tensors and any inplace write outside the context raises
        with torch.inference_mode():
            env.reset()
            obs = env.get_observations()
        target = torch.tensor([vx, vy, wz], device=device)

        n = base_env.num_envs
        valid = torch.ones(n, dtype=torch.bool, device=device)
        start_xy = None
        start_heading = None
        err_lin = torch.zeros(n, device=device)
        err_ang = torch.zeros(n, device=device)
        act_rate = torch.zeros((), device=device)
        ang_acc = torch.zeros((), device=device)
        upright = torch.zeros((), device=device)
        # stage-1c: signed lateral velocity (the veer) and roll/pitch statistics per env
        sum_vy = torch.zeros(n, device=device)
        sum_roll = torch.zeros(n, device=device)
        sum_roll_sq = torch.zeros(n, device=device)
        max_abs_roll = torch.zeros(n, device=device)
        sum_pitch = torch.zeros(n, device=device)
        sum_pitch_sq = torch.zeros(n, device=device)
        max_abs_pitch = torch.zeros(n, device=device)
        # stage-1d: the same three statistics, measured against the local support surface
        sum_troll = torch.zeros(n, device=device)
        sum_troll_sq = torch.zeros(n, device=device)
        max_abs_troll = torch.zeros(n, device=device)
        sum_tpitch = torch.zeros(n, device=device)
        sum_tpitch_sq = torch.zeros(n, device=device)
        max_abs_tpitch = torch.zeros(n, device=device)
        prev_action = None
        prev_angvel = None
        measured = 0

        # one inference_mode context for the whole phase: env.step() creates inference tensors, and
        # writing the held command back into vel_command_b afterwards is an inplace update on one
        with torch.inference_mode():
            for step in range(args_cli.hold_steps):
                cmd_term.vel_command_b[:] = target  # hold it against resets/resampling
                action = policy(obs)
                obs, _, dones, _ = env.step(action)
                policy_nn.reset(dones)
                cmd_term.vel_command_b[:] = target

                valid &= ~dones.bool()  # an env that reset can no longer contribute a clean hold

                if step == args_cli.warmup_steps:
                    start_xy = robot.data.root_pos_w[:, :2].clone()
                    start_heading = robot.data.heading_w.clone()
                if step > args_cli.warmup_steps:
                    lin = robot.data.root_lin_vel_b[:, :2]
                    ang = robot.data.root_ang_vel_b[:, 2]
                    err_lin += torch.norm(lin - target[:2], dim=1)
                    err_ang += torch.abs(ang - target[2])
                    if prev_action is not None:
                        act_rate += torch.norm(action - prev_action, dim=1).mean()
                    if prev_angvel is not None:
                        ang_acc += (torch.norm(robot.data.root_ang_vel_b - prev_angvel, dim=1) / dt).mean()
                    grav = robot.data.projected_gravity_b
                    upright += (grav[:, 2] < -0.707).float().mean()
                    # body attitude from the gravity vector: for gravity (0,0,-1) in world,
                    # g_body = (sin(pitch), -sin(roll), -cos(...)), so both angles invert directly.
                    roll = torch.rad2deg(torch.asin(torch.clamp(-grav[:, 1], -1.0, 1.0)))
                    pitch = torch.rad2deg(torch.asin(torch.clamp(grav[:, 0], -1.0, 1.0)))
                    sum_vy += lin[:, 1]
                    sum_roll += roll
                    sum_roll_sq += roll * roll
                    max_abs_roll = torch.maximum(max_abs_roll, roll.abs())
                    sum_pitch += pitch
                    sum_pitch_sq += pitch * pitch
                    max_abs_pitch = torch.maximum(max_abs_pitch, pitch.abs())
                    # same angles referenced to the local support surface instead of world level.
                    # The surface normal plays the role the world up-axis plays above, so the two
                    # conversions are identical up to that substitution.
                    nb = surface_normal_b()
                    troll = torch.rad2deg(torch.asin(torch.clamp(nb[:, 1], -1.0, 1.0)))
                    tpitch = torch.rad2deg(torch.asin(torch.clamp(-nb[:, 0], -1.0, 1.0)))
                    sum_troll += troll
                    sum_troll_sq += troll * troll
                    max_abs_troll = torch.maximum(max_abs_troll, troll.abs())
                    sum_tpitch += tpitch
                    sum_tpitch_sq += tpitch * tpitch
                    max_abs_tpitch = torch.maximum(max_abs_tpitch, tpitch.abs())
                    measured += 1
                prev_action = action.clone()
                prev_angvel = robot.data.root_ang_vel_b.clone()

        nv = int(valid.sum().item())
        if nv == 0 or start_xy is None:
            results.append({"name": name, "nv": 0})
            print(f"  {name}: ALL ENVS TERMINATED during hold")
            continue
        disp = torch.norm(robot.data.root_pos_w[:, :2] - start_xy, dim=1)[valid].mean().item()
        mean_roll = sum_roll[valid] / measured
        mean_pitch = sum_pitch[valid] / measured
        std_roll = torch.sqrt(torch.clamp(sum_roll_sq[valid] / measured - mean_roll**2, min=0.0))
        std_pitch = torch.sqrt(torch.clamp(sum_pitch_sq[valid] / measured - mean_pitch**2, min=0.0))
        mean_troll = sum_troll[valid] / measured
        mean_tpitch = sum_tpitch[valid] / measured
        std_troll = torch.sqrt(torch.clamp(sum_troll_sq[valid] / measured - mean_troll**2, min=0.0))
        std_tpitch = torch.sqrt(torch.clamp(sum_tpitch_sq[valid] / measured - mean_tpitch**2, min=0.0))
        heading_drift = torch.rad2deg(math_utils.wrap_to_pi(robot.data.heading_w - start_heading))
        results.append({
            "name": name,
            "disp": disp,
            "lin": (err_lin[valid] / measured).mean().item(),
            "ang": (err_ang[valid] / measured).mean().item(),
            "nv": nv,
            "n": n,
            "vy": (sum_vy[valid] / measured).mean().item(),
            "yaw_drift": heading_drift[valid].mean().item(),
            "act_rate": (act_rate / max(measured - 1, 1)).item(),
            "ang_acc": (ang_acc / max(measured - 1, 1)).item(),
            "upright": (upright / measured).item(),
            "roll_mean": mean_roll.mean().item(),
            "pitch_mean": mean_pitch.mean().item(),
            "roll_std": std_roll.mean().item(),
            "pitch_std": std_pitch.mean().item(),
            "roll_max": max_abs_roll[valid].mean().item(),
            "pitch_max": max_abs_pitch[valid].mean().item(),
            "troll_mean": mean_troll.mean().item(),
            "tpitch_mean": mean_tpitch.mean().item(),
            "troll_std": std_troll.mean().item(),
            "tpitch_std": std_tpitch.mean().item(),
            "troll_max": max_abs_troll[valid].mean().item(),
            "tpitch_max": max_abs_tpitch[valid].mean().item(),
        })
        r = results[-1]
        print(
            f"  {name}: disp={disp:.3f} m  lin_err={r['lin']:.3f}"
            f"  ang_err={r['ang']:.3f}  valid={nv}/{n}"
            f"  act_rate={r['act_rate']:.4f}  ang_acc={r['ang_acc']:.2f}"
            f"  upright={r['upright']:.3f}  v_y={r['vy']:+.3f}  yaw_drift={r['yaw_drift']:+.1f}deg"
            f"  roll={r['roll_mean']:+.1f}+-{r['roll_std']:.1f} (max {r['roll_max']:.1f})"
            f"  pitch={r['pitch_mean']:+.1f}+-{r['pitch_std']:.1f} (max {r['pitch_max']:.1f})"
        )

    ck = os.path.basename(resume_path)
    print("\n" + "=" * 92)
    print(f"PER-AXIS COMMAND TRACKING   checkpoint={ck}   terrain={args_cli.terrain}   envs={args_cli.num_envs}")
    print("=" * 92)
    print(f"{'phase':<20}{'displacement':>14}{'lin err m/s':>14}{'ang err rad/s':>15}{'valid':>8}   gate")
    verdicts = []
    for r in results:
        name = r["name"]
        if r["nv"] == 0:
            verdicts.append(False)
            print(f"{name:<20}{'ALL TERMINATED':>43}{0:>8}   FAIL")
            continue
        disp, lin, ang, nv = r["disp"], r["lin"], r["ang"], r["nv"]
        if name.startswith("zero-hold"):
            ok = disp <= GATE_ZERO_HOLD_M
            gate = f"disp <= {GATE_ZERO_HOLD_M} m"
        elif "wz" in name:
            ok = ang <= GATE_ANG_ERR
            gate = f"ang err <= {GATE_ANG_ERR}"
        else:
            ok = lin <= GATE_LIN_ERR
            gate = f"lin err <= {GATE_LIN_ERR}"
        verdicts.append(ok)
        print(f"{name:<20}{disp:>14.3f}{lin:>14.3f}{ang:>15.3f}{nv:>8}   {'PASS' if ok else 'FAIL'}  ({gate})")
    print("=" * 92)
    print(f"GATES: {sum(verdicts)}/{len(verdicts)} passed")
    print("=" * 92 + "\n")

    # ---------------------------------------------------------------- stage-1c supplementary table
    print("=" * 108)
    print("VEER / SMOOTHNESS / ATTITUDE   (signed body-frame v_y is the veer; roll & pitch in degrees)")
    print("=" * 108)
    header = (
        f"{'phase':<20}{'v_y m/s':>10}{'yaw drift':>11}{'act rate':>10}{'ang acc':>9}"
        f"{'roll mean':>11}{'roll sd':>9}{'roll max':>10}{'pitch mean':>12}{'pitch sd':>10}{'pitch max':>11}"
    )
    print(header)
    for r in results:
        if r["nv"] == 0:
            print(f"{r['name']:<20}{'-- all envs terminated --':>40}")
            continue
        print(
            f"{r['name']:<20}{r['vy']:>+10.3f}{r['yaw_drift']:>+10.1f}d{r['act_rate']:>10.3f}{r['ang_acc']:>9.2f}"
            f"{r['roll_mean']:>+11.2f}{r['roll_std']:>9.2f}{r['roll_max']:>10.2f}"
            f"{r['pitch_mean']:>+12.2f}{r['pitch_std']:>10.2f}{r['pitch_max']:>11.2f}"
        )
    veer = [abs(r["vy"]) for r in results if r["nv"] > 0 and "vx" in r["name"]]
    if veer:
        worst = max(veer)
        print("-" * 108)
        print(
            f"VEER GATE: worst |mean v_y| over the +/-vx holds = {worst:.3f} m/s"
            f"  (gate <= {GATE_VEER_MS}) -> {'PASS' if worst <= GATE_VEER_MS else 'FAIL'}"
        )
    print("=" * 108 + "\n")

    # -------------------------------------------------------- stage-1d levelness (terrain-relative)
    print("=" * 108)
    print("LEVELNESS vs THE LOCAL SUPPORT SURFACE   (plane through the four feet; degrees)")
    print("On flat terrain these should track the world-frame columns above — that agreement is the")
    print("estimator's own sanity check.")
    print("=" * 108)
    print(
        f"{'phase':<20}{'roll mean':>11}{'roll sd':>9}{'roll max':>10}"
        f"{'pitch mean':>12}{'pitch sd':>10}{'pitch max':>11}{'tilt mag':>10}"
    )
    driving_roll_max = []
    driving_roll_bias = []
    stand_tilt = None
    for r in results:
        if r["nv"] == 0:
            print(f"{r['name']:<20}{'-- all envs terminated --':>40}")
            continue
        tilt_mag = (r["troll_mean"] ** 2 + r["tpitch_mean"] ** 2) ** 0.5
        print(
            f"{r['name']:<20}{r['troll_mean']:>+11.2f}{r['troll_std']:>9.2f}{r['troll_max']:>10.2f}"
            f"{r['tpitch_mean']:>+12.2f}{r['tpitch_std']:>10.2f}{r['tpitch_max']:>11.2f}{tilt_mag:>10.2f}"
        )
        if r["name"].startswith("zero-hold"):
            stand_tilt = tilt_mag
        else:
            driving_roll_max.append(r["troll_max"])
            driving_roll_bias.append(abs(r["troll_mean"]))

    roll_max_gate = GATE_ROLL_MAX_FLAT_DEG if args_cli.terrain == "flat" else GATE_ROLL_MAX_ROUGH_DEG
    level_verdicts = []
    print("-" * 108)
    if stand_tilt is not None:
        ok = stand_tilt <= GATE_STAND_TILT_DEG
        level_verdicts.append(ok)
        print(
            f"STANDING LEVELNESS : tilt magnitude at zero command = {stand_tilt:.2f} deg"
            f"  (gate <= {GATE_STAND_TILT_DEG}) -> {'PASS' if ok else 'FAIL'}"
        )
    if driving_roll_max:
        worst_max = max(driving_roll_max)
        ok = worst_max <= roll_max_gate
        level_verdicts.append(ok)
        print(
            f"WALKING ROLL PEAK  : worst roll max over the six driving holds = {worst_max:.2f} deg"
            f"  (gate <= {roll_max_gate} on {args_cli.terrain}) -> {'PASS' if ok else 'FAIL'}"
        )
        worst_bias = max(driving_roll_bias)
        ok = worst_bias <= GATE_ROLL_BIAS_DEG
        level_verdicts.append(ok)
        print(
            f"WALKING ROLL BIAS  : worst |mean roll| over the six driving holds = {worst_bias:.2f} deg"
            f"  (gate <= {GATE_ROLL_BIAS_DEG}) -> {'PASS' if ok else 'FAIL'}"
        )
    print("-" * 108)
    print(f"LEVELNESS GATES: {sum(level_verdicts)}/{len(level_verdicts)} passed")
    print("=" * 108 + "\n")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
