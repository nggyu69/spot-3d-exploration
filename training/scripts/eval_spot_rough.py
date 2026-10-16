# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Bounded headless evaluation of a trained Spot rough-terrain checkpoint.

`play.py` exports the policy and then loops until the app is closed, which makes it useless for an
unattended sanity check. This is the same load/export path with a fixed step budget and metrics
printed at the end, so it answers one question: does the policy actually walk on rough terrain?

What it reports, and why each number is the honest one to look at:
  * velocity tracking error   - does it follow the command at all (a standing/fallen robot is huge)
  * distance travelled/episode - the curriculum's own criterion is >4 m per episode
  * mean episode length        - out of `episode_length_s / step_dt` steps; short = it is falling
  * termination breakdown      - `time_out` is success (survived), `body_contact` is a fall
  * upright fraction           - share of steps with the body within ~45 deg of upright
  * mean terrain level         - which difficulty rows the envs are actually sitting on

Usage (inside the isaaclab_train container, from /workspace/IsaacLab):
    /isaac-sim/python.sh /workspace/eval_spot_rough.py \
        --task Isaac-Velocity-Rough-Spot-Play-v0 --num_envs 50 --headless \
        --load_run <run_dir> --checkpoint model_<N>.pt --eval_steps 3000
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate an RSL-RL checkpoint for a bounded number of steps.")
parser.add_argument("--num_envs", type=int, default=50, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--eval_steps", type=int, default=3000, help="Number of policy steps to evaluate.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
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

from isaaclab.envs import ManagerBasedRLEnvCfg

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed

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
    normalizer = getattr(policy_nn, "actor_obs_normalizer", None)

    # same export as play.py, so this script is a drop-in replacement for it
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")
    print(f"[INFO]: Exported policy to: {export_model_dir}")

    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    device = base_env.device
    n = base_env.num_envs

    max_ep_steps = int(base_env.max_episode_length)
    path_len = torch.zeros(n, device=device)
    steps_alive = torch.zeros(n, device=device)
    prev_xy = robot.data.root_pos_w[:, :2].clone()

    ep_dist, ep_len = [], []
    err_sum = torch.zeros((), device=device)
    upright_sum = torch.zeros((), device=device)
    term_counts: dict[str, float] = {}
    n_steps = 0

    obs = env.get_observations()
    for _ in range(args_cli.eval_steps):
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)

        cur_xy = robot.data.root_pos_w[:, :2]
        # a reset teleports the robot, so the delta on a done step is meaningless -> mask it out
        alive = (~dones.bool()).float()
        path_len += torch.norm(cur_xy - prev_xy, dim=1) * alive
        steps_alive += alive
        prev_xy = cur_xy.clone()

        cmd = base_env.command_manager.get_command("base_velocity")
        err_sum += torch.norm(cmd[:, :2] - robot.data.root_lin_vel_b[:, :2], dim=1).mean()
        # projected gravity z is -1.0 when perfectly upright; -0.707 is 45 deg of tilt
        upright_sum += (robot.data.projected_gravity_b[:, 2] < -0.707).float().mean()
        n_steps += 1

        done_ids = dones.nonzero(as_tuple=False).flatten()
        if len(done_ids) > 0:
            ep_dist.extend(path_len[done_ids].tolist())
            ep_len.extend(steps_alive[done_ids].tolist())
            path_len[done_ids] = 0.0
            steps_alive[done_ids] = 0.0
            for key, value in base_env.extras.get("log", {}).items():
                if key.startswith("Episode_Termination/"):
                    term_counts[key] = term_counts.get(key, 0.0) + float(value)

    mean = lambda x: sum(x) / len(x) if x else float("nan")  # noqa: E731
    total_term = sum(term_counts.values()) or 1.0

    print("\n" + "=" * 78)
    print(f"EVALUATION  checkpoint={os.path.basename(resume_path)}  envs={n}  steps={n_steps}")
    print("=" * 78)
    print(f"  episodes completed          : {len(ep_len)}")
    print(f"  mean episode length         : {mean(ep_len):.1f} / {max_ep_steps} steps")
    print(f"  mean distance per episode   : {mean(ep_dist):.2f} m   (curriculum promotes above 4 m)")
    print(f"  mean velocity tracking error: {(err_sum / n_steps).item():.3f} m/s")
    print(f"  upright fraction            : {(upright_sum / n_steps).item():.3f}")
    print(f"  mean terrain level          : {base_env.scene.terrain.terrain_levels.float().mean().item():.2f}")
    print("  termination mix:")
    for key, value in sorted(term_counts.items(), key=lambda kv: -kv[1]):
        print(f"      {key.split('/')[-1]:<24} {value / total_term:.3f}")
    print("=" * 78 + "\n")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
