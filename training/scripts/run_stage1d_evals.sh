#!/usr/bin/env bash
# Stage-1d gate evaluation: stage-1c vs stage-1d, flat and rough, like-for-like.
#
# Both policies run under Isaac-Velocity-Rough-Spot-Stage1c-Play-v0 — the SAME task stage-1c was
# measured under in its own report, so every stage-1c number here is directly comparable to the one
# published there. Stage-1d changes reward weights only (plus the training-time symmetry
# augmentation, which lives in the PPO runner cfg, not the env), so its play config has identical
# terrain, physics, observations and events; running both under the stage-1c task additionally keeps
# the symmetry code path out of the measurement entirely.
#
# eval_spot_cmd.py forces `vel_command_b` every step, so the command term cannot influence the
# measurement either.
set -uo pipefail

NAME=isaaclab_train
TASK=Isaac-Velocity-Rough-Spot-Stage1c-Play-v0
S1C_RUN=2026-07-26_11-24-58_stage1c
S1C_CKPT=model_3296.pt
S1D_RUN="${S1D_RUN:?set S1D_RUN to the stage-1d run directory}"
S1D_CKPT="${S1D_CKPT:?set S1D_CKPT to the stage-1d checkpoint file}"

run_eval() {  # tag  run_dir  ckpt  terrain  extra
  local tag="$1" run="$2" ckpt="$3" terrain="$4" extra="${5:-}"
  local log="/workspace/train_logs/eval_${tag}_${terrain}.log"
  echo ">> ${tag} / ${terrain} -> ${log}"
  docker exec -e TERM=xterm "$NAME" bash -lc "
    cd /workspace/IsaacLab
    PYTHONPATH=/workspace/IsaacLab/scripts/reinforcement_learning/rsl_rl \
    /isaac-sim/python.sh /workspace/eval_spot_cmd.py \
      --task $TASK --num_envs 64 --headless \
      --terrain $terrain --load_run $run --checkpoint $ckpt $extra \
      > $log 2>&1"
  echo "   exit=$?"
}

# stage-1d rough first, with --export: this writes exported/policy.pt + policy.onnx
run_eval stage1d "$S1D_RUN" "$S1D_CKPT" rough "--export"
run_eval stage1d "$S1D_RUN" "$S1D_CKPT" flat
# tagged `stage1c_rerun` so the stage-1c report's own eval logs are not overwritten
run_eval stage1c_rerun "$S1C_RUN" "$S1C_CKPT" rough
run_eval stage1c_rerun "$S1C_RUN" "$S1C_CKPT" flat

echo "ALL_EVALS_DONE"
