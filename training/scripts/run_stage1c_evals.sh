#!/usr/bin/env bash
# Stage-1c gate evaluation: stage-1b vs stage-1c, flat and rough, like-for-like.
#
# Both policies are evaluated under the SAME task (Isaac-Velocity-Rough-Spot-Stage1c-Play-v0).
# The stage-1b and stage-1c play configs have identical terrain, physics, observation and event
# settings, and eval_spot_cmd.py forces `vel_command_b` every step, so the differing command term
# and reward weights cannot influence the measurement.
set -uo pipefail

NAME=isaaclab_train
TASK=Isaac-Velocity-Rough-Spot-Stage1c-Play-v0
S1B_RUN=2026-07-25_19-59-08_stage1b
S1B_CKPT=model_2297.pt
S1C_RUN=2026-07-26_11-24-58_stage1c
S1C_CKPT=model_3296.pt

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

# stage-1c rough first, with --export: this writes exported/policy.pt + policy.onnx
run_eval stage1c "$S1C_RUN" "$S1C_CKPT" rough "--export"
run_eval stage1c "$S1C_RUN" "$S1C_CKPT" flat
run_eval stage1b "$S1B_RUN" "$S1B_CKPT" rough
run_eval stage1b "$S1B_RUN" "$S1B_CKPT" flat

echo "ALL_EVALS_DONE"
