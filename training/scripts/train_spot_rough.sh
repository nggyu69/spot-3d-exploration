#!/usr/bin/env bash
# Launch a headless Isaac Lab training run for Isaac-Velocity-Rough-Spot-v0 inside the
# `isaaclab_train` container, detached, with the log tee'd to a host-visible file.
#
#   NUM_ENVS=1024 MAX_ITER=300 RUN_NAME=smoke ./train_spot_rough.sh
#   NUM_ENVS=2048 MAX_ITER=1500 RUN_NAME=stage1 LOAD_RUN=warmstart ./train_spot_rough.sh
#
# Env vars:
#   NUM_ENVS   (default 2048)
#   MAX_ITER   (default 1500)
#   RUN_NAME   (default "run")   -> appended to the timestamped log dir, and names the host log file
#   LOAD_RUN   (optional)        -> resume/warm-start from logs/rsl_rl/spot_rough/$LOAD_RUN
#   CHECKPOINT (default model_0.pt when LOAD_RUN is set)
#   TASK       (default Isaac-Velocity-Rough-Spot-v0)
#
# Isaac Lab writes checkpoints to  <cwd>/logs/rsl_rl/<experiment_name>/<timestamp>_<run_name>/ ,
# and cwd is /workspace/IsaacLab, which is the host bind mount — so checkpoints and tensorboard
# event files land on the host and survive the container.

set -euo pipefail

NAME="isaaclab_train"
TASK="${TASK:-Isaac-Velocity-Rough-Spot-v0}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITER="${MAX_ITER:-1500}"
RUN_NAME="${RUN_NAME:-run}"
LOAD_RUN="${LOAD_RUN:-}"
CHECKPOINT="${CHECKPOINT:-model_0.pt}"

STAMP="$(date +%Y%m%d_%H%M%S)"
HOST_LOG="/workspace/train_logs/${RUN_NAME}_${STAMP}.log"

RESUME_ARGS=""
if [[ -n "$LOAD_RUN" ]]; then
  RESUME_ARGS="--resume --load_run $LOAD_RUN --checkpoint $CHECKPOINT"
fi

docker exec -d -e TERM=xterm "$NAME" bash -lc "
  mkdir -p /workspace/train_logs
  cd /workspace/IsaacLab
  exec setsid /isaac-sim/python.sh scripts/reinforcement_learning/rsl_rl/train.py \
    --task $TASK \
    --num_envs $NUM_ENVS \
    --max_iterations $MAX_ITER \
    --run_name $RUN_NAME \
    --headless $RESUME_ARGS \
    > $HOST_LOG 2>&1
"

echo ">> launched $TASK  num_envs=$NUM_ENVS  max_iterations=$MAX_ITER  run_name=$RUN_NAME ${RESUME_ARGS:+($RESUME_ARGS)}"
echo ">> host log: ${HOST_LOG/\/workspace/$HOME/Code/Projects/master_project/spot_isaac_rl}"
echo ">> startup takes minutes (Kit + terrain generation). Watch for 'Learning iteration 0/'."
