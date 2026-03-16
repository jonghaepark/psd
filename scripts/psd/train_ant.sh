#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec "${SCRIPT_DIR}/../_run_variant.sh" psd algo main.py \
  --exp_name "psd-ant" \
  --env_name "Ant-v3" \
  --seed 99999 \
  --radius_bound "10,11" \
  --num_intervals 4 \
  --radius_latent_dim 6 \
  --lambda_value_1 3 \
  --lambda_value_L 3 \
  --traj_replay_size 1024 \
  --num_episode 500000 \
  --eval_epoch_ratio 125 \
  --adaptive_radius_min 5 \
  --adaptive_radius_max 0 \
  "$@"
