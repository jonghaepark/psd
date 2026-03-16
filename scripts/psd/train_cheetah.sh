#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec "${SCRIPT_DIR}/../_run_variant.sh" psd algo main.py \
  --exp_name "psd-cheetah" \
  --env_name "Halfcheetah-v3" \
  --seed 99999 \
  --radius_bound "8,12" \
  --num_intervals 4 \
  --radius_latent_dim 3 \
  --lambda_value_1 5 \
  --lambda_value_L 5 \
  --traj_replay_size 128 \
  --num_episode 350000 \
  --eval_epoch_ratio 250 \
  --adaptive_radius_min 5 \
  --adaptive_radius_max 15 \
  "$@"
