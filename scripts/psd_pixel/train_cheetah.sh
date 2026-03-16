#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec "${SCRIPT_DIR}/../_run_variant.sh" psd_pixel algo main.py \
  --exp_name "psd_pixel_cheetah" \
  --env_name "Halfcheetah-v3" \
  --seed 99999 \
  --num_action_repeat 1 \
  --output_size 84 \
  --num_stacked_frames 3 \
  --cnn_depth 12 \
  --rew_weight 0.8 \
  --use_reward_scheduling false \
  --alpha 0.2 \
  --automatic_entropy_tuning true \
  --replay_size 30000 \
  --traj_replay_size 256 \
  --num_samples_per_trajectory 16 \
  --hidden_size 1024 \
  --lambda_value 3 \
  --eval_epoch_ratio 250 \
  --video_fps 50 \
  --radius_latent_dim 3 \
  --radius_input_dim 128 \
  --radius_bound "3,6" \
  --num_intervals 3 \
  --use_adaptive_sampling false \
  "$@"
