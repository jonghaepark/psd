#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec "${SCRIPT_DIR}/../_run_variant.sh" psd_metra algo main.py \
  --exp_name "psd-metra-ant" \
  --env_name "Ant-v3" \
  --seed 99999 \
  --rew_weight 0.8 \
  --hidden_size 512 \
  --lambda_value 5 \
  --pos_dim 2 \
  --metra_skill_dim 2 \
  --metra_skill_sampling discrete_theta \
  --radius_latent_dim 3 \
  --radius_input_dim 6 \
  --radius_bound "10,20" \
  --num_intervals 4 \
  "$@"
