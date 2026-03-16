#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec "${SCRIPT_DIR}/../_run_variant.sh" psd_metra algo main.py \
  --exp_name "psd-metra-walker" \
  --env_name "Walker2d-v3" \
  --seed 99999 \
  --rew_weight 0.8 \
  --hidden_size 1024 \
  --lambda_value 10 \
  --pos_dim 1 \
  --metra_skill_dim 2 \
  --metra_skill_sampling discrete \
  --radius_latent_dim 3 \
  --radius_input_dim 6 \
  --radius_bound "20,40" \
  --num_intervals 4 \
  "$@"
