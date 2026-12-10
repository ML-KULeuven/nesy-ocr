#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
cd "$PROJECT_ROOT"

KS=(20 1)
NOISE_INTENSITIES=(0.25 0.50 0.75)
SEEDS=(0 1 2 3 4)

for k in "${KS[@]}"; do
  for noise_intensity in "${NOISE_INTENSITIES[@]}"; do
    for seed in "${SEEDS[@]}"; do
      echo "Running DocILE finetuning with k=${k}, noise_intensity=${noise_intensity}, seed=${seed}"
      python experiments/docile/finetuning/train.py \
        --k "$k" \
        --noise-intensity "$noise_intensity" \
        --seed "$seed"
    done
  done
done
