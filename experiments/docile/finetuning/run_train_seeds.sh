#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
cd "$PROJECT_ROOT"

SEEDS=("$@")
if [ "${#SEEDS[@]}" -eq 0 ]; then
  SEEDS=(0 1 2 3 4)
fi

for seed in "${SEEDS[@]}"; do
  echo "Running DocILE finetuning with seed=${seed}"
  python experiments/docile/finetuning/train.py --seed "$seed"
done
