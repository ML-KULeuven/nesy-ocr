#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
cd "$PROJECT_ROOT"

NOISE_INTENSITIES=("$@")
if [ "${#NOISE_INTENSITIES[@]}" -eq 0 ]; then
  NOISE_INTENSITIES=(0.0 0.25 0.5 0.75)
fi

for noise_intensity in "${NOISE_INTENSITIES[@]}"; do
  echo "Evaluating DocILE baseline(s) with eval noise_intensity=${noise_intensity}"
  python experiments/docile/finetuning/evaluate.py --noise-intensity "$noise_intensity"
done
