#!/usr/bin/env bash
# Run or resume both paired arms, then export the combined epoch table.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export QWEN_API_BASE="${QWEN_API_BASE:-http://localhost:8000/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local}"
export PYTHONUNBUFFERED=1
seed="${1:-0}"
python_bin="${VO_VENV:-$HOME/envs/vo}/bin/python"
out="runs/harp_full_12epoch/qwen/seed_$seed"
mkdir -p "$out"
for arm in fixed refresh_on_plateau; do
  "$python_bin" -m validation_overfitting.harp_pilot run --full --seed "$seed" --arm "$arm" 2>&1 | tee -a "$out/$arm.log"
done
"$python_bin" -m validation_overfitting.harp_pilot compare --full --seed "$seed"
echo "Epoch results: $out/epochs.csv"
