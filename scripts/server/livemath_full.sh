#!/usr/bin/env bash
# Run or resume the checked full-pool seed-zero experiment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export QWEN_API_BASE="${QWEN_API_BASE:-http://localhost:8000/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local}"
py="${VO_VENV:-$HOME/envs/vo}/bin/python"
parent=runs/livemath_full_12epoch
out="$parent/qwen/seed_0"
mkdir -p "$out"
"$py" -m validation_overfitting.livemath_full prepare
if [[ ! -f "$parent/checks/qwen/seed_0/preflight/probe.json" ]]; then
  "$py" -m validation_overfitting.livemath_plateau preflight --output-dir "$parent/checks" >> "$out/preflight.log" 2>&1
fi
for arm in fixed refresh_on_plateau; do
  if [[ -f "$out/$arm/metrics/plateau_summary.json" ]]; then continue; fi
  action=run
  if [[ -f "$out/$arm/experiment.json" ]]; then action=resume; fi
  "$py" -m validation_overfitting.livemath_full "$action" --arm "$arm" >> "$out/$arm.log" 2>&1
done
"$py" -m validation_overfitting.livemath_full compare
