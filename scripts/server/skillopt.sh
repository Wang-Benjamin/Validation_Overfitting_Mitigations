#!/usr/bin/env bash
# Launch a SkillOpt command using the experiment environment, without changing
# the existing framework's launchers. Model serving is configured separately.
# Examples:
#   bash scripts/server/skillopt.sh run --model qwen --seed 0 --validation-fraction 0.25 --epochs 8
#   bash scripts/server/skillopt.sh extend --model qwen --seed 0 --validation-fraction 0.25 --additional-epochs 8
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${CONFIG:-configs/skillopt.yaml}"
VO_VENV="${VO_VENV:-$HOME/envs/vo}"
if [ "$#" -lt 1 ]; then
  echo "Usage: bash scripts/server/skillopt.sh <run|resume|extend|estimate|status> [options]" >&2
  exit 2
fi
ACTION="$1"
shift
case "$ACTION" in
  run|resume|extend|estimate|status) ;;
  *) echo "Unsupported action: $ACTION" >&2; exit 2 ;;
esac
if [ -x "$VO_VENV/bin/validation-overfitting" ]; then
  COMMAND="$VO_VENV/bin/validation-overfitting"
elif command -v validation-overfitting >/dev/null 2>&1; then
  COMMAND="$(command -v validation-overfitting)"
else
  echo "Install the project with pip install -e '.[skillopt]' or set VO_VENV." >&2
  exit 1
fi
cd "$REPO"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local}"
export QWEN_API_BASE="${QWEN_API_BASE:-http://localhost:8000/v1}"
exec "$COMMAND" skillopt "$ACTION" --config "$CONFIG" "$@"
