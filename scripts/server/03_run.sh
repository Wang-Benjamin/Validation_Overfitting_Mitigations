#!/usr/bin/env bash
# Run (or resume) one experiment in the background against the local vLLM server.
# Usage: bash scripts/server/03_run.sh [dataset] [seed] [validation_fraction]
#   e.g. bash scripts/server/03_run.sh harp 0 1.0
# Env: VO_NUM_THREADS (default 16) model calls in flight; CONFIG (default configs/experiment.yaml).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"

DATASET="${1:-harp}"
SEED="${2:-0}"
FRACTION="${3:-1.0}"
export VO_NUM_THREADS="${VO_NUM_THREADS:-16}"
# The qwen entry has no api_key_env, so the client falls back to OPENAI_API_KEY.
export OPENAI_API_KEY="$API_KEY"
# The config reads QWEN_API_BASE before api_base; pin it so a leftover
# placeholder such as https://your-endpoint.example/v1 cannot win.
export QWEN_API_BASE="http://localhost:$PORT/v1"

if ! vllm_ready; then
  echo "vLLM is not answering on port $PORT. Run scripts/server/02_start_vllm.sh first." >&2
  exit 1
fi
if pgrep -f "validation-overfitting run" >/dev/null; then
  echo "An experiment is already running:" >&2
  pgrep -af "validation-overfitting run" >&2
  exit 1
fi

load_conda
conda activate base
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run_${DATASET}_seed${SEED}_val${FRACTION}.log"
nohup validation-overfitting run --config "$CONFIG" --model "$MODEL_NAME" \
  --dataset "$DATASET" --seed "$SEED" --validation-fraction "$FRACTION" > "$LOG" 2>&1 &
echo "Started (pid $!) with VO_NUM_THREADS=$VO_NUM_THREADS, config $CONFIG."
echo "Log: $LOG"
echo "Progress: bash scripts/server/04_status.sh"
