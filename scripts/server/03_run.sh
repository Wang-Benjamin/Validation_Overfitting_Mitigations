#!/usr/bin/env bash
# Run (or resume) one experiment in its own window of tmux session `exp`.
# Usage: bash scripts/server/03_run.sh [dataset] [seed] [validation_fraction] [extra run arguments]
#   e.g. bash scripts/server/03_run.sh harp 0 1.0
#        bash scripts/server/03_run.sh harp 0 1.0 --extend-epochs 5
# Env: VO_NUM_THREADS (default 16) model calls in flight; CONFIG (default configs/experiment.yaml).
# To have a run restarted after every reset, add it to scripts/server/runs.txt.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"

DATASET="${1:-harp}"
SEED="${2:-0}"
FRACTION="${3:-1.0}"
shift $(( $# < 3 ? $# : 3 ))

if ! vllm_ready; then
  echo "vLLM is not answering on port $PORT. Run scripts/server/02_start_vllm.sh first." >&2
  exit 1
fi
name="$(run_window_name "$MODEL_NAME" "$DATASET" "$SEED" "$FRACTION")"
if run_is_alive "$name"; then
  echo "$name is already running (tmux session exp)." >&2
  exit 1
fi
start_run "$MODEL_NAME" "$DATASET" "$SEED" "$FRACTION" "$@"
echo "Watch: $TMUX_BIN attach -t exp   Progress: bash scripts/server/04_status.sh"
