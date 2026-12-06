#!/usr/bin/env bash
# Start Qwen3-4B (thinking disabled) in tmux session `vllm` and wait until it answers.
# Usage: bash scripts/server/02_start_vllm.sh
#        MAX_MODEL_LEN=24576 bash scripts/server/02_start_vllm.sh   # if 32768 does not fit
# 00_resume.sh does this too; use this script to start vLLM on its own.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"

if vllm_ready; then
  echo "vLLM is already running on port $PORT."
  exit 0
fi
if [ ! -f "$TEMPLATE" ]; then
  echo "Missing $TEMPLATE. Run scripts/server/01_setup.sh first." >&2
  exit 1
fi
if ! command -v "$TMUX_BIN" >/dev/null 2>&1; then
  echo "Starting $QWEN_MODEL in the foreground. Keep this terminal open and run preflight in a second terminal."
  mkdir -p "$LOG_DIR"
  extra_args=()
  read -r -a extra_args <<< "$VLLM_EXTRA_ARGS"
  "$VLLM_PREFIX/bin/vllm" serve "$QWEN_MODEL" --revision "$QWEN_REVISION" \
    --port "$PORT" --api-key "$API_KEY" --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.90 \
    --chat-template "$TEMPLATE" "${extra_args[@]}" 2>&1 | tee -a "$LOG_DIR/vllm.log"
  exit 0
fi
if ! tmux_has_session vllm; then
  start_vllm
  echo "vLLM started in tmux session vllm (max-model-len $MAX_MODEL_LEN). Log: $LOG_DIR/vllm.log"
fi
echo "Waiting for it to load (the first start downloads about 8 GB)..."
wait_for_vllm

echo "vLLM is ready. Checking that thinking mode is off..."
curl -s "http://localhost:$PORT/v1/chat/completions" -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$QWEN_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+3? Answer in one sentence.\"}],\"max_tokens\":200}" \
  | python3 -c '
import json, sys
content = json.load(sys.stdin)["choices"][0]["message"]["content"]
print("model says:", repr(content))
sys.exit("thinking mode is ON (reply contains <think>); check the template" if "<think>" in content else 0)
'
echo "OK. Next: bash scripts/server/03_run.sh harp 0 1.0   (or list runs in scripts/server/runs.txt and use 00_resume.sh)"
