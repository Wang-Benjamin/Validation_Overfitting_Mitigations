#!/usr/bin/env bash
# Start Qwen3-4B (thinking disabled) in the background and wait until it answers.
# Usage: bash scripts/server/02_start_vllm.sh
#        MAX_MODEL_LEN=24576 bash scripts/server/02_start_vllm.sh   # if 32768 does not fit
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

load_conda
conda activate "$VLLM_ENV"
mkdir -p "$LOG_DIR"
nohup vllm serve "$QWEN_MODEL" --revision "$QWEN_REVISION" \
  --port "$PORT" --api-key "$API_KEY" --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.90 \
  --chat-template "$TEMPLATE" > "$LOG_DIR/vllm.log" 2>&1 &
pid=$!
echo "vLLM started (pid $pid, max-model-len $MAX_MODEL_LEN). Log: $LOG_DIR/vllm.log"
echo "Waiting for it to load (the first start downloads about 8 GB)..."

for _ in $(seq 1 180); do
  if vllm_ready; then
    break
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "vLLM exited during startup. Last lines of $LOG_DIR/vllm.log:" >&2
    tail -40 "$LOG_DIR/vllm.log" >&2
    echo "If the error is about KV cache / max_model_len, rerun with MAX_MODEL_LEN=24576." >&2
    exit 1
  fi
  sleep 5
done
if ! vllm_ready; then
  echo "vLLM did not become ready within 15 minutes; see $LOG_DIR/vllm.log" >&2
  exit 1
fi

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
echo "OK. Next: bash scripts/server/03_run.sh harp 0 1.0"
