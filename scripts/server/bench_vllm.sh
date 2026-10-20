#!/usr/bin/env bash
# vLLM throughput check, report only: restart vLLM with each variant, send the
# same 200 HARP validation prompts, and record output tokens/s and accuracy in
# logs/vllm_throughput.jsonl. The experiment config is never changed.
#   a_current         the flags the experiments use
#   b_prefix_caching  + --enable-prefix-caching
#   c_fp8_kv_cache    + --kv-cache-dtype fp8
#   d_fp8_weights     Qwen/Qwen3-4B-FP8 weights, served under the name Qwen/Qwen3-4B
# vLLM is restarted with the current flags (a) at the end.
# Usage: bash scripts/server/bench_vllm.sh            (refuses while runs are active)
#        FORCE=1 bash scripts/server/bench_vllm.sh    (benchmark anyway; runs would slow it down)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"

if [ "${FORCE:-0}" != 1 ] && tmux_has_session exp \
  && "$TMUX_BIN" list-windows -t exp -F '#{pane_dead}' | grep -qx 0; then
  echo "Runs are active in tmux session exp; they would share the GPU. Stop them or use FORCE=1." >&2
  exit 1
fi

restart_vllm() {  # model revision extra_args
  if tmux_has_session vllm; then
    "$TMUX_BIN" kill-session -t vllm
    for _ in $(seq 1 30); do vllm_ready || break; sleep 2; done
  fi
  QWEN_MODEL="$1" QWEN_REVISION="$2" VLLM_EXTRA_ARGS="$3" start_vllm
  wait_for_vllm
}

STANDARD_MODEL="$QWEN_MODEL"
STANDARD_REVISION="$QWEN_REVISION"
while IFS='|' read -r -u 3 label model revision flags; do
  echo "== $label: $model $flags =="
  restart_vllm "$model" "$revision" "$flags"
  env OPENAI_API_KEY="$API_KEY" QWEN_API_BASE="http://localhost:$PORT/v1" VO_NUM_THREADS="${VO_NUM_THREADS:-16}" \
    "$VO_VENV/bin/python" scripts/analysis/vllm_throughput.py --config "$CONFIG" --model "$MODEL_NAME" \
    --label "$label" --vllm-args "model=$model $flags"
done 3<<VARIANTS
a_current|$STANDARD_MODEL|$STANDARD_REVISION|
b_prefix_caching|$STANDARD_MODEL|$STANDARD_REVISION|--enable-prefix-caching
c_fp8_kv_cache|$STANDARD_MODEL|$STANDARD_REVISION|--kv-cache-dtype fp8
d_fp8_weights|Qwen/Qwen3-4B-FP8|main|--served-model-name $STANDARD_MODEL
VARIANTS

echo "== restoring the standard server =="
restart_vllm "$STANDARD_MODEL" "$STANDARD_REVISION" ""
echo "Results: logs/vllm_throughput.jsonl (one JSON line per variant)"
