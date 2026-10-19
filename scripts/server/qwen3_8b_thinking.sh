#!/usr/bin/env bash
# Isolated Qwen3-8B thinking server and experiment launcher.
# Usage: bash scripts/server/qwen3_8b_thinking.sh start
#        bash scripts/server/qwen3_8b_thinking.sh resume harp 0 0.25 [--extend-epochs N]
#        bash scripts/server/qwen3_8b_thinking.sh resume  # dedicated resume list
# CONFIG=configs/smoke.yaml selects the smoke experiment; DRY_RUN=1 prints launches.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"

# These settings apply only inside this launcher. The existing 4B launcher,
# template, endpoint, resume list and experiments keep their settings.
PRECISION="${QWEN3_8B_PRECISION:-bf16}"
case "$PRECISION" in
  bf16)
    LAUNCHER=qwen3_8b_thinking.sh
    MODEL_NAME=qwen3_8b_thinking
    QWEN_MODEL=Qwen/Qwen3-8B
    QWEN_REVISION=b968826d9c46dd6066d109eabc6255188de91218
    PORT="${QWEN3_8B_PORT:-8001}"
    API_BASE_ENV=QWEN3_8B_API_BASE
    KV_CACHE_DTYPE=bfloat16
    ;;
  fp8)
    LAUNCHER=qwen3_8b_fp8_thinking.sh
    MODEL_NAME=qwen3_8b_fp8_thinking
    QWEN_MODEL=Qwen/Qwen3-8B-FP8
    QWEN_REVISION=220b46e3b2180893580a4454f21f22d3ebb187d3
    PORT="${QWEN3_8B_FP8_PORT:-8002}"
    API_BASE_ENV=QWEN3_8B_FP8_API_BASE
    KV_CACHE_DTYPE=fp8_e4m3
    ;;
  *) echo "QWEN3_8B_PRECISION must be bf16 or fp8." >&2; exit 2 ;;
esac
MAX_MODEL_LEN="${QWEN3_8B_MAX_MODEL_LEN:-40960}"
GPU_MEMORY_UTILIZATION="${QWEN3_8B_GPU_MEMORY_UTILIZATION:-0.90}"
MAX_NUM_SEQS="${QWEN3_8B_MAX_NUM_SEQS:-1}"
MAX_BATCHED_TOKENS="${QWEN3_8B_MAX_BATCHED_TOKENS:-1024}"
TEMPLATE="$REPO/configs/templates/qwen3_8b_thinking.jinja"
PREFLIGHT="$REPO/scripts/server/qwen3_8b_preflight.py"
VLLM_SESSION="vllm_$MODEL_NAME"
VLLM_LOG="$LOG_DIR/vllm_$MODEL_NAME.log"
RUNS_FILE="$REPO/scripts/server/runs_$MODEL_NAME.txt"
VO_NUM_THREADS="${VO_NUM_THREADS:-4}"

usage() {
  echo "Usage: bash scripts/server/$LAUNCHER {start|check|run|resume} [dataset seed validation_fraction [extra run arguments]]" >&2
}

action="${1:-resume}"
[ "$#" -eq 0 ] || shift
case "$action" in
  start|check) [ "$#" -eq 0 ] || { usage; exit 2; } ;;
  run) [ "$#" -ge 3 ] || { usage; exit 2; } ;;
  resume) [ "$#" -eq 0 ] || [ "$#" -ge 3 ] || { usage; exit 2; } ;;
  *) usage; exit 2 ;;
esac

# Check the served ID as well as the port, so another checkpoint cannot supply
# answers under the 8B research identity.
vllm_ready() {
  curl -sf "http://localhost:$PORT/v1/models" -H "Authorization: Bearer $API_KEY" |
    python3 -c '
import json, sys
try:
    models = json.load(sys.stdin).get("data", [])
except (ValueError, AttributeError):
    sys.exit(1)
sys.exit(0 if any(model.get("id") == sys.argv[1] for model in models) else 1)
' "$QWEN_MODEL"
}

check_thinking() {
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "[dry run] verify $QWEN_MODEL returns reasoning_content and a final answer on port $PORT"
    return
  fi
  curl --fail --silent --show-error "http://localhost:$PORT/v1/chat/completions" \
    -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
    -d "{\"model\":\"$QWEN_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+3? Put the final answer in a box.\"}],\"temperature\":0.6,\"max_tokens\":2048,\"chat_template_kwargs\":{\"enable_thinking\":true}}" |
    python3 -c '
import json, sys
response = json.load(sys.stdin)
choice = response["choices"][0]
message = choice["message"]
reasoning = message.get("reasoning_content") or ""
content = message.get("content") or ""
if not reasoning.strip():
    sys.exit("Thinking check failed: no reasoning_content; check the template and --reasoning-parser qwen3.")
if not content.strip() or choice.get("finish_reason") == "length":
    sys.exit("Thinking check failed: no complete final answer; inspect the server log.")
print(sys.argv[1], "thinking enabled; reasoning characters:", len(reasoning), "; final:", repr(content[:160]))
' "$QWEN_MODEL"
}

startup_failure() {
  local log_start="$1"
  echo "The 8B GPU server stopped during startup. Recent output from $VLLM_LOG:" >&2
  if [ -f "$VLLM_LOG" ]; then
    tail -n "+$((log_start + 1))" "$VLLM_LOG" | tail -n 80 >&2
  fi
}

ensure_server() {
  if vllm_ready; then
    echo "$QWEN_MODEL is ready on port $PORT."
    check_thinking
    return
  fi
  if curl -sf "http://localhost:$PORT/v1/models" -H "Authorization: Bearer $API_KEY" >/dev/null; then
    echo "Port $PORT is serving a different model; expected $QWEN_MODEL." >&2
    exit 1
  fi
  if [ ! -x "$VLLM_PREFIX/bin/vllm" ] || [ ! -x "$VLLM_PREFIX/bin/python" ] || \
      [ ! -x "$TMUX_BIN" ] || [ ! -f "$TEMPLATE" ] || [ ! -f "$PREFLIGHT" ]; then
    echo "Missing vLLM, its Python, tmux, thinking template or preflight script. Update the checkout and run scripts/server/01_setup.sh first." >&2
    exit 1
  fi
  if [ "$PRECISION" = fp8 ] && [ ! -f "$REPO/scripts/server/qwen3_8b_fp8_worker.py" ]; then
    echo "Missing the Qwen3 FP8 compatibility worker. Update the checkout before starting the server." >&2
    exit 1
  fi
  mkdir -p "$LOG_DIR"
  local log_start=0
  if ! tmux_has_session "$VLLM_SESSION"; then
    # CUDA reports the visible MIG allocation; nvidia-smi may show the much
    # larger parent GPU. Use a separate process so this probe releases CUDA.
    act "$VLLM_PREFIX/bin/python" "$PREFLIGHT" \
      --precision "$PRECISION" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
      --max-model-len "$MAX_MODEL_LEN" || return 1
    local command quoted_repo quoted_log
    local -a server_args
    printf -v quoted_repo '%q' "$REPO"
    printf -v quoted_log '%q' "$VLLM_LOG"
    # The previous defaults profiled hundreds of sequences and retained CUDA
    # graphs. Bound serving memory without changing the experiment requests,
    # precision, checkpoint or context/output budgets. Keep all inference on GPU.
    server_args=("$VLLM_PREFIX/bin/vllm" serve "$QWEN_MODEL" \
      --revision "$QWEN_REVISION" --port "$PORT" --api-key "$API_KEY" \
      --dtype bfloat16 --kv-cache-dtype "$KV_CACHE_DTYPE" --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
      --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
      --enable-chunked-prefill --enforce-eager --cpu-offload-gb 0 --swap-space 0 \
      --chat-template "$TEMPLATE" --reasoning-parser qwen3 --generation-config auto)
    if [ "$PRECISION" = fp8 ]; then
      # Load the prequantized checkpoint directly: online quantization first
      # loads BF16 weights and would reproduce the 16 GiB startup failure.
      server_args+=(--quantization fp8 --calculate-kv-scales \
        --worker-cls qwen3_8b_fp8_worker.Qwen3FP8Worker)
      # The engine is spawned separately. Select the compatibility worker there
      # and pass its import path explicitly through the existing tmux server.
      server_args=(env "PYTHONPATH=$REPO/scripts/server${PYTHONPATH:+:$PYTHONPATH}" "${server_args[@]}")
    fi
    # An existing tmux server may have inherited a different GPU selection.
    if [ "${CUDA_VISIBLE_DEVICES+x}" = x ]; then
      server_args=(env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" "${server_args[@]}")
    fi
    printf -v command '%q ' "${server_args[@]}"
    command="cd $quoted_repo && set -o pipefail && $command 2>&1 | tee -a $quoted_log"
    echo "8B serving: GPU-only $PRECISION, KV cache=$KV_CACHE_DTYPE, max_num_seqs=$MAX_NUM_SEQS, batched_tokens=$MAX_BATCHED_TOKENS, context=$MAX_MODEL_LEN, eager execution."
    if [ "${DRY_RUN:-0}" != 1 ]; then
      if [ -f "$VLLM_LOG" ]; then log_start=$(wc -l < "$VLLM_LOG"); fi
      printf '\n[launcher] GPU-only %s; KV cache=%s; max_num_seqs=%s; batched_tokens=%s; context=%s; gpu_memory_utilization=%s; eager=true\n' \
        "$PRECISION" "$KV_CACHE_DTYPE" "$MAX_NUM_SEQS" "$MAX_BATCHED_TOKENS" \
        "$MAX_MODEL_LEN" "$GPU_MEMORY_UTILIZATION" >> "$VLLM_LOG"
    fi
    act "$TMUX_BIN" new-session -d -s "$VLLM_SESSION" "$command"
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then
    check_thinking
    return
  fi
  echo "Waiting for $QWEN_MODEL (thinking enabled). Log: $VLLM_LOG"
  for _ in $(seq 1 180); do
    if vllm_ready; then
      check_thinking
      return
    fi
    if ! tmux_has_session "$VLLM_SESSION"; then
      startup_failure "$log_start"
      return 1
    fi
    sleep 5
  done
  echo "Timed out waiting for $QWEN_MODEL; see $VLLM_LOG" >&2
  return 1
}

launch_run() {
  local dataset="$1" seed="$2" fraction="$3" name log command quoted_repo quoted_log
  shift 3
  if [ ! -x "$VO_VENV/bin/validation-overfitting" ]; then
    echo "Missing experiment environment. Run scripts/server/01_setup.sh first." >&2
    return 1
  fi
  name="$(run_window_name "$MODEL_NAME" "$dataset" "$seed" "$fraction")"
  if run_is_alive "$name"; then
    echo "$name: already running"
    return
  fi
  log="$LOG_DIR/$name.log"
  printf -v quoted_repo '%q' "$REPO"
  printf -v quoted_log '%q' "$log"
  printf -v command '%q ' env "OPENAI_API_KEY=$API_KEY" \
    "$API_BASE_ENV=http://localhost:$PORT/v1" "VO_NUM_THREADS=$VO_NUM_THREADS" PYTHONUNBUFFERED=1 \
    "$VO_VENV/bin/validation-overfitting" run --config "$CONFIG" --model "$MODEL_NAME" \
    --dataset "$dataset" --seed "$seed" --validation-fraction "$fraction" "$@"
  command="cd $quoted_repo && set -o pipefail && $command 2>&1 | tee -a $quoted_log"
  if tmux_has_session exp; then
    if "$TMUX_BIN" list-windows -t exp -F '#{window_name}' 2>/dev/null | grep -qx "$name"; then
      act "$TMUX_BIN" kill-window -t "exp:$name"
    fi
    act "$TMUX_BIN" new-window -d -t exp -n "$name" "$command"
  else
    act "$TMUX_BIN" new-session -d -s exp -n "$name" "$command"
  fi
  echo "Started $name: validation_fraction=$fraction, thinking=enabled (log: $log)"
}

if [ "$action" = check ]; then
  vllm_ready || { echo "$QWEN_MODEL is not ready on port $PORT." >&2; exit 1; }
  check_thinking
  exit
fi
ensure_server
if [ "$action" = start ]; then
  exit
elif [ "$#" -gt 0 ]; then
  launch_run "$@"
else
  while read -r model dataset seed fraction extra || [ -n "$model" ]; do
    case "$model" in ''|'#'*) continue ;; esac
    if [ "$model" != "$MODEL_NAME" ] || [ -z "$dataset" ] || [ -z "$seed" ] || [ -z "$fraction" ]; then
      echo "Invalid 8B resume entry in $RUNS_FILE: $model $dataset $seed $fraction" >&2
      exit 2
    fi
    # shellcheck disable=SC2086
    launch_run "$dataset" "$seed" "$fraction" $extra
  done < "$RUNS_FILE"
fi
