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
MODEL_NAME=qwen3_8b_thinking
QWEN_MODEL=Qwen/Qwen3-8B
QWEN_REVISION=b968826d9c46dd6066d109eabc6255188de91218
PORT="${QWEN3_8B_PORT:-8001}"
MAX_MODEL_LEN="${QWEN3_8B_MAX_MODEL_LEN:-40960}"
TEMPLATE="$REPO/configs/templates/qwen3_8b_thinking.jinja"
VLLM_SESSION=vllm_qwen3_8b_thinking
VLLM_LOG="$LOG_DIR/vllm_qwen3_8b_thinking.log"
RUNS_FILE="$REPO/scripts/server/runs_qwen3_8b_thinking.txt"
VO_NUM_THREADS="${VO_NUM_THREADS:-4}"

usage() {
  echo "Usage: bash scripts/server/qwen3_8b_thinking.sh {start|check|run|resume} [dataset seed validation_fraction [extra run arguments]]" >&2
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
print("Qwen3-8B thinking enabled; reasoning characters:", len(reasoning), "; final:", repr(content[:160]))
'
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
  if [ ! -x "$VLLM_PREFIX/bin/vllm" ] || [ ! -x "$TMUX_BIN" ] || [ ! -f "$TEMPLATE" ]; then
    echo "Missing vLLM, tmux or thinking template. Run scripts/server/01_setup.sh first." >&2
    exit 1
  fi
  mkdir -p "$LOG_DIR"
  if ! tmux_has_session "$VLLM_SESSION"; then
    local command quoted_repo quoted_log
    printf -v quoted_repo '%q' "$REPO"
    printf -v quoted_log '%q' "$VLLM_LOG"
    printf -v command '%q ' "$VLLM_PREFIX/bin/vllm" serve "$QWEN_MODEL" \
      --revision "$QWEN_REVISION" --port "$PORT" --api-key "$API_KEY" \
      --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.90 \
      --chat-template "$TEMPLATE" --reasoning-parser qwen3 --generation-config auto
    command="cd $quoted_repo && set -o pipefail && $command 2>&1 | tee -a $quoted_log"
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
      echo "The 8B server stopped during startup. See $VLLM_LOG" >&2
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
    "QWEN3_8B_API_BASE=http://localhost:$PORT/v1" "VO_NUM_THREADS=$VO_NUM_THREADS" PYTHONUNBUFFERED=1 \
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
