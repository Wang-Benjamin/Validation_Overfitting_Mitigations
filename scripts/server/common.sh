# shellcheck shell=bash disable=SC2034  # sourced; the variables are used by the scripts
# Shared settings for the scripts/server scripts. Sourced, not executed.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${CONFIG:-configs/skillopt.yaml}"    # SkillOpt experiment settings
MODEL_NAME="${MODEL_NAME:-qwen}"          # the `name:` of the model entry in $CONFIG
VLLM_ENV=vllm128
VLLM_VERSION=0.11.0                       # built for CUDA 12.8; the server driver supports 12.8
QWEN_MODEL="${QWEN_MODEL:-Qwen/Qwen3-4B}"
QWEN_REVISION="${QWEN_REVISION:-1cfa9a7208912126459214e8b04321603b3df60c}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"   # long enough for feedback-summary prompts
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"    # extra `vllm serve` flags, e.g. for the throughput check
API_KEY=local                             # password shared by `vllm serve --api-key` and the client
PORT=8000
TEMPLATE="$REPO/configs/templates/qwen3_no_think.jinja"
LOG_DIR="$REPO/logs"                      # vLLM and experiment logs (ignored by git)
RUNS_FILE="$REPO/scripts/server/runs.txt"

# Everything lives under $HOME, so a reset that wipes /opt/conda needs no reinstall.
CONDA_HOME="${CONDA_HOME:-$HOME/miniforge3}"      # Miniforge: conda and tmux
# Conda may create named envs in ~/.conda/envs even when its executable lives
# under ~/miniforge3. Prefer an existing Python; pin new installs under ~/.conda.
if [ -z "${VLLM_PREFIX:-}" ]; then
  if [ -x "$HOME/.conda/envs/$VLLM_ENV/bin/python" ]; then
    VLLM_PREFIX="$HOME/.conda/envs/$VLLM_ENV"
  elif [ -x "$CONDA_HOME/envs/$VLLM_ENV/bin/python" ]; then
    VLLM_PREFIX="$CONDA_HOME/envs/$VLLM_ENV"
  else
    VLLM_PREFIX="$HOME/.conda/envs/$VLLM_ENV"
  fi
fi
VO_VENV="${VO_VENV:-$HOME/envs/vo}"               # experiment code (validation-overfitting)
TMUX_BIN="$CONDA_HOME/bin/tmux"

load_conda() {
  # shellcheck disable=SC1091
  source "$CONDA_HOME/etc/profile.d/conda.sh"
}

vllm_ready() {
  curl -sf "http://localhost:$PORT/v1/models" -H "Authorization: Bearer $API_KEY" >/dev/null
}

output_dir() {
  "$VO_VENV/bin/python" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["output_dir"])' "$REPO/$CONFIG"
}

# Run a command, or only print it when DRY_RUN=1.
act() {
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "[dry run] $*"
  else
    "$@"
  fi
}

tmux_has_session() {
  "$TMUX_BIN" has-session -t "$1" 2>/dev/null
}

# Start vLLM in tmux session `vllm`, logging to $LOG_DIR/vllm.log.
start_vllm() {
  mkdir -p "$LOG_DIR"
  local command
  command="cd '$REPO' && '$VLLM_PREFIX/bin/vllm' serve '$QWEN_MODEL' --revision '$QWEN_REVISION' \
--port $PORT --api-key '$API_KEY' --max-model-len $MAX_MODEL_LEN --gpu-memory-utilization 0.90 \
--chat-template '$TEMPLATE' $VLLM_EXTRA_ARGS 2>&1 | tee -a '$LOG_DIR/vllm.log'"
  act "$TMUX_BIN" new-session -d -s vllm "$command"
}

# Wait up to 15 minutes for /v1/models; fail early if the vllm session ends.
wait_for_vllm() {
  [ "${DRY_RUN:-0}" = 1 ] && { echo "[dry run] wait for http://localhost:$PORT/v1/models"; return 0; }
  for _ in $(seq 1 180); do
    vllm_ready && return 0
    if ! tmux_has_session vllm; then
      echo "vLLM exited during startup. Last lines of $LOG_DIR/vllm.log:" >&2
      tail -40 "$LOG_DIR/vllm.log" >&2
      echo "If the error is about KV cache / max_model_len, rerun with MAX_MODEL_LEN=24576." >&2
      return 1
    fi
    sleep 5
  done
  echo "vLLM did not become ready within 15 minutes; see $LOG_DIR/vllm.log" >&2
  return 1
}

run_window_name() {  # model dataset seed fraction
  echo "run_${1}_${2}_seed${3}_val${4}"
}

# Is the tmux window for this run present with a live process?
run_is_alive() {
  local name="$1"
  tmux_has_session exp || return 1
  "$TMUX_BIN" list-windows -t exp -F '#{window_name} #{pane_dead}' 2>/dev/null | grep -qx "$name 0"
}

# Start one SkillOpt run in its own window of tmux session `exp`, with the pinned environment.
# `skillopt run` also resumes a matching existing run.
start_run() {  # model dataset seed fraction [extra run arguments...]
  local model="$1" dataset="$2" seed="$3" fraction="$4"
  shift 4
  local name log command
  name="$(run_window_name "$model" "$dataset" "$seed" "$fraction")"
  log="$LOG_DIR/$name.log"
  mkdir -p "$LOG_DIR"
  # A hosted optimizer's key is read inside the window at run time, so it never
  # appears in the tmux command, the dry-run output or the run log.
  local key_file="${OPTIMIZER_API_KEY_FILE:-$HOME/.config/validation_overfitting/optimizer_api_key}"
  local optimizer_env=""
  if [ -f "$key_file" ]; then
    optimizer_env="OPTIMIZER_API_KEY=\"\$(cat '$key_file')\" "
  fi
  if [ -n "${OPTIMIZER_API_BASE:-}" ]; then
    optimizer_env="${optimizer_env}OPTIMIZER_API_BASE='$OPTIMIZER_API_BASE' "
  fi
  command="cd '$REPO' && env OPENAI_API_KEY='$API_KEY' QWEN_API_BASE='http://localhost:$PORT/v1' \
${optimizer_env}PYTHONUNBUFFERED=1 \
'$VO_VENV/bin/validation-overfitting' skillopt run --config '$CONFIG' --model '$model' --dataset '$dataset' \
--seed '$seed' --validation-fraction '$fraction' $* 2>&1 | tee -a '$log'"
  if tmux_has_session exp; then
    # A finished window that tmux kept would leave two windows with one name.
    if "$TMUX_BIN" list-windows -t exp -F '#{window_name}' 2>/dev/null | grep -qx "$name"; then
      act "$TMUX_BIN" kill-window -t "exp:$name"
    fi
    act "$TMUX_BIN" new-window -d -t exp -n "$name" "$command"
  else
    act "$TMUX_BIN" new-session -d -s exp -n "$name" "$command"
  fi
  echo "started $name (log: $log)"
}
