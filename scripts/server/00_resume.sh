#!/usr/bin/env bash
# One command after a server reset: check the environments under $HOME, start
# vLLM in tmux session `vllm`, wait for it, then (re)start every run listed in
# scripts/server/runs.txt in tmux session `exp`. Anything already running is
# left alone, so running it again when everything is up does nothing.
# Usage: bash scripts/server/00_resume.sh
#        DRY_RUN=1 bash scripts/server/00_resume.sh   # only print what it would do
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"

missing=()
[ -x "$CONDA_HOME/bin/conda" ] || missing+=("Miniforge in $CONDA_HOME")
[ -x "$TMUX_BIN" ] || missing+=("tmux in $TMUX_BIN")
[ -x "$VLLM_PREFIX/bin/vllm" ] || missing+=("vLLM env $VLLM_PREFIX")
[ -x "$VO_VENV/bin/validation-overfitting" ] || missing+=("experiment venv $VO_VENV")
[ -f "$TEMPLATE" ] || missing+=("chat template $TEMPLATE")
if [ "${#missing[@]}" -gt 0 ]; then
  printf 'Missing: %s\n' "${missing[@]}" >&2
  echo "Run: bash scripts/server/01_setup.sh" >&2
  exit 1
fi
if [ "${DRY_RUN:-0}" != 1 ] && ! nvidia-smi -L >/dev/null 2>&1; then
  echo "No GPU visible. In JupyterHub: Stop My Server, then start it again with a GPU option." >&2
  exit 1
fi

if vllm_ready; then
  echo "vLLM: already running on port $PORT"
elif tmux_has_session vllm; then
  echo "vLLM: tmux session exists and is still starting; waiting"
  wait_for_vllm
else
  echo "vLLM: starting $QWEN_MODEL in tmux session vllm"
  start_vllm
  wait_for_vllm
  echo "vLLM: ready"
fi

started=0
while read -r model dataset seed fraction extra; do
  case "$model" in ''|'#'*) continue ;; esac
  name="$(run_window_name "$model" "$dataset" "$seed" "$fraction")"
  if run_is_alive "$name"; then
    echo "$name: already running"
    continue
  fi
  # shellcheck disable=SC2086
  start_run "$model" "$dataset" "$seed" "$fraction" $extra
  started=$((started + 1))
done < "$RUNS_FILE"

echo "Done: $started run(s) started. Watch: $TMUX_BIN attach -t exp   Progress: bash scripts/server/04_status.sh"
