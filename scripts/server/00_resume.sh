#!/usr/bin/env bash
# One command after a server reset: check the environments under $HOME, start
# vLLM in tmux session `vllm`, wait for it, then (re)start every run listed in
# scripts/server/runs.txt in tmux session `exp`. Anything already running is
# left alone, so running it again when everything is up does nothing.
# Usage: bash scripts/server/00_resume.sh
#        bash scripts/server/00_resume.sh harp 0 0.25
#        bash scripts/server/00_resume.sh harp 0 0.25 --epochs 10 --solver-temperature 0.7
#        DRY_RUN=1 bash scripts/server/00_resume.sh   # only print what it would do
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"

if [ "$#" -gt 0 ] && [ "$#" -lt 3 ]; then
  echo "Usage: bash scripts/server/00_resume.sh [dataset seed validation_fraction [extra run arguments]]" >&2
  exit 2
fi
if [ "$#" -eq 0 ] && [ ! -f "$RUNS_FILE" ]; then
  echo "No resume list at $RUNS_FILE. Supply a dataset, seed and validation fraction, or create runs.txt." >&2
  exit 2
fi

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
resume_run() {
  local model="$1" dataset="$2" seed="$3" fraction="$4" name
  shift 4
  if [ -z "$dataset" ] || [ -z "$seed" ] || [ -z "$fraction" ]; then
    echo "Invalid resume entry: expected <model> <dataset> <seed> <validation_fraction>." >&2
    return 2
  fi
  echo "Resume selection: model=$model dataset=$dataset seed=$seed validation_fraction=$fraction config=$CONFIG"
  name="$(run_window_name "$model" "$dataset" "$seed" "$fraction")"
  if run_is_alive "$name"; then
    echo "$name: already running"
    return 0
  fi
  start_run "$model" "$dataset" "$seed" "$fraction" "$@"
  started=$((started + 1))
}

if [ "$#" -gt 0 ]; then
  dataset="$1" seed="$2" fraction="$3"
  shift 3
  resume_run "$MODEL_NAME" "$dataset" "$seed" "$fraction" "$@"
else
  echo "Reading resume selections from $RUNS_FILE"
  while read -r model dataset seed fraction extra || [ -n "$model" ]; do
    case "$model" in ''|'#'*) continue ;; esac
    # shellcheck disable=SC2086
    resume_run "$model" "$dataset" "$seed" "$fraction" $extra
  done < "$RUNS_FILE"
fi

echo "Done: $started run(s) started. Watch: $TMUX_BIN attach -t exp   Progress: bash scripts/server/04_status.sh"
