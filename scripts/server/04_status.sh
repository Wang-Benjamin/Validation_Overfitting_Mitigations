#!/usr/bin/env bash
# Show whether vLLM and the experiment are running, and every run's accuracies so far.
# Usage: bash scripts/server/04_status.sh
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO" || exit 1

echo "== processes =="
if vllm_ready; then echo "vLLM: running"; else echo "vLLM: NOT running"; fi
if tmux_has_session exp; then
  "$TMUX_BIN" list-windows -t exp -F '  #{window_name}: #{?pane_dead,finished,running}'
else
  echo "experiment: no tmux session exp"
fi
if [ -f "$LOG_DIR/vllm.log" ]; then
  echo "model requests answered since vLLM start: $(grep -c 'POST /v1/chat/completions' "$LOG_DIR/vllm.log")"
  grep "throughput" "$LOG_DIR/vllm.log" | tail -1
fi

echo
echo "== SkillOpt runs listed in $RUNS_FILE =="
if [ -f "$RUNS_FILE" ]; then
  while read -r model dataset seed fraction extra || [ -n "$model" ]; do
    case "$model" in ''|'#'*) continue ;; esac
    if ! STATUS="$("$VO_VENV/bin/validation-overfitting" skillopt status --config "$CONFIG" \
        --model "$model" --dataset "$dataset" --seed "$seed" --validation-fraction "$fraction" 2>&1)"; then
      echo "$model $dataset seed $seed val $fraction: status unavailable"
      echo "$STATUS" | tail -3
      continue
    fi
    STATUS="$STATUS" "$VO_VENV/bin/python" - <<'PY2'
import json, os
def pct(v):
    return "  -   " if v is None else f"{100 * v:6.2f}"
for r in json.loads(os.environ["STATUS"]):
    run = r["run_dir"]
    if r.get("status") == "not_started":
        print(f"{run}: not started")
        continue
    print(f"{run}: {r.get('status')}, epoch {r.get('completed_epochs')}/{r.get('target_epochs')}, "
          f"accepted updates {r.get('accepted_updates')}")
    print(f"    val  {pct(r.get('baseline_validation_accuracy'))} -> {pct(r.get('final_validation_accuracy'))}   "
          f"test {pct(r.get('baseline_test_accuracy'))} -> {pct(r.get('last_measured_test_accuracy'))}   "
          f"gain gap {r.get('gain_gap')}")
PY2
  done < "$RUNS_FILE"
else
  echo "No $RUNS_FILE"
fi

latest="$(ls -t "$LOG_DIR"/run*.log 2>/dev/null | head -1)"
if [ -n "$latest" ]; then
  echo
  echo "== $latest =="
  echo "truncated responses so far: $(grep -c 'truncated' "$latest")"
  tail -3 "$latest"
fi
