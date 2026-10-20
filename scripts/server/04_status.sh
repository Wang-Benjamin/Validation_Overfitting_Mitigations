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

for history in $(find results_v6 results_v5 results_v4 results_v3 results_v2 results runs* -path "*$MODEL_NAME*" -name history.jsonl 2>/dev/null | sort); do
  run="$(dirname "$history")"
  [ "$(basename "$run")" = metrics ] && run="$(dirname "$run")"
  echo
  echo "== $run =="
  HISTORY="$history" python3 - <<'PY'
import json, os
from pathlib import Path
for line in Path(os.environ["HISTORY"]).read_text().splitlines():
    if not line.strip():
        continue
    e = json.loads(line)
    t = e.get("record_type")
    if t in ("baseline", "epoch"):
        train = e.get("train_accuracy")
        train = "  -   " if train is None else f"{train:.4f}"
        extra = ""
        if t == "epoch":
            extra = "  accepted" if e.get("accepted") else "  kept previous skill"
        print(f"{t:8} epoch {e['epoch']:>2}  train={train}  val={e['validation_accuracy']:.4f}  test={e['test_accuracy']:.4f}{extra}")
    elif t == "candidate":
        print(f"           candidate {e['candidate_index']} (epoch {e['epoch']})  val={e['validation_accuracy']:.4f}")
    elif t == "epoch_attempt_start":
        print(f"           epoch {e['epoch']} started")
PY
done

latest="$(ls -t "$LOG_DIR"/run*.log 2>/dev/null | head -1)"
if [ -n "$latest" ]; then
  echo
  echo "== $latest =="
  echo "truncated responses so far: $(grep -c 'truncated' "$latest")"
  tail -3 "$latest"
fi
