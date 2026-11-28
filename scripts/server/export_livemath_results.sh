#!/usr/bin/env bash
# Copy the small, reportable files of LiveMathematicianBench runs into
# <results root>/summary/, which git tracks (the rest of the root is ignored:
# cached calls, rollouts and predictions are large and reproducible).
# Usage: bash scripts/server/export_livemath_results.sh [seed ...]   (default: every run)
#        VARIANT=recheck bash scripts/server/export_livemath_results.sh 0   # results_v10_recheck/
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
case "${VARIANT:-}" in
  "") ROOT=results_v9 ;;
  recheck) ROOT=results_v10_recheck ;;
  recheck_near) ROOT=results_v11_recheck_near ;;
  recheck_fresh) ROOT=results_v12_recheck_fresh ;;
  recheck_confirm) ROOT=results_v13_recheck_confirm ;;
  qwenopt) ROOT=results_v14_qwenopt ;;
  qwenopt_confirm) ROOT=results_v16_qwenopt_confirm ;;
  qwenopt_confirm_v15) ROOT=results_v15_qwenopt_confirm ;;  # stopped at epoch 8
  *) echo "unknown VARIANT $VARIANT" >&2; exit 2 ;;
esac
BASE=$ROOT/livemath/skillopt/qwen35/val_10000
DEST=$ROOT/summary/livemath_qwen35
seeds=("$@")
if [ "${#seeds[@]}" -eq 0 ]; then
  for dir in "$BASE"/seed_*; do [ -d "$dir" ] && seeds+=("${dir##*seed_}"); done
fi
for seed in "${seeds[@]}"; do
  run="$BASE/seed_$seed"
  out="$DEST/seed_$seed"
  [ -f "$run/config.json" ] || { echo "skip seed $seed: no run in $run" >&2; continue; }
  mkdir -p "$out"
  for file in config.json manifest.json training_plan.json preflight.json initial_skill.md native/best_skill.md; do
    [ -f "$run/$file" ] && cp "$run/$file" "$out/$(basename "$file")"
  done
  for dir in metrics plots skills; do
    [ -d "$run/$dir" ] || continue
    (cd "$run" && find "$dir" -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.csv' -o -name '*.png' -o -name '*.md' \) -print0 |
      xargs -0 -I{} sh -c 'mkdir -p "$1/$(dirname "$2")" && cp "$2" "$1/$2"' _ "$REPO/$out" {})
  done
  # Every gated candidate, by step (the accepted ones are also in skills/accepted/).
  for candidate in "$run"/native/steps/step_*/candidate_skill.md; do
    [ -f "$candidate" ] || continue
    step="$(basename "$(dirname "$candidate")")"
    mkdir -p "$out/candidates" && cp "$candidate" "$out/candidates/$step.md"
  done
  # Per-test-pass accuracy and unanswered counts (the predictions stay local).
  "${VO_VENV:-$HOME/envs/vo}/bin/python" - "$run" "$out" <<'PY'
import glob, json, sys
from pathlib import Path
run, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = {}
for path in sorted(glob.glob(str(run / "test" / "*" / "results.jsonl"))):
    items = [json.loads(line) for line in open(path)]
    rows[Path(path).parent.name] = {"n": len(items), "accuracy": sum(r["hard"] for r in items) / len(items),
                                    "no_answer": sum(not r.get("predicted_label") for r in items)}
(out / "test_passes.json").write_text(json.dumps(rows, indent=1) + "\n")
cost = sum(json.load(open(f))["usage"].get("cost", 0) for f in glob.glob(str(run / "calls" / "*" / "*.json")))
(out / "optimizer_cost.json").write_text(json.dumps({"openrouter_cost_usd": round(cost, 4)}) + "\n")
PY
  if [ -f "$run/remeasure/summary.json" ]; then
    mkdir -p "$out/remeasure"
    cp "$run/remeasure/summary.json" "$out/remeasure/summary.json"
    "${VO_VENV:-$HOME/envs/vo}/bin/python" -m validation_overfitting.measurement.livemath_remeasure \
      --run-dir "$run" --report > "$out/remeasure/report.txt"
  fi
  echo "exported seed $seed -> $out ($(du -sh "$out" | cut -f1))"
done
