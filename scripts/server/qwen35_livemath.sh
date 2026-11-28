#!/usr/bin/env bash
# Qwen3.5-4B (thinking on) + LiveMathematicianBench, configs/skillopt_livemath.yaml.
# Usage:
#   bash scripts/server/qwen35_livemath.sh setup        # once: conda env with vLLM >= 0.17
#   bash scripts/server/qwen35_livemath.sh start        # serve Qwen3.5-4B in tmux session vllm
#   bash scripts/server/qwen35_livemath.sh data         # download the benchmark (HF_TOKEN if gated)
#   bash scripts/server/qwen35_livemath.sh run 0        # SkillOpt run, seed 0 (also resumes it)
#   bash scripts/server/qwen35_livemath.sh extend 0 8   # 8 more epochs on the completed seed-0 run
#   bash scripts/server/qwen35_livemath.sh remeasure 0 [--val-reps 5 --test-reps 3 --skills v3,v4,s7]
#   bash scripts/server/qwen35_livemath.sh remeasure 0 --report   # print what is measured so far
#   bash scripts/server/qwen35_livemath.sh status 0
# The gpt-5.5 key is read from ~/.config/validation_overfitting/optimizer_api_key
# (or OPTIMIZER_API_KEY_FILE) inside the run window, never from the command line.
# VARIANT=recheck selects the re-check gate (configs/skillopt_livemath_recheck.yaml,
# results_v10_recheck/); VARIANT=recheck_near adds the near-miss re-check
# (configs/skillopt_livemath_recheck_near.yaml, results_v11_recheck_near/);
# VARIANT=recheck_fresh also scores accepted skills by fresh passes
# (configs/skillopt_livemath_recheck_fresh.yaml, results_v12_recheck_fresh/);
# VARIANT=recheck_confirm is the final noise-aware gate (results_v13_recheck_confirm/);
# VARIANT=qwenopt / qwenopt_confirm use Qwen3.5-4B as its own optimizer with the
# upstream / noise-aware gate (results_v14_qwenopt/, results_v15_qwenopt_confirm/;
# vLLM must serve --max-model-len 65536: start vLLM with the same VARIANT).
# Windows and logs get a _<VARIANT> suffix.
set -euo pipefail
VARIANT="${VARIANT:-}"
case "$VARIANT" in
  "") CONFIG=configs/skillopt_livemath.yaml ;;
  recheck) CONFIG=configs/skillopt_livemath_recheck.yaml ;;
  recheck_near) CONFIG=configs/skillopt_livemath_recheck_near.yaml ;;
  recheck_fresh) CONFIG=configs/skillopt_livemath_recheck_fresh.yaml ;;
  recheck_confirm) CONFIG=configs/skillopt_livemath_recheck_confirm.yaml ;;
  qwenopt) CONFIG=configs/skillopt_livemath_qwenopt.yaml ;;
  qwenopt_confirm) CONFIG=configs/skillopt_livemath_qwenopt_confirm.yaml ;;  # results_v16
  *) echo "VARIANT must be empty, recheck, recheck_near, recheck_fresh, recheck_confirm, qwenopt or qwenopt_confirm" >&2; exit 2 ;;
esac
# Qwen3.5-4B as its own optimizer needs a longer context for optimizer prompts.
case "$VARIANT" in qwenopt*) QWEN35_MAX_MODEL_LEN="${QWEN35_MAX_MODEL_LEN:-65536}" ;; esac
MODEL_NAME=qwen35
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"
if [ -n "$VARIANT" ]; then
  run_window_name() {  # model dataset seed fraction
    echo "run_${1}_${2}_seed${3}_val${4}_${VARIANT}"
  }
fi

# Qwen3.5 needs vLLM >= 0.17; the Qwen3 server env (vLLM 0.11) stays untouched.
VLLM_ENV=vllm-qwen35
VLLM_PREFIX="${QWEN35_VLLM_PREFIX:-$HOME/.conda/envs/$VLLM_ENV}"
QWEN_MODEL=Qwen/Qwen3.5-4B
QWEN_REVISION="${QWEN35_REVISION:-main}"   # pin a commit once downloaded
MAX_MODEL_LEN="${QWEN35_MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${QWEN35_MAX_NUM_SEQS:-16}"  # matches workers: 16 in the config
LOG="$LOG_DIR/vllm_qwen35.log"

action="${1:-}"
[ "$#" -eq 0 ] || shift
case "$action" in
  setup)
    load_conda
    [ -x "$VLLM_PREFIX/bin/python" ] || conda create -y -p "$VLLM_PREFIX" python=3.12
    if [ ! -x "$VLLM_PREFIX/bin/vllm" ]; then
      # uv resumes interrupted downloads and picks the PyTorch CUDA build from
      # the installed driver (auto); set QWEN35_TORCH_BACKEND=cu128 to force one.
      "$VLLM_PREFIX/bin/pip" install -q uv
      UV_HTTP_TIMEOUT=300 "$VLLM_PREFIX/bin/uv" pip install --python "$VLLM_PREFIX/bin/python" \
        "vllm>=0.17.0" --torch-backend="${QWEN35_TORCH_BACKEND:-auto}"
    fi
    "$VLLM_PREFIX/bin/python" -c '
import torch, vllm
print("vLLM", vllm.__version__, "| torch", torch.__version__, "CUDA", torch.version.cuda,
      "| GPU usable:", torch.cuda.is_available())'
    ;;
  start)
    if vllm_ready; then
      echo "Something already serves port $PORT:"
      curl -s "http://localhost:$PORT/v1/models" -H "Authorization: Bearer $API_KEY"; echo
      echo "Stop it first (tmux kill-session -t vllm) if it is not $QWEN_MODEL."
      exit 0
    fi
    mkdir -p "$LOG_DIR"
    # No custom chat template: Qwen3.5's own template (thinking on by default).
    # The reasoning parser moves <think>...</think> out of message.content, so
    # SkillOpt grades only the final answer, as upstream's backend does.
    command="cd '$REPO' && '$VLLM_PREFIX/bin/vllm' serve '$QWEN_MODEL' --revision '$QWEN_REVISION' \
--port $PORT --api-key '$API_KEY' --max-model-len $MAX_MODEL_LEN --max-num-seqs $MAX_NUM_SEQS \
--gpu-memory-utilization 0.90 --reasoning-parser qwen3 --language-model-only \
${QWEN35_VLLM_EXTRA_ARGS:-} 2>&1 | tee -a '$LOG'"
    act "$TMUX_BIN" new-session -d -s vllm "$command"
    echo "Waiting for vLLM (first start downloads about 9 GB). Log: $LOG"
    for _ in $(seq 1 180); do
      vllm_ready && break
      tmux_has_session vllm || { tail -40 "$LOG" >&2; exit 1; }
      sleep 5
    done
    vllm_ready || { echo "vLLM not ready after 15 minutes; see $LOG" >&2; exit 1; }
    curl -s "http://localhost:$PORT/v1/chat/completions" -H "Authorization: Bearer $API_KEY" \
      -H "Content-Type: application/json" \
      -d "{\"model\":\"$QWEN_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+3? Put the answer in <answer></answer>.\"}],\"max_tokens\":2048}" \
      | python3 -c '
import json, sys
message = json.load(sys.stdin)["choices"][0]["message"]
print("reasoning chars:", len(message.get("reasoning_content") or message.get("reasoning") or ""))
print("answer:", repr(message["content"]))
sys.exit("thinking leaked into content; check --reasoning-parser" if "<think>" in (message["content"] or "") else 0)'
    ;;
  data)
    "$VO_VENV/bin/python" -c '
from validation_overfitting.datasets import load_dataset_bundle
bundle = load_dataset_bundle("livemath", 0)
print({name: len(getattr(bundle, name)) for name in ("train", "validation", "test")})
print(bundle.metadata["source_sha256"])'
    ;;
  run)
    [ "$#" -ge 1 ] || { echo "Usage: $0 run <seed> [extra run arguments]" >&2; exit 2; }
    seed="$1"; shift
    vllm_ready || { echo "vLLM is not running; use: $0 start" >&2; exit 1; }
    start_run "$MODEL_NAME" livemath "$seed" 1.0 "$@"
    ;;
  extend)
    [ "$#" -eq 2 ] || { echo "Usage: $0 extend <seed> <additional epochs>" >&2; exit 2; }
    vllm_ready || { echo "vLLM is not running; use: $0 start" >&2; exit 1; }
    seed="$1"; more="$2"
    name="$(run_window_name "$MODEL_NAME" livemath "$seed" 1.0)"
    key_file="${OPTIMIZER_API_KEY_FILE:-$HOME/.config/validation_overfitting/optimizer_api_key}"
    # The key is read inside the window, so it never appears in the command.
    command="cd '$REPO' && env OPENAI_API_KEY='$API_KEY' QWEN_API_BASE='http://localhost:$PORT/v1' \
OPTIMIZER_API_KEY=\"\$(cat '$key_file')\" PYTHONUNBUFFERED=1 \
'$VO_VENV/bin/validation-overfitting' skillopt extend --config '$CONFIG' --model '$MODEL_NAME' \
--dataset livemath --seed '$seed' --validation-fraction 1.0 --additional-epochs '$more' \
2>&1 | tee -a '$LOG_DIR/$name.log'"
    if tmux_has_session exp; then
      "$TMUX_BIN" list-windows -t exp -F '#{window_name}' | grep -qx "$name" && act "$TMUX_BIN" kill-window -t "exp:$name"
      act "$TMUX_BIN" new-window -d -t exp -n "$name" "$command"
    else
      act "$TMUX_BIN" new-session -d -s exp -n "$name" "$command"
    fi
    echo "extending $name by $more epochs (log: $LOG_DIR/$name.log); if it stops, '$0 run $seed' resumes to the new target"
    ;;
  remeasure)
    [ "$#" -ge 1 ] || { echo "Usage: $0 remeasure <seed> [--val-reps N --test-reps N --skills ... | --report]" >&2; exit 2; }
    seed="$1"; shift
    run_dir="$(output_dir)/livemath/skillopt/$MODEL_NAME/val_10000/seed_$seed"
    [ -f "$run_dir/config.json" ] || { echo "No run in $run_dir" >&2; exit 1; }
    python_command="'$VO_VENV/bin/python' -m validation_overfitting.measurement.livemath_remeasure --run-dir '$run_dir' $*"
    if [[ " $* " == *" --report "* ]]; then
      eval "$python_command"
      exit 0
    fi
    vllm_ready || { echo "vLLM is not running; use: $0 start" >&2; exit 1; }
    name="remeasure_seed$seed${VARIANT:+_$VARIANT}"
    command="cd '$REPO' && env OPENAI_API_KEY='$API_KEY' QWEN_API_BASE='http://localhost:$PORT/v1' \
PYTHONUNBUFFERED=1 $python_command 2>&1 | tee -a '$LOG_DIR/$name.log'"
    if tmux_has_session exp; then
      "$TMUX_BIN" list-windows -t exp -F '#{window_name}' | grep -qx "$name" && act "$TMUX_BIN" kill-window -t "exp:$name"
      act "$TMUX_BIN" new-window -d -t exp -n "$name" "$command"
    else
      act "$TMUX_BIN" new-session -d -s exp -n "$name" "$command"
    fi
    echo "started $name (log: $LOG_DIR/$name.log); run the same command again to resume"
    ;;
  status)
    [ "$#" -eq 1 ] || { echo "Usage: $0 status <seed>" >&2; exit 2; }
    "$VO_VENV/bin/validation-overfitting" skillopt status --config "$CONFIG" --model "$MODEL_NAME" \
      --dataset livemath --seed "$1" --validation-fraction 1.0
    ;;
  *)
    sed -n 2,10p "$0" >&2; exit 2 ;;
esac
