#!/usr/bin/env bash
# Install everything on a freshly reset JupyterHub GPU server. Safe to rerun.
# Usage: bash server_pipeline/01_setup.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"
load_conda

echo "== 1/6 GPU =="
if ! nvidia-smi -L; then
  echo "No GPU visible. In JupyterHub: Stop My Server, then start it again with a GPU option." >&2
  exit 1
fi

echo "== 2/6 git and conda shell setup =="
git config --global --get-all safe.directory 2>/dev/null | grep -qxF "$REPO" \
  || git config --global --add safe.directory "$REPO"
conda init bash >/dev/null || true

echo "== 3/6 vLLM environment ($VLLM_ENV: python 3.12, vllm==$VLLM_VERSION, transformers<5) =="
if ! conda env list | awk '{print $1}' | grep -qx "$VLLM_ENV"; then
  conda create -n "$VLLM_ENV" python=3.12 -y
fi
conda activate "$VLLM_ENV"
if [ "$(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null || true)" != "$VLLM_VERSION" ]; then
  pip install "vllm==$VLLM_VERSION"
fi
# vLLM 0.11.0 fails with transformers 5.x (missing all_special_tokens_extended).
pip install "transformers>=4.56,<5"
python - <<'PY'
import torch
assert torch.cuda.is_available(), (
    f"CUDA unavailable: torch {torch.__version__} is built for CUDA {torch.version.cuda}, "
    "but this server's driver supports CUDA 12.8"
)
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0))
PY

echo "== 4/6 Qwen3 chat template with thinking disabled =="
if [ -f "$TEMPLATE" ]; then
  echo "using $TEMPLATE from the repo"
else
  # vLLM 0.11.0 has no --default-chat-template-kwargs, so bake
  # enable_thinking=false into a copy of Qwen's own template.
  QWEN_MODEL="$QWEN_MODEL" QWEN_REVISION="$QWEN_REVISION" TEMPLATE="$TEMPLATE" python - <<'PY'
import os
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ["QWEN_MODEL"], revision=os.environ["QWEN_REVISION"])
with open(os.environ["TEMPLATE"], "w") as f:
    f.write("{%- set enable_thinking = false %}\n" + tok.chat_template)
print("wrote", os.environ["TEMPLATE"])
PY
fi
conda deactivate

echo "== 5/6 experiment code (conda base) =="
conda activate base
pip install -e "$REPO[test]"
command -v validation-overfitting

echo "== 6/6 tests =="
env -u VO_NUM_THREADS python -m pytest -q

echo
echo "Setup done. Next: bash server_pipeline/02_start_vllm.sh"
