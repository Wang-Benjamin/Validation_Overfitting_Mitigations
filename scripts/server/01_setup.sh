#!/usr/bin/env bash
# Install everything under $HOME on the JupyterHub GPU server. Safe to rerun:
# finished steps are skipped, so after a reset that keeps $HOME it only checks.
#   ~/miniforge3                 Miniforge (conda) with tmux
#   ~/.conda/envs/vllm128       vLLM 0.11.0 (or an existing Miniforge env)
#   ~/envs/vo                    the experiment code (pip install -e .[test])
# Usage: bash scripts/server/01_setup.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"

echo "== 1/6 GPU =="
if ! nvidia-smi -L; then
  echo "No GPU visible. In JupyterHub: Stop My Server, then start it again with a GPU option." >&2
  exit 1
fi

echo "== 2/6 Miniforge in $CONDA_HOME, with tmux =="
if [ ! -x "$CONDA_HOME/bin/conda" ]; then
  installer="$(mktemp -d)/miniforge.sh"
  curl -fsSL -o "$installer" \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  bash "$installer" -b -p "$CONDA_HOME"
  rm -f "$installer"
fi
load_conda
[ -x "$TMUX_BIN" ] || conda install -y -n base -c conda-forge tmux
git config --global --get-all safe.directory 2>/dev/null | grep -qxF "$REPO" \
  || git config --global --add safe.directory "$REPO"

echo "== 3/6 vLLM environment ($VLLM_PREFIX: python 3.12, vllm==$VLLM_VERSION, transformers<5) =="
[ -x "$VLLM_PREFIX/bin/python" ] || conda create -y -p "$VLLM_PREFIX" python=3.12 pip
# Some Conda environments contain Python but no pip. Repair an environment left
# in that state by an earlier setup attempt before installing vLLM.
if ! "$VLLM_PREFIX/bin/python" -m pip --version >/dev/null 2>&1; then
  conda install -y -p "$VLLM_PREFIX" pip
fi
if [ "$("$VLLM_PREFIX/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || true)" != "$VLLM_VERSION" ]; then
  "$VLLM_PREFIX/bin/python" -m pip install "vllm==$VLLM_VERSION"
fi
# vLLM 0.11.0 fails with transformers 5.x (missing all_special_tokens_extended).
"$VLLM_PREFIX/bin/python" -m pip install -q "transformers>=4.56,<5"
"$VLLM_PREFIX/bin/python" - <<'PY'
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
  QWEN_MODEL="$QWEN_MODEL" QWEN_REVISION="$QWEN_REVISION" TEMPLATE="$TEMPLATE" "$VLLM_PREFIX/bin/python" - <<'PY'
import os
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ["QWEN_MODEL"], revision=os.environ["QWEN_REVISION"])
with open(os.environ["TEMPLATE"], "w") as f:
    f.write("{%- set enable_thinking = false %}\n" + tok.chat_template)
print("wrote", os.environ["TEMPLATE"])
PY
fi

echo "== 5/6 experiment code ($VO_VENV) =="
[ -x "$VO_VENV/bin/python" ] || "$CONDA_HOME/bin/python" -m venv "$VO_VENV"
"$VO_VENV/bin/pip" install -q -e "${REPO}[test]"
"$VO_VENV/bin/validation-overfitting" --help >/dev/null

echo "== 6/6 tests =="
env -u VO_NUM_THREADS "$VO_VENV/bin/python" -m pytest -q

echo
echo "Setup done. Next: bash scripts/server/00_resume.sh   (starts vLLM and every run in scripts/server/runs.txt)"
