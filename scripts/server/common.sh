# Shared settings for the scripts/server scripts. Sourced, not executed.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${CONFIG:-configs/experiment.yaml}"
MODEL_NAME="${MODEL_NAME:-qwen}"          # the `name:` of the model entry in $CONFIG
VLLM_ENV=vllm128
VLLM_VERSION=0.11.0                       # built for CUDA 12.8; the server driver supports 12.8
QWEN_MODEL=Qwen/Qwen3-4B
QWEN_REVISION=1cfa9a7208912126459214e8b04321603b3df60c
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"   # long enough for feedback-summary prompts
API_KEY=local                             # password shared by `vllm serve --api-key` and the client
PORT=8000
TEMPLATE="$REPO/configs/templates/qwen3_no_think.jinja"
LOG_DIR="$REPO/logs"                      # vLLM and experiment logs (ignored by git)

load_conda() {
  local base
  base="$(conda info --base 2>/dev/null || echo /opt/conda)"
  # shellcheck disable=SC1091
  source "$base/etc/profile.d/conda.sh"
}

vllm_ready() {
  curl -sf "http://localhost:$PORT/v1/models" -H "Authorization: Bearer $API_KEY" >/dev/null
}

output_dir() {
  python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["output_dir"])' "$REPO/$CONFIG"
}
