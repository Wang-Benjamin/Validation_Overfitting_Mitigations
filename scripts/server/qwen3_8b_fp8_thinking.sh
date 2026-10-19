#!/usr/bin/env bash
# GPU-only Qwen3-8B-FP8 with thinking and its own research/result identity.
# Usage: bash scripts/server/qwen3_8b_fp8_thinking.sh resume harp 0 0.25
set -euo pipefail
export QWEN3_8B_PRECISION=fp8
exec bash "$(dirname "${BASH_SOURCE[0]}")/qwen3_8b_thinking.sh" "$@"
