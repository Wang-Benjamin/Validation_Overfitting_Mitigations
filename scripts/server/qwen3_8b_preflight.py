"""Reject impossible GPU-only BF16/FP8 launches before loading 8B weights."""

from __future__ import annotations

import argparse
import math
import sys


GIB = 1024**3
# The pinned checkpoint used 15.2683 GiB in the supplied vLLM startup log.
WEIGHT_BYTES = {"bf16": 15.2683 * GIB, "fp8": 9438648320}
# FP8 bytes come from the pinned checkpoint's safetensors index (embeddings
# and lm_head remain BF16). These lower bounds exclude activation overhead.
# Pinned Qwen3-8B config: 36 layers, 8 KV heads, head dimension 128.
# Both K and V are stored for every token and layer: 2 bytes in the BF16
# condition, or 1 byte in the FP8 condition (plus negligible scale storage).
KV_ELEMENTS_PER_TOKEN = 36 * 8 * 128 * 2


def memory_errors(free: int, total: int, utilization: float, context: int, precision: str) -> list[str]:
    """Check lower bounds; vLLM still profiles activation/runtime overhead."""
    budget = total * utilization
    errors = []
    if free < budget:
        errors.append(
            f"Only {free / GIB:.2f}/{total / GIB:.2f} GiB is free, but vLLM requires "
            f"{budget / GIB:.2f} GiB available at startup. Use nvidia-smi to identify "
            "and stop your other GPU processes, or select an unused GPU allocation."
        )
    kv_bytes = 1 if precision == "fp8" else 2
    minimum = WEIGHT_BYTES[precision] + context * KV_ELEMENTS_PER_TOKEN * kv_bytes
    if budget < minimum:
        errors.append(
            f"Qwen3-8B {precision.upper()} needs at least {minimum / GIB:.2f} GiB for its weights "
            f"and one {context:,}-token {precision.upper()} KV cache, plus activation/runtime memory. "
            f"The configured GPU budget is only {budget / GIB:.2f} GiB. "
            "Use a larger GPU/MIG allocation for this checkpoint. Freeing the "
            "current slice or lowering utilization cannot increase its capacity. "
            "CPU offloading and automatic precision changes are disabled."
        )
        if precision == "bf16":
            errors.append(
                "For a 16 GiB allocation, select the separate FP8 condition explicitly: "
                "bash scripts/server/qwen3_8b_fp8_thinking.sh resume harp 0 0.25"
            )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("bf16", "fp8"), required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--max-model-len", type=int, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.gpu_memory_utilization) or not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    if args.max_model_len < 1:
        parser.error("--max-model-len must be positive")
    try:
        import torch

        free, total = torch.cuda.mem_get_info(0)
    except Exception as exc:
        print(f"8B GPU preflight failed: cannot query the visible CUDA device: {exc}", file=sys.stderr)
        return 1
    print(
        f"8B GPU preflight: {free / GIB:.2f}/{total / GIB:.2f} GiB free; "
        f"executor budget {total * args.gpu_memory_utilization / GIB:.2f} GiB.",
        flush=True,
    )
    errors = memory_errors(free, total, args.gpu_memory_utilization, args.max_model_len, args.precision)
    for error in errors:
        print(f"8B GPU preflight failed: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
