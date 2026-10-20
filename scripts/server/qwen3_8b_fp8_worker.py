"""Process-local FP8 KV-scale compatibility for vLLM 0.11.0 eager serving.

vLLM issue #21640: Attention.forward dereferences absent profiling metadata,
and its legacy metadata flag also does not exist on V1 per-layer dictionaries.
Keep calibration for the first real prefill; dummy passes must not consume it.
This worker is selected only by the Qwen3-8B-FP8 launcher. Installed vLLM files
and the workers used by other models are unchanged.
https://github.com/vllm-project/vllm/pull/25513
"""

from __future__ import annotations

from functools import wraps

import vllm
from vllm.attention.layer import Attention
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.v1.worker.gpu_worker import Worker


logger = init_logger(__name__)


def install_kv_scale_guard(attention_class, get_context) -> None:
    """Wrap only the scale-calculation preamble; delegate attention unchanged."""
    original = attention_class.forward
    if getattr(original, "_qwen3_fp8_kv_scale_guard", False):
        return

    @wraps(original)
    def forward(self, query, key, value, *args, **kwargs):
        if not self.calculate_kv_scales:
            return original(self, query, key, value, *args, **kwargs)

        metadata = get_context().attn_metadata
        if isinstance(metadata, dict):
            metadata = metadata[self.layer_name]
        if metadata is not None and getattr(metadata, "enable_kv_scales_calculation", True):
            # V1 real batches have per-layer metadata without the legacy flag.
            # vLLM's calc_kv_scales updates Q/K/V scales and clears this flag.
            self.calc_kv_scales(query, key, value)
            return original(self, query, key, value, *args, **kwargs)

        # Profiling has metadata=None. Prevent the old preamble from running
        # while preserving calibration for the next real batch, even on error.
        self.calculate_kv_scales = False
        try:
            return original(self, query, key, value, *args, **kwargs)
        finally:
            self.calculate_kv_scales = True

    forward._qwen3_fp8_kv_scale_guard = True
    attention_class.forward = forward


class Qwen3FP8Worker(Worker):
    def init_device(self):
        if vllm.__version__.split("+", 1)[0] != "0.11.0":
            raise RuntimeError("The Qwen3 FP8 compatibility worker requires vLLM 0.11.0; recheck the upstream fix before changing versions.")
        if self.model_config.model != "Qwen/Qwen3-8B-FP8" or not self.model_config.enforce_eager:
            raise RuntimeError("The compatibility worker is scoped to Qwen/Qwen3-8B-FP8 with --enforce-eager.")
        if self.cache_config.cache_dtype != "fp8_e4m3" or not self.cache_config.calculate_kv_scales:
            raise RuntimeError("The compatibility worker requires the FP8 E4M3 cache and --calculate-kv-scales.")
        install_kv_scale_guard(Attention, get_forward_context)
        logger.info("Qwen3 FP8 KV-scale compatibility enabled: skip dummy calibration; calculate scales on the first real prefill.")
        return super().init_device()
