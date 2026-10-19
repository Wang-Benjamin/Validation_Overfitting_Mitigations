"""Reproduce the vLLM 0.11 FP8 metadata failures without requiring a GPU."""

from __future__ import annotations

from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


WORKER = Path(__file__).resolve().parents[2] / "scripts/server/qwen3_8b_fp8_worker.py"


class FP8WorkerTests(unittest.TestCase):
    def setUp(self):
        context = self.context = SimpleNamespace(attn_metadata=None)

        class Attention:
            def __init__(self):
                self.calculate_kv_scales = True
                self.layer_name = "model.layers.0.self_attn.attn"
                self.calibrations = []
                self.forward_calls = []
                self.fail = False

            def calc_kv_scales(self, query, key, value):
                self.calibrations.append((query, key, value))
                self.calculate_kv_scales = False

            def forward(self, query, key, value, output_shape=None):
                # The old upstream preamble: both None and V1 dictionaries fail.
                if self.calculate_kv_scales:
                    metadata = context.attn_metadata
                    if metadata.enable_kv_scales_calculation:
                        self.calc_kv_scales(query, key, value)
                self.forward_calls.append((query, key, value, output_shape))
                if self.fail:
                    raise RuntimeError("attention backend failure")
                return "attention output"

        self.Attention = Attention

        class Worker:
            def init_device(self):
                # The hook must be installed inside the worker before GPU init.
                assert Attention.forward._qwen3_fp8_kv_scale_guard
                self.base_init_called = True

        modules = {}
        for name in ("vllm", "vllm.attention", "vllm.attention.layer", "vllm.forward_context",
                     "vllm.logger", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu_worker"):
            module = ModuleType(name)
            module.__path__ = []
            modules[name] = module
        self.version = modules["vllm"]
        self.version.__version__ = "0.11.0"
        modules["vllm.attention.layer"].Attention = Attention
        modules["vllm.forward_context"].get_forward_context = lambda: context
        modules["vllm.logger"].init_logger = lambda name: SimpleNamespace(info=lambda *args: None)
        modules["vllm.v1.worker.gpu_worker"].Worker = Worker
        with patch.dict(sys.modules, modules):
            self.module = runpy.run_path(str(WORKER))

    def install(self):
        self.module["install_kv_scale_guard"](self.Attention, lambda: self.context)

    def worker(self):
        worker = self.module["Qwen3FP8Worker"]()
        worker.model_config = SimpleNamespace(model="Qwen/Qwen3-8B-FP8", enforce_eager=True)
        worker.cache_config = SimpleNamespace(cache_dtype="fp8_e4m3", calculate_kv_scales=True)
        return worker

    def test_missing_metadata_profiles_without_consuming_calibration(self):
        attention = self.Attention()
        with self.assertRaisesRegex(AttributeError, "enable_kv_scales_calculation"):
            attention.forward("q", "k", "v")
        self.install()
        for _ in range(2):
            self.assertEqual(attention.forward("q", "k", "v", output_shape=(1, 128)), "attention output")
        self.assertTrue(attention.calculate_kv_scales)
        self.assertEqual(attention.calibrations, [])
        self.assertEqual(attention.forward_calls, [("q", "k", "v", (1, 128))] * 2)

    def test_v1_layer_dictionary_calibrates_once_on_real_tokens(self):
        attention = self.Attention()
        # FlashAttention's V1 metadata has no legacy calculation flag.
        self.context.attn_metadata = {attention.layer_name: SimpleNamespace(num_actual_tokens=5)}
        with self.assertRaises(AttributeError):
            attention.forward("q", "k", "v")
        self.install()
        attention.forward("real q", "real k", "real v")
        attention.forward("next q", "next k", "next v")
        self.assertEqual(attention.calibrations, [("real q", "real k", "real v")])
        self.assertFalse(attention.calculate_kv_scales)

    def test_legacy_disabled_metadata_defers_until_enabled(self):
        attention = self.Attention()
        self.install()
        self.context.attn_metadata = SimpleNamespace(enable_kv_scales_calculation=False)
        attention.forward("dummy q", "dummy k", "dummy v")
        self.assertTrue(attention.calculate_kv_scales)
        self.context.attn_metadata.enable_kv_scales_calculation = True
        attention.forward("real q", "real k", "real v")
        self.assertEqual(attention.calibrations, [("real q", "real k", "real v")])

    def test_backend_error_restores_calibration_and_propagates(self):
        attention = self.Attention()
        attention.fail = True
        self.install()
        with self.assertRaisesRegex(RuntimeError, "attention backend failure"):
            attention.forward("q", "k", "v")
        self.assertTrue(attention.calculate_kv_scales)

    def test_disabled_scale_calculation_and_repeated_install_are_unchanged(self):
        attention = self.Attention()
        attention.calculate_kv_scales = False
        self.install()
        forward = self.Attention.forward
        self.install()
        self.assertIs(self.Attention.forward, forward)
        attention.forward("q", "k", "v")
        self.assertFalse(attention.calculate_kv_scales)
        self.assertEqual(attention.calibrations, [])

    def test_worker_installs_the_guard_before_gpu_initialization(self):
        worker = self.worker()
        worker.init_device()
        self.assertTrue(worker.base_init_called)

    def test_worker_rejects_other_models_versions_and_incompatible_settings(self):
        for setting in ("model", "version", "eager", "cache", "calculation"):
            with self.subTest(setting=setting):
                self.version.__version__ = "0.11.0"
                worker = self.worker()
                if setting == "model":
                    worker.model_config.model = "Qwen/Qwen3-4B"
                elif setting == "version":
                    self.version.__version__ = "0.12.0"
                elif setting == "eager":
                    worker.model_config.enforce_eager = False
                elif setting == "cache":
                    worker.cache_config.cache_dtype = "bfloat16"
                else:
                    worker.cache_config.calculate_kv_scales = False
                original = self.Attention.forward
                with self.assertRaises(RuntimeError):
                    worker.init_device()
                self.assertIs(self.Attention.forward, original)
                self.assertFalse(getattr(worker, "base_init_called", False))


if __name__ == "__main__":
    unittest.main()
