"""The 8B thinking condition has isolated serving, routing and result identity."""

from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

from jinja2 import Environment

from validation_overfitting.config import ModelConfig, load_config
from validation_overfitting.pipeline import run_directory


ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "scripts" / "server"
MODEL_NAME = "qwen3_8b_thinking"
FP8_NAME = "qwen3_8b_fp8_thinking"
PREFLIGHT = runpy.run_path(str(SERVER / "qwen3_8b_preflight.py"))


class ModelConfigurationTests(unittest.TestCase):
    def test_both_configs_register_distinct_8b_thinking_and_preserve_4b(self):
        existing = ModelConfig(
            name="qwen", model="openai/Qwen/Qwen3-4B",
            api_base="http://localhost:8000/v1", api_base_env="QWEN_API_BASE",
            solver_temperature=0.7,  # Qwen3 non-thinking: no greedy decoding
        )
        for name in ("experiment.yaml", "smoke.yaml"):
            with self.subTest(config=name):
                models = {model.name: model for model in load_config(ROOT / "configs" / name).models}
                self.assertEqual(models["qwen"], existing)
                thinking = models[MODEL_NAME]
                self.assertEqual(thinking.model, "openai/Qwen/Qwen3-8B")
                self.assertEqual(thinking.api_base, "http://localhost:8001/v1")
                self.assertEqual(thinking.api_base_env, "QWEN3_8B_API_BASE")
                self.assertEqual((thinking.solver_temperature, thinking.proposer_temperature), (0.6, 0.6))
                self.assertEqual(thinking.max_tokens, 32768)
                fp8 = models[FP8_NAME]
                self.assertEqual(fp8.model, "openai/Qwen/Qwen3-8B-FP8")
                self.assertEqual(fp8.api_base, "http://localhost:8002/v1")
                self.assertEqual(fp8.api_base_env, "QWEN3_8B_FP8_API_BASE")
                self.assertEqual((fp8.solver_temperature, fp8.proposer_temperature), (0.6, 0.6))
                self.assertEqual(fp8.max_tokens, 32768)

    def test_templates_keep_thinking_modes_distinct_even_with_request_override(self):
        environment = Environment()
        inputs = {"messages": [{"role": "user", "content": "Solve 2+3."}], "add_generation_prompt": True}
        templates = ROOT / "configs" / "templates"
        existing = environment.from_string((templates / "qwen3_no_think.jinja").read_text())
        thinking = environment.from_string((templates / "qwen3_8b_thinking.jinja").read_text())
        self.assertTrue(existing.render(**inputs).endswith("<think>\n\n</think>\n\n"))
        self.assertTrue(thinking.render(**inputs).endswith("<|im_start|>assistant\n"))
        self.assertTrue(thinking.render(**inputs, enable_thinking=False).endswith("<|im_start|>assistant\n"))

    def test_baselines_checkpoints_and_results_use_a_separate_model_directory(self):
        original = run_directory("results_v5", "qwen", "harp", 0, 0.25)
        thinking = run_directory("results_v5", MODEL_NAME, "harp", 0, 0.25)
        self.assertNotEqual(original, thinking)
        self.assertEqual(thinking.parts, ("results_v5", "harp", "greedy", MODEL_NAME, "val_02500", "seed_0"))
        fp8 = run_directory("results_v5", FP8_NAME, "harp", 0, 0.25)
        self.assertNotIn(fp8, (original, thinking))
        self.assertEqual(fp8.parts[3], FP8_NAME)


class PreflightTests(unittest.TestCase):
    def test_log_memory_and_empty_16_gib_slice_cannot_host_bf16(self):
        gib = 1024**3
        errors = PREFLIGHT["memory_errors"](int(0.26 * gib), 16 * gib, 0.9, 40960, "bf16")
        self.assertIn("Only 0.26/16.00 GiB is free", errors[0])
        errors = PREFLIGHT["memory_errors"](16 * gib, 16 * gib, 0.9, 40960, "bf16")
        self.assertIn("at least 20.89 GiB", errors[0])
        self.assertIn("qwen3_8b_fp8_thinking.sh", errors[1])

    def test_lower_bounds_fit_fp8_on_16_gib_and_bf16_on_32_gib(self):
        gib = 1024**3
        for total, precision in ((16, "fp8"), (32, "bf16")):
            with self.subTest(precision=precision):
                self.assertEqual(PREFLIGHT["memory_errors"](total * gib, total * gib, 0.9, 40960, precision), [])


class LauncherTests(unittest.TestCase):
    def invoke(self, *args: str, state: str = "offline", dry_run: bool = True,
               fp8: bool = False, free_gib: float = 32, total_gib: float = 32,
               overrides: dict[str, str] | None = None, startup_error: str = ""):
        with tempfile.TemporaryDirectory(prefix="qwen 8b ") as temp:
            root = Path(temp)
            server = root / "scripts" / "server"
            server.mkdir(parents=True)
            for name in ("common.sh", "qwen3_8b_thinking.sh", "qwen3_8b_fp8_thinking.sh",
                         "qwen3_8b_preflight.py", "qwen3_8b_fp8_worker.py", "runs_qwen3_8b_thinking.txt",
                         "runs_qwen3_8b_fp8_thinking.txt", "runs.txt"):
                shutil.copyfile(SERVER / name, server / name)
            templates = root / "configs" / "templates"
            templates.mkdir(parents=True)
            shutil.copyfile(ROOT / "configs" / "templates" / "qwen3_8b_thinking.jinja",
                            templates / "qwen3_8b_thinking.jinja")
            for name in ("vllm/bin/vllm", "vo/bin/validation-overfitting"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("#!/bin/sh\nexit 0\n")
                path.chmod(0o755)
            python = root / "vllm" / "bin" / "python"
            python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
            python.chmod(0o755)
            gpu_fixture = root / "gpu_fixture"
            gpu_fixture.mkdir()
            (gpu_fixture / "torch.py").write_text('''import os
class cuda:
    @staticmethod
    def mem_get_info(device):
        assert device == 0
        return tuple(int(float(os.environ[name]) * 1024**3) for name in
                     ("QWEN3_TEST_FREE_GIB", "QWEN3_TEST_TOTAL_GIB"))
''')
            tmux = root / "conda" / "bin" / "tmux"
            tmux.parent.mkdir(parents=True)
            tmux.write_text('''#!/usr/bin/env python3
import os, pathlib, sys
if sys.argv[1] == "has-session":
    sys.exit(1)
if sys.argv[1] == "new-session":
    print("FAKE_TMUX_LAUNCH", sys.argv[-1])
    with pathlib.Path(os.environ["QWEN3_TEST_LOG"]).open("a") as log:
        log.write(os.environ["QWEN3_TEST_STARTUP_ERROR"])
''')
            tmux.chmod(0o755)
            binary = root / "bin"
            binary.mkdir()
            curl = binary / "curl"
            curl.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
state = os.environ["QWEN3_TEST_ENDPOINT_STATE"]
if state == "offline":
    sys.exit(7)
if "-d" in sys.argv:
    request = json.loads(sys.argv[sys.argv.index("-d") + 1])
    pathlib.Path(os.environ["QWEN3_TEST_REQUEST"]).write_text(json.dumps(request))
    message = {"content": "Final answer: 5", "reasoning_content": "fixture reasoning"}
    if state == "no_reasoning":
        message.pop("reasoning_content")
    if state == "no_final":
        message["content"] = ""
    print(json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]}))
else:
    name = "Qwen/Qwen3-4B" if state == "wrong_model" else os.environ["QWEN3_TEST_SERVED_MODEL"]
    print(json.dumps({"data": [{"id": name}]}))
''')
            curl.chmod(0o755)
            request_path = root / "request.json"
            log_path = root / "logs" / f"vllm_{FP8_NAME if fp8 else MODEL_NAME}.log"
            log_path.parent.mkdir()
            log_path.write_text("old startup error from an earlier attempt\n")
            env = {
                **os.environ,
                "PATH": str(binary) + os.pathsep + os.environ["PATH"],
                "CONDA_HOME": str(root / "conda"), "VLLM_PREFIX": str(root / "vllm"),
                "VO_VENV": str(root / "vo"), "DRY_RUN": "1" if dry_run else "0",
                "CONFIG": "configs/experiment.yaml", "VO_NUM_THREADS": "4",
                "QWEN3_8B_PORT": "8001", "QWEN3_8B_MAX_MODEL_LEN": "40960",
                "QWEN3_8B_FP8_PORT": "8002", "QWEN3_8B_PRECISION": "bf16",
                "QWEN3_8B_GPU_MEMORY_UTILIZATION": "0.90", "QWEN3_8B_MAX_NUM_SEQS": "1",
                "QWEN3_8B_MAX_BATCHED_TOKENS": "1024",
                "QWEN3_TEST_ENDPOINT_STATE": state, "QWEN3_TEST_REQUEST": str(request_path),
                "QWEN3_TEST_FREE_GIB": str(free_gib), "QWEN3_TEST_TOTAL_GIB": str(total_gib),
                "PYTHONPATH": str(gpu_fixture), "QWEN3_TEST_STARTUP_ERROR": startup_error,
                "QWEN3_TEST_LOG": str(log_path),
                "QWEN3_TEST_SERVED_MODEL": "Qwen/Qwen3-8B-FP8" if fp8 else "Qwen/Qwen3-8B",
                **(overrides or {}),
            }
            launcher = "qwen3_8b_fp8_thinking.sh" if fp8 else "qwen3_8b_thinking.sh"
            result = subprocess.run(["bash", str(server / launcher), *args], cwd=root, env=env,
                                    capture_output=True, text=True, check=False, timeout=10)
            request = json.loads(request_path.read_text()) if request_path.exists() else None
            return result, request

    def test_dry_launch_selects_8b_template_parser_endpoint_and_resume_fraction(self):
        result, _ = self.invoke("resume", "harp", "0", "0.25", "--extend-epochs", "20")
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in ("serve Qwen/Qwen3-8B", "--reasoning-parser qwen3", "--port 8001",
                         "--max-model-len 40960", "--revision b968826d9c46dd6066d109eabc6255188de91218",
                         "--dtype bfloat16", "--kv-cache-dtype bfloat16", "--enforce-eager",
                         "--max-num-seqs 1", "--max-num-batched-tokens 1024", "--cpu-offload-gb 0",
                         "qwen3_8b_thinking.jinja", "vllm_qwen3_8b_thinking",
                         "QWEN3_8B_API_BASE=http://localhost:8001/v1", "--model qwen3_8b_thinking",
                         "--validation-fraction 0.25", "--extend-epochs 20"):
            self.assertIn(expected, result.stdout)
        self.assertNotIn("Qwen/Qwen3-4B", result.stdout)
        self.assertNotIn("qwen3_no_think.jinja", result.stdout)
        self.assertNotIn("--worker-cls", result.stdout)

    def test_default_resume_uses_dedicated_8b_list(self):
        result, _ = self.invoke("resume")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--model qwen3_8b_thinking", result.stdout)
        self.assertIn("--validation-fraction 0.25", result.stdout)
        self.assertEqual(result.stdout.count("Started run_"), 1)

    def test_live_check_requires_reasoning_and_complete_final_answer(self):
        result, request = self.invoke("check", state="valid", dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("thinking enabled", result.stdout)
        self.assertEqual(request["model"], "Qwen/Qwen3-8B")
        self.assertEqual(request["chat_template_kwargs"], {"enable_thinking": True})
        for state in ("no_reasoning", "no_final"):
            with self.subTest(state=state):
                failed, _ = self.invoke("check", state=state, dry_run=False)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn("Thinking check failed", failed.stderr)

    def test_ready_endpoint_with_wrong_checkpoint_is_refused(self):
        result, _ = self.invoke("resume", "harp", "0", "0.25", state="wrong_model")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("serving a different model", result.stderr)
        self.assertNotIn("Started run_", result.stdout)

    def test_fp8_launch_and_default_list_use_distinct_checkpoint_results_and_endpoint(self):
        result, _ = self.invoke("resume", fp8=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in ("serve Qwen/Qwen3-8B-FP8", "--port 8002", "--quantization fp8",
                         "--revision 220b46e3b2180893580a4454f21f22d3ebb187d3",
                         "--kv-cache-dtype fp8_e4m3", "--calculate-kv-scales", "--enforce-eager",
                         "--worker-cls qwen3_8b_fp8_worker.Qwen3FP8Worker", "PYTHONPATH=",
                         "--cpu-offload-gb 0", "--swap-space 0", "--max-num-seqs 1",
                         "--max-model-len 40960", "--reasoning-parser qwen3",
                         "QWEN3_8B_FP8_API_BASE=http://localhost:8002/v1",
                         "--model qwen3_8b_fp8_thinking", "--validation-fraction 0.25",
                         "vllm_qwen3_8b_fp8_thinking", "run_qwen3_8b_fp8_thinking_harp_seed0_val0.25"):
            self.assertIn(expected, result.stdout)
        self.assertNotIn("--model qwen3_8b_thinking ", result.stdout)
        self.assertNotIn("Qwen/Qwen3-4B", result.stdout)

    def test_fp8_live_check_preserves_thinking(self):
        result, request = self.invoke("check", fp8=True, state="valid", dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(request["model"], "Qwen/Qwen3-8B-FP8")
        self.assertTrue(request["chat_template_kwargs"]["enable_thinking"])

    def test_fp8_cannot_reuse_a_bf16_8b_server(self):
        result, _ = self.invoke("resume", fp8=True, state="valid",
                                overrides={"QWEN3_TEST_SERVED_MODEL": "Qwen/Qwen3-8B"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected Qwen/Qwen3-8B-FP8", result.stderr)
        self.assertNotIn("Started run_", result.stdout)

    def test_busy_gpu_or_impossible_bf16_budget_fails_before_launch(self):
        for fp8, free in ((True, 0.26), (False, 16)):
            with self.subTest(fp8=fp8):
                result, _ = self.invoke("start", fp8=fp8, dry_run=False, free_gib=free, total_gib=16)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("8B GPU preflight failed", result.stderr)
                self.assertNotIn("FAKE_TMUX_LAUNCH", result.stdout)

    def test_fp8_passes_16_gib_preflight_and_surfaces_only_current_startup_error(self):
        result, _ = self.invoke("start", fp8=True, dry_run=False, free_gib=16, total_gib=16,
                                startup_error="RuntimeError: current CUDA startup failure\n")
        self.assertIn("FAKE_TMUX_LAUNCH", result.stdout)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("current CUDA startup failure", result.stderr)
        self.assertNotIn("old startup error", result.stderr)

    def test_cuda_selection_is_passed_explicitly_to_existing_tmux_server(self):
        result, _ = self.invoke("start", fp8=True, overrides={"CUDA_VISIBLE_DEVICES": "MIG-fixture"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("env CUDA_VISIBLE_DEVICES=MIG-fixture", result.stdout)

    def test_serving_overrides_keep_fraction_and_epoch_extension(self):
        result, _ = self.invoke("resume", "harp", "0", "0.25", "--extend-epochs", "20", fp8=True,
                                overrides={"QWEN3_8B_MAX_NUM_SEQS": "2",
                                           "QWEN3_8B_MAX_BATCHED_TOKENS": "512"})
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in ("--max-num-seqs 2", "--max-num-batched-tokens 512",
                         "--validation-fraction 0.25", "--extend-epochs 20"):
            self.assertIn(expected, result.stdout)


if __name__ == "__main__":
    unittest.main()
