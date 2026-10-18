"""The 8B thinking condition has isolated serving, routing and result identity."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from jinja2 import Environment

from validation_overfitting.config import ModelConfig, load_config
from validation_overfitting.pipeline import run_directory


ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "scripts" / "server"
MODEL_NAME = "qwen3_8b_thinking"


class ModelConfigurationTests(unittest.TestCase):
    def test_both_configs_register_distinct_8b_thinking_and_preserve_4b(self):
        existing = ModelConfig(
            name="qwen", model="openai/Qwen/Qwen3-4B",
            api_base="http://localhost:8000/v1", api_base_env="QWEN_API_BASE",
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


class LauncherTests(unittest.TestCase):
    def invoke(self, *args: str, state: str = "offline", dry_run: bool = True):
        with tempfile.TemporaryDirectory(prefix="qwen 8b ") as temp:
            root = Path(temp)
            server = root / "scripts" / "server"
            server.mkdir(parents=True)
            for name in ("common.sh", "qwen3_8b_thinking.sh", "runs_qwen3_8b_thinking.txt", "runs.txt"):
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
            tmux = root / "conda" / "bin" / "tmux"
            tmux.parent.mkdir(parents=True)
            tmux.write_text('#!/bin/sh\n[ "$1" != has-session ]\n')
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
    name = "Qwen/Qwen3-4B" if state == "wrong_model" else "Qwen/Qwen3-8B"
    print(json.dumps({"data": [{"id": name}]}))
''')
            curl.chmod(0o755)
            request_path = root / "request.json"
            env = {
                **os.environ,
                "PATH": str(binary) + os.pathsep + os.environ["PATH"],
                "CONDA_HOME": str(root / "conda"), "VLLM_PREFIX": str(root / "vllm"),
                "VO_VENV": str(root / "vo"), "DRY_RUN": "1" if dry_run else "0",
                "CONFIG": "configs/experiment.yaml", "VO_NUM_THREADS": "4",
                "QWEN3_8B_PORT": "8001", "QWEN3_8B_MAX_MODEL_LEN": "40960",
                "QWEN3_TEST_ENDPOINT_STATE": state, "QWEN3_TEST_REQUEST": str(request_path),
            }
            result = subprocess.run(["bash", str(server / "qwen3_8b_thinking.sh"), *args],
                                    cwd=root, env=env, capture_output=True, text=True, check=False)
            request = json.loads(request_path.read_text()) if request_path.exists() else None
            return result, request

    def test_dry_launch_selects_8b_template_parser_endpoint_and_resume_fraction(self):
        result, _ = self.invoke("resume", "harp", "0", "0.25", "--extend-epochs", "20")
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in ("serve Qwen/Qwen3-8B", "--reasoning-parser qwen3", "--port 8001",
                         "--max-model-len 40960", "--revision b968826d9c46dd6066d109eabc6255188de91218",
                         "qwen3_8b_thinking.jinja", "vllm_qwen3_8b_thinking",
                         "QWEN3_8B_API_BASE=http://localhost:8001/v1", "--model qwen3_8b_thinking",
                         "--validation-fraction 0.25", "--extend-epochs 20"):
            self.assertIn(expected, result.stdout)
        self.assertNotIn("Qwen/Qwen3-4B", result.stdout)
        self.assertNotIn("qwen3_no_think.jinja", result.stdout)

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


if __name__ == "__main__":
    unittest.main()
