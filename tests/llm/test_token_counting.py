"""LM token counting and the vLLM throughput measurement, without a model server."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

from fakes import RIGHT, WRONG, _example
from validation_overfitting.llm.client import (
    TokenCounter, lm_response_diagnostic, lm_tokens, make_dspy_lm, token_delta,
)


def _load_script():
    path = Path(__file__).resolve().parents[2] / "scripts" / "analysis" / "vllm_throughput.py"
    spec = importlib.util.spec_from_file_location("vllm_throughput", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TokenCountingTests(unittest.TestCase):
    def test_counter_is_thread_safe_and_reads_mappings_or_objects(self):
        counter = TokenCounter()

        def add_many():
            for _ in range(500):
                counter.add({"prompt_tokens": 2, "completion_tokens": 3})
                counter.add(SimpleNamespace(prompt_tokens=1, completion_tokens=None))

        threads = [threading.Thread(target=add_many) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(counter.snapshot(), {"calls": 4000, "prompt_tokens": 6000, "completion_tokens": 6000})
        self.assertEqual(token_delta({"calls": 5, "prompt_tokens": 9}, {"calls": 2, "prompt_tokens": 4}),
                         {"calls": 3, "prompt_tokens": 5})

    def test_dspy_lm_counts_each_response(self):
        class FakeLM:  # stands in for dspy.LM, whose forward returns a response with usage
            def __init__(self, model, **kwargs):
                self.model = model

            def forward(self, prompt=None, messages=None, **kwargs):
                return SimpleNamespace(
                    usage={"prompt_tokens": 7, "completion_tokens": 11},
                    choices=[SimpleNamespace(
                        finish_reason="length",
                        message=SimpleNamespace(content="x" * 500),
                    )],
                )

            def update_history(self, entry):
                pass

        with patch.dict(sys.modules, {"dspy": SimpleNamespace(LM=FakeLM)}):
            lm = make_dspy_lm("openai/Qwen/Qwen3-4B", "http://localhost:8000/v1", "local")
            lm.forward(messages=[{"role": "user", "content": "hi"}])
        self.assertIsInstance(lm, FakeLM)
        self.assertEqual(lm_tokens(SimpleNamespace(lm=lm)), {"calls": 1, "prompt_tokens": 7, "completion_tokens": 11})
        diagnostic = lm_response_diagnostic(lm)
        self.assertEqual(diagnostic["finish_reason"], "length")
        self.assertEqual(diagnostic["completion_tokens"], 11)
        self.assertEqual(diagnostic["content_chars"], 500)
        self.assertEqual(diagnostic["content_head"], "x" * 160)
        self.assertEqual(diagnostic["content_tail"], "x" * 160)
        lm.update_history({
            "response": SimpleNamespace(
                choices=[SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content="new response")
                )]
            ),
            "usage": {"completion_tokens": 3},
        })
        self.assertEqual(lm_response_diagnostic(lm)["content_head"], "new response")
        self.assertEqual(lm_response_diagnostic(lm)["completion_tokens"], 3)
        self.assertIsNone(lm_tokens(SimpleNamespace(lm=object())))


class ThroughputTests(unittest.TestCase):
    def test_measure_reports_tokens_per_second_and_accuracy(self):
        counter = TokenCounter()

        class Solver:
            def solve(self, task, skill, domain):
                counter.add({"prompt_tokens": 100, "completion_tokens": 20})
                return RIGHT if task.startswith("validation-0") else WRONG

        questions = [_example("validation", index) for index in range(4)]
        result = _load_script().measure(questions, Solver(), counter)
        self.assertEqual((result["questions"], result["calls"], result["completion_tokens"]), (4, 4, 80))
        self.assertEqual(result["accuracy"], 0.25)
        self.assertGreater(result["output_tokens_per_s"], 0)


if __name__ == "__main__":
    unittest.main()
