"""Domain graders with an isolated, batched BigCodeBench harness adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Protocol, Sequence

from .data import Example


class GraderExecutionError(RuntimeError):
    """A grader failed, so the run must checkpoint rather than count a wrong answer."""


@dataclass(frozen=True)
class GradeResult:
    correct: bool
    details: Mapping[str, Any] = field(default_factory=dict)


class CodeGrader(Protocol):
    def grade_many(self, examples: Sequence[Example], predictions: Sequence[str]) -> list[GradeResult]: ...


def grade(example: Example, prediction: str, *, code_grader: CodeGrader | None = None) -> GradeResult:
    return grade_many((example,), (prediction,), code_grader=code_grader)[0]


def grade_many(
    examples: Sequence[Example],
    predictions: Sequence[str],
    *,
    code_grader: CodeGrader | None = None,
) -> list[GradeResult]:
    """Grade one homogeneous batch, preserving input order.

    For code tasks, pass a sandboxed ``CodeGrader``.  The default deliberately
    cannot execute generated Python on the host.
    """

    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must have equal lengths")
    if not examples:
        return []
    domains = {example.domain for example in examples}
    if len(domains) != 1:
        raise ValueError("grade_many accepts one domain at a time")
    domain = domains.pop()
    if domain == "math":
        return [_grade_math(example, prediction) for example, prediction in zip(examples, predictions)]
    if domain == "mmlu_pro":
        return [_grade_mmlu(example, prediction) for example, prediction in zip(examples, predictions)]
    if domain == "bigcodebench":
        if code_grader is None:
            raise GraderExecutionError("BigCodeBench requires a sandboxed CodeGrader")
        return code_grader.grade_many(examples, predictions)
    raise ValueError(f"unsupported domain: {domain!r}")


def extract_last_boxed(text: str) -> str | None:
    """Extract the final ``\\boxed{...}`` / ``\\fbox{...}`` expression.

    Braced forms are matched with balanced braces. A few MATH reference
    solutions write ``\\boxed 9`` without braces; as in the original MATH
    evaluation code, that answer runs to the next ``$``.
    """

    matches = list(re.finditer(r"\\(?:boxed|fbox)(?![A-Za-z])", text))
    for match in reversed(matches):
        rest = text[match.end():]
        stripped = rest.lstrip()
        if stripped.startswith("{"):
            start = match.end() + (len(rest) - len(stripped)) + 1
            depth = 1
            for index in range(start, len(text)):
                if text[index] == "{" and (index == 0 or text[index - 1] != "\\"):
                    depth += 1
                elif text[index] == "}" and (index == 0 or text[index - 1] != "\\"):
                    depth -= 1
                    if depth == 0:
                        return text[start:index].strip()
        elif rest[:1].isspace():
            answer = stripped.split("$", 1)[0].strip()
            if answer:
                return answer
    return None


def _grade_math(example: Example, prediction: str) -> GradeResult:
    solution = example.grading_payload.get("solution")
    if not isinstance(solution, str):
        raise GraderExecutionError(f"MATH example {example.id} lacks a reference solution")
    gold = extract_last_boxed(solution)
    if gold is None:
        raise GraderExecutionError(f"MATH example {example.id} has no boxed reference answer")
    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    except ImportError as exc:
        raise GraderExecutionError("install math-verify[antlr4_13_2] for MATH grading") from exc
    try:
        gold_parsed = parse(f"${gold}$", extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
        answer_parsed = parse(
            prediction,
            extraction_config=[LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()],
        )
        if not gold_parsed:
            raise GraderExecutionError(f"MATH reference answer could not be parsed: {example.id}")
        correct = bool(answer_parsed and verify(gold_parsed, answer_parsed))
    except GraderExecutionError:
        raise
    except Exception as exc:
        raise GraderExecutionError(f"MATH verifier failed on {example.id}: {exc}") from exc
    return GradeResult(
        correct=correct,
        details={
            "grader": "math-verify",
            "gold_answer": gold,
            "parsed_gold": [str(value) for value in gold_parsed],
            "parsed_prediction": [str(value) for value in answer_parsed],
        },
    )


def _grade_mmlu(example: Example, prediction: str) -> GradeResult:
    answer = example.grading_payload.get("answer")
    if not isinstance(answer, str) or len(answer) != 1:
        raise GraderExecutionError(f"MMLU-Pro example {example.id} has no valid answer key")
    n_options = example.grading_payload.get("options_count")
    if not isinstance(n_options, int) or n_options <= 0:
        raise GraderExecutionError(f"MMLU-Pro example {example.id} has invalid options_count")
    valid_choices = example.grading_payload.get("valid_choices")
    if valid_choices is None:
        valid_choices = [chr(ord("A") + index) for index in range(n_options)]
    if not isinstance(valid_choices, (list, tuple)) or not valid_choices or any(
        not isinstance(choice, str) or len(choice) != 1 for choice in valid_choices
    ):
        raise GraderExecutionError(f"MMLU-Pro example {example.id} has invalid valid_choices")
    selected = _extract_choice(prediction, "".join(valid_choices))
    return GradeResult(
        correct=selected == answer,
        details={"grader": "exact-choice", "gold_answer": answer, "selected_answer": selected},
    )


def _extract_choice(prediction: str, choices: str) -> str | None:
    text = prediction.strip().upper()
    if text in choices:
        return text
    # Prefer an explicit final answer; otherwise only accept a single isolated
    # letter in the entire response, avoiding a guess from ambiguous reasoning.
    finals = re.findall(rf"(?:FINAL\s+ANSWER|ANSWER)\s*(?:IS|:)\s*\(?([{choices}])\)?(?=\W|$)", text)
    if finals:
        return finals[-1]
    isolated = re.findall(rf"(?<![A-Z])([{choices}])(?![A-Z])", text)
    return isolated[0] if len(isolated) == 1 else None


def strip_code_fence(prediction: str) -> str:
    """Remove a single outer Markdown fence; keep the submitted code otherwise."""

    match = re.fullmatch(r"\s*```(?:python|py)?\s*\n(.*?)\n```\s*", prediction, re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else prediction


class DockerBigCodeBenchGrader:
    """Run the official BigCodeBench evaluator in a resource-limited Docker container.

    The image should be a digest-pinned copy of the official evaluate image and
    contain the same BigCodeBench evaluator version as the experiment record.
    The evaluator receives the pinned dataset rows through its supported
    ``BIGCODEBENCH_OVERRIDE_PATH`` hook, so it needs no network or Hugging Face
    cache inside the container.  The generated code is never executed by this
    Python process.
    """

    def __init__(
        self,
        image: str,
        *,
        docker_binary: str = "docker",
        hf_cache_dir: str | Path | None = None,
        timeout_seconds: int = 7200,
        memory: str = "16g",
        cpus: int = 4,
        parallel: int = 4,
    ) -> None:
        if not image:
            raise ValueError("a BigCodeBench evaluator image is required")
        if timeout_seconds <= 0 or cpus <= 0 or parallel <= 0:
            raise ValueError("timeout_seconds, cpus, and parallel must be positive")
        self.image = image
        self.docker_binary = docker_binary
        # Kept for callers that already pass the old cache option. The evaluator
        # now receives exact source rows via BIGCODEBENCH_OVERRIDE_PATH instead.
        self.hf_cache_dir = Path(hf_cache_dir).expanduser().resolve() if hf_cache_dir else None
        self.timeout_seconds = timeout_seconds
        self.memory = memory
        self.cpus = cpus
        self.parallel = parallel

    def preflight(self) -> None:
        """Confirm Docker and the configured image before any model calls."""

        if shutil.which(self.docker_binary) is None:
            raise GraderExecutionError(f"Docker executable {self.docker_binary!r} was not found")
        try:
            result = subprocess.run(
                [self.docker_binary, "image", "inspect", self.image],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise GraderExecutionError(f"Cannot inspect BigCodeBench image: {exc}") from exc
        if result.returncode != 0:
            raise GraderExecutionError(
                f"BigCodeBench evaluator image is unavailable: {(result.stderr or result.stdout)[-1000:]}"
            )

    def grade_many(self, examples: Sequence[Example], predictions: Sequence[str]) -> list[GradeResult]:
        if len(examples) != len(predictions):
            raise ValueError("examples and predictions must have equal lengths")
        if not examples:
            return []
        if any(example.domain != "bigcodebench" for example in examples):
            raise ValueError("DockerBigCodeBenchGrader accepts only BigCodeBench examples")
        ids = [example.id for example in examples]
        if len(set(ids)) != len(ids):
            raise ValueError("BigCodeBench batch contains duplicate task IDs")
        versions = {example.grading_payload.get("dataset_version") for example in examples}
        if len(versions) != 1:
            raise ValueError("BigCodeBench batch contains multiple dataset versions")
        with tempfile.TemporaryDirectory(prefix="bigcodebench-grade-") as temp:
            workdir = Path(temp)
            samples = workdir / "samples.jsonl"
            problems = workdir / "problems.jsonl"
            with samples.open("w", encoding="utf-8") as handle:
                for example, prediction in zip(examples, predictions):
                    handle.write(json.dumps({"task_id": example.id, "solution": strip_code_fence(prediction)}, ensure_ascii=False) + "\n")
            with problems.open("w", encoding="utf-8") as handle:
                for example in examples:
                    problem = example.grading_payload.get("problem")
                    if not isinstance(problem, dict) or problem.get("task_id") != example.id:
                        raise GraderExecutionError(f"BigCodeBench {example.id} lacks its pinned source row")
                    required = ("complete_prompt", "instruct_prompt", "canonical_solution", "code_prompt", "test", "entry_point")
                    if any(key not in problem for key in required):
                        raise GraderExecutionError(f"BigCodeBench {example.id} source row is incomplete")
                    # Ground-truth execution is disabled, and the reference
                    # implementation is unnecessary for model-output grading.
                    # Preserve the schema without exposing its code in Docker.
                    restricted_problem = {**problem, "canonical_solution": ""}
                    handle.write(json.dumps(restricted_problem, ensure_ascii=False) + "\n")
            cmd = self._docker_command(workdir, ids)
            try:
                completed = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_seconds, check=False)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise GraderExecutionError(f"BigCodeBench Docker execution failed: {exc}") from exc
            if completed.returncode != 0:
                tail = (completed.stderr or completed.stdout)[-3000:]
                raise GraderExecutionError(f"BigCodeBench evaluator exited {completed.returncode}: {tail}")
            results_path = workdir / "samples_eval_results.json"
            if not results_path.is_file():
                raise GraderExecutionError("BigCodeBench evaluator did not write samples_eval_results.json")
            try:
                results = json.loads(results_path.read_text(encoding="utf-8"))["eval"]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise GraderExecutionError(f"BigCodeBench results are invalid: {exc}") from exc
            if not isinstance(results, dict) or set(results) != set(ids):
                raise GraderExecutionError("BigCodeBench results do not match submitted task IDs")
            grades: list[GradeResult] = []
            for task_id in ids:
                entries = results[task_id]
                if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
                    raise GraderExecutionError(f"BigCodeBench result for {task_id} is malformed")
                result = entries[0]
                status = result.get("status")
                if not isinstance(status, str):
                    raise GraderExecutionError(f"BigCodeBench result for {task_id} lacks status")
                grades.append(
                    GradeResult(
                        correct=status == "pass",
                        details={
                            "grader": "bigcodebench-official-docker",
                            "status": status,
                            "test_details": result.get("details"),
                            "image": self.image,
                        },
                    )
                )
            return grades

    def _docker_command(self, workdir: Path, ids: Sequence[str]) -> list[str]:
        user_args = (
            ["--user", f"{os.getuid()}:{os.getgid()}"]
            if hasattr(os, "getuid") and hasattr(os, "getgid")
            else []
        )
        return [
            self.docker_binary,
            "run", "--rm", "--network", "none", "--read-only",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "512", "--memory", self.memory, "--cpus", str(self.cpus),
            *user_args,
            "--tmpfs", "/tmp:rw,nosuid,size=2g,mode=1777",
            "--mount", f"type=bind,src={workdir},dst=/app,rw",
            "--env", "BIGCODEBENCH_OVERRIDE_PATH=/app/problems.jsonl",
            "--env", "HOME=/tmp", "--env", "XDG_CACHE_HOME=/tmp/bigcodebench-cache",
            "--env", "HF_HUB_OFFLINE=1", "--env", "HF_DATASETS_OFFLINE=1",
            self.image,
            "--execution", "local", "--split", "instruct", "--subset", "full",
            "--samples", "/app/samples.jsonl", "--selective_evaluate", ",".join(ids),
            "--pass_k", "1", "--parallel", str(self.parallel),
            "--no_gt", "--save_pass_rate", "False",
        ]
