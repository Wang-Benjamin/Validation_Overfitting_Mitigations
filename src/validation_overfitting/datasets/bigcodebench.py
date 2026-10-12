"""BigCodeBench-Instruct: seeded 70/15/15 repartition and sandboxed Docker grading."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

from ..evaluation.types import CodeGrader, GradeResult, GraderExecutionError
from .base import DatasetBundle, Example
from .hub import _hf_loader, _required_text
from .splits import _deduplicate_examples, _random_70_15_15


BIGCODE_REPO = "bigcode/bigcodebench"


INSTRUCTION = (
    "Return a self-contained Python script defining task_func with the "
    "parameters required by the task and any needed imports. Output code "
    "only, without Markdown fences."
)


def _load_bigcode_rows(rows: Mapping[str, Any] | None, revision: str, version: str) -> Sequence[Mapping[str, Any]]:
    if rows is not None:
        for key in (version, "all", "train"):
            if key in rows:
                return rows[key]
        raise ValueError(f"BigCodeBench fixture needs {version!r}, 'all', or 'train' rows")
    return _hf_loader()(BIGCODE_REPO, split=version, revision=revision)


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


class BigCodeBenchDataset:
    """BigCodeBench instruct prompts; grading needs a sandboxed ``CodeGrader``."""

    name = "bigcodebench"
    instruction = INSTRUCTION
    repo = BIGCODE_REPO
    default_revision = None

    def load(
        self,
        seed: int,
        *,
        revision: str,
        rows_by_split: Mapping[str, Any] | None = None,
        bigcode_version: str = "v0.1.4",
        **options: Any,
    ) -> DatasetBundle:
        dataset, repo, pinned_revision = self.name, self.repo, revision
        rows = _load_bigcode_rows(rows_by_split, pinned_revision, bigcode_version)
        examples = [
            Example(
                id=_required_text(row, "task_id"),
                domain="bigcodebench",
                task=_required_text(row, "instruct_prompt"),
                grading_payload={
                    # The official evaluator supports BIGCODEBENCH_OVERRIDE_PATH.
                    # Preserve the exact pinned problem for an offline container.
                    "problem": dict(row),
                    "dataset_version": bigcode_version,
                },
            )
            for row in rows
        ]
        examples, dropped_ids = _deduplicate_examples(examples)
        train, validation, test = _random_70_15_15(examples, seed)
        bundle = DatasetBundle(
            name=dataset,
            train=train,
            validation=validation,
            test=test,
            revision=pinned_revision,
            seed=seed,
            metadata={
                "source_repo": repo,
                "dataset_version": bigcode_version,
                "format": "instruct",
                "deduplicated_count": len(dropped_ids),
                "dropped_duplicate_ids": dropped_ids,
            },
        )
        return bundle

    def grade(
        self,
        examples: Sequence[Example],
        predictions: Sequence[str],
        *,
        code_grader: CodeGrader | None = None,
    ) -> list[GradeResult]:
        if code_grader is None:
            raise GraderExecutionError("BigCodeBench requires a sandboxed CodeGrader")
        return code_grader.grade_many(examples, predictions)
