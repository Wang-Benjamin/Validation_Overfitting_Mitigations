"""Byte-level regression check for run files unaffected by baseline placement.

Two small HARP-style runs (validation fractions 0.5 and 1.0) go through
``run_configured`` with fake models: epoch 1 accepts a candidate, epoch 2
rejects all four. One variant uses the plain solve-then-grade path, the other
the DSPy evaluation path. Stable files match ``golden_hashes.json``. Baseline
files and the metadata that references them change with the new per-fraction
baseline and are checked by ``test_shared_baseline``.
Set ``VO_UPDATE_GOLDEN=1`` to re-record all hashes when dependencies are available.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fakes import FakeDSPyEvaluate, FakeDSPyExample, FakeSolver, _example

from validation_overfitting.pipeline import run_configured
from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.datasets.base import DatasetBundle


GOLDEN_PATH = Path(__file__).with_name("golden_hashes.json")


class FourCandidateProposer:
    """Offers the improving skill only while the incumbent is still empty.

    One proposer serves every validation fraction of a model, so the choice
    depends on the incumbent skill rather than on a call count.
    """

    def propose(self, skill: str, records: list[dict], count: int, domain: str) -> list[str]:
        first = "improved" if skill == "" else "tie"
        return [first, "worse", "worse-2", "worse-3"][:count]


class FakeDSPySkillSolver:
    """Answers like ``FakeSolver`` but only through a skill-bound program."""

    supports_dspy_evaluation = True

    def program_for(self, skill: str, domain: str):
        answers = FakeSolver()

        def program(**kwargs):
            return SimpleNamespace(answer=answers.solve(kwargs["task"], skill, domain))

        return program

    def solve(self, task: str, skill: str, domain: str) -> str:
        raise AssertionError("DSPy evaluation should call the bound program")


def _bundle() -> DatasetBundle:
    return DatasetBundle(
        name="harp",
        train=tuple(_example("train", index) for index in range(4)),
        validation=tuple(_example("validation", index) for index in range(4)),
        test=(_example("test", 0), _example("test", 1)),
        revision="fixture",
        seed=0,
    )


def _config(output_dir: str) -> ExperimentConfig:
    return ExperimentConfig(
        models=(ModelConfig(name="fixture", model="openai/fake", api_base="http://fake"),),
        datasets=(DatasetConfig(name="harp"),),
        epochs=2,
        seeds=(0,),
        validation_fractions=(0.5, 1.0),
        candidate_count=4,
        output_dir=output_dir,
        train_examples=2,
        train_sampling="per_epoch",
    )


def _file_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _stable_hashes(hashes: dict[str, str]) -> dict[str, str]:
    """Keep artifacts whose bytes must survive a change in baseline location."""

    metadata = {"config.json", "manifest.json", "metrics/baseline.json",
                "metrics/history.jsonl", "metrics/run_summary.json"}
    return {
        path: digest for path, digest in hashes.items()
        if "/baseline/" not in path and not any(path.endswith("/" + name) for name in metadata)
    }


def _run_variant(solver_factory) -> tuple[dict[str, str], list[dict]]:
    with tempfile.TemporaryDirectory() as temp:
        ticks = itertools.count()
        with (
            # Stage timings in history.jsonl must not vary between runs.
            patch("validation_overfitting.optimization.loop._clock", side_effect=lambda: float(next(ticks))),
            patch("validation_overfitting.pipeline.load_dataset_bundle", return_value=_bundle()),
            patch("validation_overfitting.pipeline.make_dspy_lm", return_value=object()),
            patch("validation_overfitting.pipeline.Solver", side_effect=lambda **kwargs: solver_factory()),
            patch(
                "validation_overfitting.pipeline.SkillProposer",
                side_effect=lambda **kwargs: FourCandidateProposer(),
            ),
        ):
            results = run_configured(_config(temp), plot=False)
        for result in results:
            result.pop("run_dir")
        return _file_hashes(Path(temp)), results


class GoldenRunTests(unittest.TestCase):
    def _check(self, variant: str, hashes: dict[str, str], results: list[dict]) -> None:
        golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8")) if GOLDEN_PATH.exists() else {}
        if os.environ.get("VO_UPDATE_GOLDEN") == "1":
            golden[variant] = hashes
            GOLDEN_PATH.write_text(json.dumps(golden, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.assertIn(variant, golden, "no golden hashes recorded; run with VO_UPDATE_GOLDEN=1")
        self.assertEqual(_stable_hashes(hashes), _stable_hashes(golden[variant]))
        for fraction in ("val_05000", "val_10000"):
            prefix = f"harp/greedy/fixture/{fraction}/seed_0/baseline/"
            self.assertTrue(all(prefix + name in hashes for name in
                                ("baseline.json", "validation.jsonl", "test.jsonl")))
        self.assertEqual(
            [(r["validation_fraction"], r["skill_version"], r["far_denominator"]) for r in results],
            [(0.5, 1, 1), (1.0, 1, 1)],
        )

    def test_plain_evaluation_run_files_are_unchanged(self) -> None:
        hashes, results = _run_variant(FakeSolver)
        self._check("plain", hashes, results)

    def test_dspy_evaluation_run_files_are_unchanged(self) -> None:
        FakeDSPyEvaluate.options = []
        FakeDSPyEvaluate.suppress_metric = False
        fake_dspy = SimpleNamespace(Example=FakeDSPyExample, Evaluate=FakeDSPyEvaluate)
        with patch.dict(sys.modules, {"dspy": fake_dspy}):
            hashes, results = _run_variant(FakeDSPySkillSolver)
        self.assertTrue(FakeDSPyEvaluate.options)
        self._check("dspy", hashes, results)


if __name__ == "__main__":
    unittest.main()
