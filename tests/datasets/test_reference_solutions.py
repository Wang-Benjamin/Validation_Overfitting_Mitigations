"""HARP reference solutions: training-only proposer data that never reaches a solver prompt."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest

from fakes import _fixture_rows
from validation_overfitting.datasets import load_dataset_bundle
from validation_overfitting.datasets.base import reference_solution
from validation_overfitting.evaluation.evaluate import evaluate_pass
from validation_overfitting.llm.solver import Solver
from validation_overfitting.optimization.loop import RunSpec, run_experiment
from validation_overfitting.results.store import RunStore

MARKER = "SOLUTION-MARKER"


def _rows(marker: str = MARKER) -> list[dict]:
    rows = _fixture_rows()
    for index, row in enumerate(rows):
        row["solution_1"] = f"{marker}-{index}-first: add the numbers, so the sum is boxed."
        row["solution_2"] = f"{marker}-{index}-second: an alternative method."
    return rows


def _load(marker: str = MARKER):
    return load_dataset_bundle("harp", 0, rows_by_split={"raw": _rows(marker)}, split_seed=0)


def _assert_no_marker(test: unittest.TestCase, payload: object, where: str) -> None:
    text = json.dumps(payload, default=str)
    test.assertNotIn(MARKER, text, f"a reference solution reached {where}")


class RecordingSolver:
    """A plain solver that records every input it receives."""

    def __init__(self) -> None:
        self.inputs: list[tuple[str, str, str]] = []

    def solve(self, task: str, skill: str, domain: str) -> str:
        self.inputs.append((task, skill, domain))
        return "\\boxed{0}"


class RecordingProposer:
    def __init__(self) -> None:
        self.records: list[list[dict]] = []

    def propose(self, skill, records, count, domain):
        self.records.append(records)
        return ["first candidate skill", "second candidate skill"][:count]


class ReferenceSolutionTests(unittest.TestCase):
    def test_only_training_examples_keep_their_solutions_in_order(self):
        bundle = _load()
        self.assertTrue(all(MARKER in reference_solution(example) for example in bundle.train))
        self.assertTrue(all(reference_solution(example).endswith("boxed.") for example in bundle.train))
        first = bundle.train[0].private_metadata["reference_solutions"]
        self.assertEqual(len(first), 2)
        self.assertIn("-first:", first[0])
        for example in bundle.validation + bundle.test:
            self.assertEqual(dict(example.private_metadata), {})
            self.assertEqual(reference_solution(example), "")
            self.assertNotIn(MARKER, example.task)

    def test_solutions_do_not_change_split_hashes_or_the_manifest(self):
        with_one, with_other = _load("ONE"), _load("OTHER")
        self.assertEqual(with_one.split_hashes, with_other.split_hashes)
        self.assertEqual(with_one.manifest(), with_other.manifest())
        _assert_no_marker(self, _load().manifest(), "the dataset manifest")
        self.assertNotIn(MARKER, repr(_load().train[0]))

    def test_plain_solver_inputs_never_contain_a_solution(self):
        bundle = _load()
        solver = RecordingSolver()
        evaluate_pass(bundle.train, solver=solver, skill="a skill", answer_log=None)
        self.assertEqual(len(solver.inputs), len(bundle.train))
        _assert_no_marker(self, solver.inputs, "a solver prompt")

    @unittest.skipUnless(importlib.util.find_spec("dspy"), "needs DSPy")
    def test_dspy_solver_prompts_never_contain_a_solution(self):
        from dspy.utils import DummyLM

        bundle = _load()
        lm = DummyLM([{"reasoning": "Work.", "answer": "\\boxed{0}"}] * len(bundle.train))
        evaluate_pass(bundle.train, solver=Solver(lm=lm), skill="a skill", answer_log=None)
        self.assertEqual(len(lm.history), len(bundle.train))
        _assert_no_marker(self, [entry["messages"] for entry in lm.history], "a DSPy solver prompt")

    def test_a_full_epoch_sends_no_solution_to_the_solver_or_the_v1_proposer(self):
        bundle = _load()
        solver, proposer = RecordingSolver(), RecordingProposer()
        with tempfile.TemporaryDirectory() as temp:
            run_experiment(
                bundle, solver=solver, proposer=proposer, store=RunStore(temp),
                spec=RunSpec(model="m", dataset="harp", seed=0, validation_fraction=1.0, epochs=1, candidate_count=2),
                candidate_test_examples="all",
            )
        self.assertTrue(solver.inputs and proposer.records)
        _assert_no_marker(self, solver.inputs, "a solver prompt")
        # The error_grounded_v1 proposer keeps its original inputs.
        _assert_no_marker(self, proposer.records, "the error_grounded_v1 proposer")


if __name__ == "__main__":
    unittest.main()
