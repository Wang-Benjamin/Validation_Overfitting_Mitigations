"""Every candidate scored on a fixed test subset, recorded but never used for selection."""

from __future__ import annotations

from collections import Counter
import inspect
import json
import tempfile
import unittest
from unittest.mock import patch

from fakes import RIGHT, WRONG
from validation_overfitting.datasets.base import DatasetBundle, Example
from validation_overfitting.datasets.splits import candidate_test_subset
from validation_overfitting.evaluation.metrics import rank_of, spearman
from validation_overfitting.optimization.acceptance import AcceptanceRule
from validation_overfitting.optimization.loop import RunSpec, run_experiment
from validation_overfitting.results.aggregate import aggregate_runs
from validation_overfitting.results.store import RunStore


def _question(split: str, index: int, level: int = 1) -> Example:
    return Example(f"{split}-{index}", "harp", f"{split}-{index}: compute", {"format": "expression", "answer": "$1$"},
                   category=f"level_{level}/algebra")


BUNDLE = DatasetBundle(
    name="harp",
    train=(_question("train", 0),),
    validation=tuple(_question("validation", index) for index in range(6)),
    test=tuple(_question("test", index, level=1 + index % 2) for index in range(8)),
    revision="fixture",
    seed=0,
)


class Solver:
    """Validation follows the skill's quality; test answers come from ``test_policy``."""

    def __init__(self, test_policy):
        self.test_policy = test_policy
        self.calls: Counter = Counter()

    def solve(self, task, skill, domain):
        name = task.split(":")[0]
        self.calls[(name.split("-")[0], skill)] += 1
        split, index = name.split("-")
        if split == "validation":
            quality = {"": 1, "good": 4, "okay": 2, "bad": 0}.get(skill.split()[0] if skill else "", 0)
            return RIGHT if int(index) < quality else WRONG
        if split == "test":
            return RIGHT if self.test_policy(skill, int(index)) else WRONG
        return WRONG


class Proposer:
    def propose(self, skill, records, count, domain):
        first = ["bad skill", "good skill", "okay skill"]
        return (first if not skill else ["bad again", "okay again", "worse again"])[:count]


SPEC = RunSpec(model="m", dataset="harp", seed=0, validation_fraction=1.0, epochs=2, candidate_count=3)


def _run(temp, test_policy, subset=4, **kwargs):
    store = RunStore(temp)
    solver = Solver(test_policy)
    spec = RunSpec(**{**SPEC.__dict__, **kwargs})
    run_experiment(BUNDLE, solver=solver, proposer=Proposer(), store=store, spec=spec, candidate_test_examples=subset)
    return store, solver


class SubsetTests(unittest.TestCase):
    def test_subset_is_fixed_by_split_seed_and_stratified_by_level(self):
        subset = candidate_test_subset(BUNDLE.test, 4, split_seed=0)
        self.assertEqual(Counter(e.category.split("/")[0] for e in subset), {"level_1": 2, "level_2": 2})
        self.assertEqual(subset, candidate_test_subset(BUNDLE.test, 4, split_seed=0))
        self.assertEqual([e.id for e in subset], [e.id for e in BUNDLE.test if e in subset])
        others = {tuple(e.id for e in candidate_test_subset(BUNDLE.test, 4, split_seed=s)) for s in range(1, 6)}
        self.assertGreater(len(others), 1)
        self.assertEqual(candidate_test_subset(BUNDLE.test, 0, 0), ())
        self.assertEqual(candidate_test_subset(BUNDLE.test, "all", 0), BUNDLE.test)
        self.assertEqual(candidate_test_subset(BUNDLE.test, 300, 0), BUNDLE.test)
        with self.assertRaises(ValueError):
            candidate_test_subset(BUNDLE.test, -1, 0)

    def test_candidates_record_subset_scores_and_the_accepted_one_reuses_its_answers(self):
        with tempfile.TemporaryDirectory() as temp:
            store, solver = _run(temp, lambda skill, index: "good" in skill and index < 6, epochs=1)
            candidates = [e for e in store.load_history() if e["record_type"] == "candidate"]
            self.assertEqual([e["test_subset_size"] for e in candidates], [4, 4, 4])
            self.assertEqual(candidates[1]["test_subset_accuracy"], 1.0)
            self.assertEqual(candidates[1]["test_subset_predictions_path"], "test/epoch_001_candidate_01.jsonl")
            self.assertEqual(len(store.load_predictions("test", 1, candidate_index=1)), 4)
            epoch = next(e for e in store.load_history() if e["record_type"] == "epoch")
            self.assertEqual((epoch["accepted"], epoch["selected_candidate"]), (True, 1))
            # The accepted skill answered each of the 8 test questions once: 4 in its subset pass, 4 after.
            self.assertEqual(solver.calls[("test", "good skill")], 8)
            self.assertEqual(epoch["test_accuracy"], 6 / 8)
            self.assertIn("candidate_tests", epoch["timing_s"])


class AcceptanceNeverReadsTestScoresTests(unittest.TestCase):
    def test_acceptance_rule_takes_validation_scores_only(self):
        parameters = list(inspect.signature(AcceptanceRule.decide).parameters)
        self.assertEqual(parameters, ["self", "candidate_validation", "incumbent_validation"])

    def test_rule_receives_exactly_the_candidates_validation_accuracies(self):
        seen = []
        original = AcceptanceRule.decide

        def spy(rule, candidate_validation, incumbent_validation):
            seen.append((list(candidate_validation), incumbent_validation))
            return original(rule, candidate_validation, incumbent_validation)

        with tempfile.TemporaryDirectory() as temp, patch.object(AcceptanceRule, "decide", spy):
            store, _ = _run(temp, lambda skill, index: True, subset="all")
            history = store.load_history()
        for epoch, (scores, _) in enumerate(seen, start=1):
            events = [e for e in history if e["record_type"] == "candidate" and e["epoch"] == epoch]
            self.assertEqual(scores, [e["validation_accuracy"] for e in events])
            self.assertNotEqual(scores, [e["test_subset_accuracy"] for e in events])

    def test_runs_that_differ_only_on_test_make_the_same_decisions(self):
        decisions = []
        for test_policy in (lambda skill, index: True, lambda skill, index: False,
                            lambda skill, index: "bad" in skill):
            with tempfile.TemporaryDirectory() as temp:
                store, _ = _run(temp, test_policy, subset="all")
                history = store.load_history()
            decisions.append([
                (e["epoch"], e["selected_candidate"], e["accepted"], e["skill_version"], e["validation_accuracy"])
                for e in history if e["record_type"] == "epoch"
            ])
        self.assertEqual(decisions[0], decisions[1])
        self.assertEqual(decisions[0], decisions[2])


class AnalysisTests(unittest.TestCase):
    def test_spearman_and_rank(self):
        self.assertAlmostEqual(spearman([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3], [30, 20, 10]), -1.0)
        self.assertIsNone(spearman([1, 1, 1], [1, 2, 3]))
        self.assertEqual(rank_of([0.9, 0.5, 0.7], 0), 1.0)
        self.assertEqual(rank_of([0.5, 0.5, 0.7], 0), 2.5)

    def test_aggregate_reports_correlation_and_selected_rank(self):
        with tempfile.TemporaryDirectory() as temp:
            run_dir = f"{temp}/harp/greedy/m/val_10000/seed_0"
            store = RunStore(run_dir)
            solver = Solver(lambda skill, index: ("good" in skill and index < 6) or ("okay" in skill and index < 3))
            run_experiment(BUNDLE, solver=solver, proposer=Proposer(), store=store, spec=SPEC, candidate_test_examples="all")
            report = json.loads(aggregate_runs(temp, categories=lambda store: None)[0].read_text())
        analysis = report["fractions"]["1"]["candidate_test_subset"]
        self.assertEqual((analysis["epochs"], analysis["candidates"]), (2, 6))
        self.assertGreater(analysis["spearman_pooled"], 0.5)
        self.assertEqual(analysis["selected_test_rank"]["n"], 2)
        self.assertEqual(analysis["selected_test_rank_counts"]["1"], 2)


if __name__ == "__main__":
    unittest.main()
