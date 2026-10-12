"""Integration checks for the experiment's selection and leakage boundaries."""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from validation_overfitting.cli import estimate_configured, run_configured
from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.data import DatasetBundle, Example
from validation_overfitting.reporting import RunStore
from validation_overfitting.runner import (
    RunSpec, _training_feedback_records, run_experiment, training_subset, validation_subset,
)


def _example(split: str, index: int, answer: str = "A") -> Example:
    return Example(
        id=f"{split}-{index}",
        domain="mmlu_pro",
        task=f"{split}-{index}: choose A or B",
        grading_payload={"answer": answer, "options_count": 2},
        category="fixture",
    )


class FakeSolver:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def solve(self, task: str, skill: str, domain: str) -> str:
        self.calls.append((task, skill, domain))
        if task.startswith("validation"):
            return "A" if skill == "improved" else "B"
        if task.startswith("test"):
            return "A" if task.startswith("test-0") else "B"
        return "B"


class FakeProposer:
    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def propose(self, skill: str, records: list[dict], count: int, domain: str) -> list[str]:
        self.calls.append(records)
        if len(self.calls) == 1:
            return ["improved", "worse"]
        return ["tie", "worse"]


class RunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = DatasetBundle(
            name="mmlu_pro",
            train=(_example("train", 0), _example("train", 1)),
            validation=(_example("validation", 0), _example("validation", 1)),
            test=(_example("test", 0), _example("test", 1)),
            revision="fixture",
            seed=0,
        )

    def test_nested_validation_subsets(self) -> None:
        examples = tuple(_example("validation", index) for index in range(20))
        small = validation_subset(examples, 0.25, 7)
        medium = validation_subset(examples, 0.5, 7)
        full = validation_subset(examples, 1.0, 7)
        self.assertEqual((len(small), len(medium), len(full)), (5, 10, 20))
        self.assertEqual(small, medium[:5])
        self.assertEqual(medium, full[:10])

    def test_training_subset_modes(self) -> None:
        pool = tuple(_example("train", index) for index in range(50))
        self.assertEqual(training_subset(pool, None, seed=3, epoch=1), pool)
        self.assertEqual(training_subset(pool, 50, seed=3, epoch=1), pool)
        fixed_1 = training_subset(pool, 10, seed=3, epoch=1)
        fixed_2 = training_subset(pool, 10, seed=3, epoch=2)
        self.assertEqual(len(fixed_1), 10)
        self.assertEqual(len({ex.id for ex in fixed_1}), 10)
        self.assertEqual(fixed_1, fixed_2)
        self.assertEqual(fixed_1, training_subset(tuple(reversed(pool)), 10, seed=3, epoch=7))
        self.assertNotEqual(fixed_1, training_subset(pool, 10, seed=4, epoch=1))
        per_1 = training_subset(pool, 10, seed=3, epoch=1, mode="per_epoch")
        per_2 = training_subset(pool, 10, seed=3, epoch=2, mode="per_epoch")
        self.assertEqual(per_1, training_subset(pool, 10, seed=3, epoch=1, mode="per_epoch"))
        self.assertNotEqual(per_1, per_2)
        with self.assertRaises(ValueError):
            training_subset(pool, 10, seed=3, epoch=1, mode="sometimes")

    def test_sampled_training_split_feeds_only_the_sample(self) -> None:
        bundle = DatasetBundle(
            name="mmlu_pro",
            train=tuple(_example("train", index) for index in range(6)),
            validation=self.bundle.validation,
            test=self.bundle.test,
            revision="fixture",
            seed=0,
        )
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(Path(temp) / "run")
            solver = FakeSolver()
            proposer = FakeProposer()
            spec = RunSpec(
                model="fixture", dataset="mmlu_pro", seed=0, validation_fraction=1.0,
                epochs=2, candidate_count=2, train_examples=2, train_sampling="per_epoch",
            )
            run_experiment(bundle, solver=solver, proposer=proposer, store=store, spec=spec)
            self.assertEqual([len(batch) for batch in proposer.calls], [2, 2])
            train_tasks = [task for task, _, _ in solver.calls if task.startswith("train")]
            self.assertEqual(len(train_tasks), 4)
            expected = [
                training_subset(bundle.train, 2, seed=0, epoch=epoch, mode="per_epoch")
                for epoch in (1, 2)
            ]
            self.assertEqual(
                [[record["id"] for record in batch] for batch in proposer.calls],
                [[example.id for example in sample] for sample in expected],
            )
            self.assertEqual(
                store.load_manifest()["train_sampling"],
                {"examples_per_epoch": 2, "mode": "per_epoch", "pool_size": 6},
            )
            epochs = [event for event in store.load_history() if event["record_type"] == "epoch"]
            self.assertEqual([event["train_size"] for event in epochs], [2, 2])

    def test_full_split_runs_keep_their_manifest_shape(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(Path(temp) / "run")
            spec = RunSpec(model="fixture", dataset="mmlu_pro", seed=0, validation_fraction=1.0,
                           epochs=1, candidate_count=2)
            run_experiment(self.bundle, solver=FakeSolver(), proposer=FakeProposer(), store=store, spec=spec)
            self.assertNotIn("train_sampling", store.load_manifest())
            epoch = [e for e in store.load_history() if e["record_type"] == "epoch"][0]
            self.assertNotIn("train_size", epoch)

    def test_train_examples_config_validation(self) -> None:
        models = (ModelConfig(name="m", model="openai/m", api_base="http://x"),)
        datasets = (DatasetConfig(name="harp"),)
        ExperimentConfig(models=models, datasets=datasets, train_examples=1000, train_sampling="per_epoch")
        for bad in (0, -5, True, 2.5):
            with self.assertRaises(ValueError):
                ExperimentConfig(models=models, datasets=datasets, train_examples=bad)
        with self.assertRaises(ValueError):
            ExperimentConfig(models=models, datasets=datasets, train_sampling="random")

    def test_coding_test_cases_enter_feedback_after_grading(self) -> None:
        example = Example(
            id="BigCodeBench/1", domain="bigcodebench", task="Write a function",
            grading_payload={"test": "assert task_func(1) == 2"},
        )
        graded = [{"task": example.task, "answer": "def task_func(x): return 2", "correct": True, "details": {"status": "pass"}}]
        feedback = _training_feedback_records([example], graded)
        self.assertIn("test_cases", feedback[0]["details"])
        self.assertEqual(graded[0]["details"], {"status": "pass"})

    def test_acceptance_far_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(Path(temp) / "run")
            solver = FakeSolver()
            proposer = FakeProposer()
            spec = RunSpec(
                model="fixture", dataset="mmlu_pro", seed=0,
                validation_fraction=1.0, epochs=2, candidate_count=2,
            )
            result = run_experiment(
                self.bundle, solver=solver, proposer=proposer, store=store, spec=spec
            )
            epochs = [event for event in store.load_history() if event["record_type"] == "epoch"]
            self.assertEqual(len(epochs), 2)
            self.assertEqual([event["accepted"] for event in epochs], [True, False])
            self.assertEqual([event["test_evaluated"] for event in epochs], [True, False])
            self.assertEqual(result["validation_accuracy"], 1.0)
            self.assertEqual(result["test_accuracy"], 0.5)
            self.assertEqual((result["far_numerator"], result["far_denominator"]), (1, 1))
            self.assertEqual(result["far_rate"], 1.0)
            self.assertEqual(store.load_skill(1), "improved")
            self.assertTrue(all(record["id"].startswith("train") for batch in proposer.calls for record in batch))
            self.assertEqual(len(store.load_predictions("test", 1)), 2)
            self.assertEqual(store.load_predictions("test", 2), [])

            previous_calls = len(solver.calls)
            resumed = run_experiment(
                self.bundle, solver=solver, proposer=proposer, store=store, spec=spec
            )
            self.assertEqual(len(solver.calls), previous_calls)
            self.assertEqual(resumed, result)
            self.assertEqual(len([e for e in store.load_history() if e["record_type"] == "epoch"]), 2)

    def test_no_acceptance_has_undefined_far(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            solver = FakeSolver()

            class NoGainProposer:
                def propose(self, skill, records, count, domain):
                    return ["worse"]

            result = run_experiment(
                self.bundle,
                solver=solver,
                proposer=NoGainProposer(),
                store=store,
                spec=RunSpec(
                    model="fixture", dataset="mmlu_pro", seed=0,
                    validation_fraction=1.0, epochs=1, candidate_count=1,
                ),
            )
            self.assertIsNone(result["far_rate"])
            self.assertEqual(result["skill_version"], 0)

    def test_configured_cli_orchestration_uses_one_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            config = ExperimentConfig(
                models=(ModelConfig(name="fixture", model="openai/fake", api_base="http://fake"),),
                datasets=(DatasetConfig(name="mmlu_pro"),),
                epochs=1,
                seeds=(0,),
                validation_fractions=(1.0,),
                candidate_count=2,
                output_dir=temp,
            )
            with (
                patch("validation_overfitting.cli.load_dataset_bundle", return_value=self.bundle),
                patch("validation_overfitting.cli.make_dspy_lm", return_value=object()),
                patch("validation_overfitting.cli.Solver", side_effect=lambda **kwargs: FakeSolver()),
                patch("validation_overfitting.cli.SkillProposer", side_effect=lambda **kwargs: FakeProposer()),
            ):
                results = run_configured(config, plot=False)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["dataset"], "mmlu_pro")
            store = RunStore(results[0]["run_dir"])
            self.assertEqual(store.last_completed_epoch(), 1)
            self.assertEqual(store.load_manifest()["dataset"], "mmlu_pro")

    def test_cli_records_training_sample_and_keeps_existing_runs_resumable(self) -> None:
        bundle = DatasetBundle(
            name="mmlu_pro",
            train=tuple(_example("train", index) for index in range(6)),
            validation=self.bundle.validation,
            test=self.bundle.test,
            revision="fixture",
            seed=0,
        )
        patches = (
            patch("validation_overfitting.cli.load_dataset_bundle", return_value=bundle),
            patch("validation_overfitting.cli.make_dspy_lm", return_value=object()),
            patch("validation_overfitting.cli.Solver", side_effect=lambda **kwargs: FakeSolver()),
            patch("validation_overfitting.cli.SkillProposer", side_effect=lambda **kwargs: FakeProposer()),
        )
        with tempfile.TemporaryDirectory() as temp:
            def config(**extra):
                return ExperimentConfig(
                    models=(ModelConfig(name="fixture", model="openai/fake", api_base="http://fake"),),
                    datasets=(DatasetConfig(name="mmlu_pro"),),
                    epochs=1, seeds=(0,), validation_fractions=(1.0,), candidate_count=2,
                    output_dir=temp, **extra,
                )
            with patches[0], patches[1], patches[2], patches[3]:
                full = run_configured(config(), plot=False)
                # Same run directory again with sampling on must be refused, not mixed.
                with self.assertRaisesRegex(ValueError, "Existing artifact differs"):
                    run_configured(config(train_examples=2), plot=False)
                saved = RunStore(full[0]["run_dir"]).load_config()
                self.assertNotIn("train_examples", saved)
                estimate = estimate_configured(config(train_examples=2))
            self.assertEqual(estimate["runs"][0]["train_size"], 2)
            self.assertEqual(estimate["runs"][0]["train_pool_size"], 6)

        with tempfile.TemporaryDirectory() as temp:
            sampled_config = ExperimentConfig(
                models=(ModelConfig(name="fixture", model="openai/fake", api_base="http://fake"),),
                datasets=(DatasetConfig(name="mmlu_pro"),),
                epochs=1, seeds=(0,), validation_fractions=(1.0,), candidate_count=2,
                output_dir=temp, train_examples=2,
            )
            with patches[0], patches[1], patches[2], patches[3]:
                sampled = run_configured(sampled_config, plot=False)
            saved = RunStore(sampled[0]["run_dir"]).load_config()
            self.assertEqual((saved["train_examples"], saved["train_sampling"]), (2, "fixed"))

    def test_estimate_counts_solver_calls_without_model(self) -> None:
        config = ExperimentConfig(
            models=(ModelConfig(name="fixture", model="openai/fake", api_base="http://fake"),),
            datasets=(DatasetConfig(name="mmlu_pro"),),
            epochs=2,
            seeds=(0,),
            validation_fractions=(1.0,),
            candidate_count=2,
        )
        with patch("validation_overfitting.cli.load_dataset_bundle", return_value=self.bundle):
            estimate = estimate_configured(config)
        self.assertEqual(estimate["total_runs"], 1)
        # Baseline: two validation + two test. Each epoch: two train +
        # two candidates over two validation examples.
        self.assertEqual(estimate["total_solver_calls_minimum"], 4 + 2 * (2 + 4))
        self.assertEqual(estimate["total_solver_calls_if_every_update_accepted"], 20)

    def test_resume_after_baseline_artifact_without_history_event(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            solver = FakeSolver()
            spec = RunSpec(
                model="fixture", dataset="mmlu_pro", seed=0,
                validation_fraction=1.0, epochs=1, candidate_count=1,
            )

            class NoGainProposer:
                def propose(self, skill, records, count, domain):
                    return ["worse"]

            append_event = store.append_event

            def fail_baseline(record):
                if record["record_type"] == "baseline":
                    raise RuntimeError("simulated interruption")
                return append_event(record)

            store.append_event = fail_baseline
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                run_experiment(
                    self.bundle, solver=solver, proposer=NoGainProposer(),
                    store=store, spec=spec,
                )
            self.assertEqual(len(solver.calls), 4)
            store.append_event = append_event
            run_experiment(
                self.bundle, solver=solver, proposer=NoGainProposer(),
                store=store, spec=spec,
            )
            self.assertEqual(len(solver.calls), 4 + 2 + 2)
            self.assertEqual(store.last_completed_epoch(), 1)

    def test_interrupted_candidate_write_preserves_both_attempts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            solver = FakeSolver()
            proposer = FakeProposer()
            spec = RunSpec(
                model="fixture", dataset="mmlu_pro", seed=0,
                validation_fraction=1.0, epochs=1, candidate_count=2,
            )
            original_append = store.append_event
            interrupted = False

            def interrupt_after_candidate_artifact(record):
                nonlocal interrupted
                if (
                    not interrupted
                    and record["record_type"] == "candidate"
                    and record["candidate_index"] == 1
                ):
                    interrupted = True
                    raise RuntimeError("simulated candidate history interruption")
                return original_append(record)

            store.append_event = interrupt_after_candidate_artifact
            with self.assertRaisesRegex(RuntimeError, "candidate history interruption"):
                run_experiment(
                    self.bundle, solver=solver, proposer=proposer, store=store, spec=spec
                )
            self.assertTrue((Path(temp) / "candidates" / "epoch_001_candidate_01.json").exists())
            store.append_event = original_append

            result = run_experiment(
                self.bundle, solver=solver, proposer=proposer, store=store, spec=spec
            )
            history = store.load_history()
            candidate_events = [event for event in history if event["record_type"] == "candidate"]
            self.assertEqual(len(candidate_events), 4)
            self.assertEqual(
                {(event["attempt"], event["candidate_index"]) for event in candidate_events},
                {(0, 0), (0, 1), (1, 0), (1, 1)},
            )
            self.assertEqual(len({event["skill_path"] for event in candidate_events}), 4)
            self.assertEqual(len({event["predictions_path"] for event in candidate_events}), 4)
            self.assertEqual(
                (Path(temp) / candidate_events[0]["skill_path"]).read_text(), "improved"
            )
            self.assertEqual(
                (Path(temp) / next(
                    event["skill_path"] for event in candidate_events
                    if event["attempt"] == 1 and event["candidate_index"] == 0
                )).read_text(),
                "tie",
            )
            completed = [event for event in history if event["record_type"] == "epoch"]
            self.assertEqual(len(completed), 1)
            self.assertEqual(completed[0]["attempt"], 1)
            self.assertEqual(completed[0]["cumulative_validation_evaluations"], 10)
            self.assertFalse(completed[0]["accepted"])
            self.assertEqual(result["skill_version"], 0)

    def test_retry_does_not_count_orphaned_test_evaluation_as_acceptance(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            solver = FakeSolver()
            proposer = FakeProposer()
            spec = RunSpec(
                model="fixture", dataset="mmlu_pro", seed=0,
                validation_fraction=1.0, epochs=1, candidate_count=2,
            )
            original_append = store.append_event
            interrupted = False

            def interrupt_before_epoch_commit(record):
                nonlocal interrupted
                if not interrupted and record["record_type"] == "epoch":
                    interrupted = True
                    raise RuntimeError("simulated epoch commit interruption")
                return original_append(record)

            store.append_event = interrupt_before_epoch_commit
            with self.assertRaisesRegex(RuntimeError, "epoch commit interruption"):
                run_experiment(
                    self.bundle, solver=solver, proposer=proposer, store=store, spec=spec
                )
            self.assertEqual(store.load_skill(1, attempt=0), "improved")
            self.assertEqual(len(store.load_predictions("test", 1, attempt=0)), 2)
            store.append_event = original_append

            result = run_experiment(
                self.bundle, solver=solver, proposer=proposer, store=store, spec=spec
            )
            completed = [event for event in store.load_history() if event["record_type"] == "epoch"]
            self.assertEqual(len(completed), 1)
            self.assertEqual(completed[0]["attempt"], 1)
            self.assertFalse(completed[0]["accepted"])
            self.assertFalse(completed[0]["test_evaluated"])
            self.assertEqual(completed[0]["skill_version"], 0)
            self.assertEqual(result["far_denominator"], 0)
            self.assertIsNone(result["far_rate"])
            self.assertEqual(store.load_predictions("test", 1, attempt=1), [])

    def test_accepted_retry_loads_skill_from_committed_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            solver = FakeSolver()
            spec = RunSpec(
                model="fixture", dataset="mmlu_pro", seed=0,
                validation_fraction=1.0, epochs=1, candidate_count=2,
            )

            class AlwaysImproveProposer:
                def propose(self, skill, records, count, domain):
                    return ["improved", "worse"]

            original_append = store.append_event
            interrupted = False

            def interrupt_first_epoch_commit(record):
                nonlocal interrupted
                if not interrupted and record["record_type"] == "epoch":
                    interrupted = True
                    raise RuntimeError("simulated epoch interruption")
                return original_append(record)

            store.append_event = interrupt_first_epoch_commit
            with self.assertRaisesRegex(RuntimeError, "epoch interruption"):
                run_experiment(
                    self.bundle, solver=solver, proposer=AlwaysImproveProposer(),
                    store=store, spec=spec,
                )
            store.append_event = original_append
            result = run_experiment(
                self.bundle, solver=solver, proposer=AlwaysImproveProposer(),
                store=store, spec=spec,
            )
            epoch = next(event for event in store.load_history() if event["record_type"] == "epoch")
            self.assertEqual((epoch["attempt"], epoch["skill_attempt"]), (1, 1))
            self.assertEqual(result["skill_version"], 1)
            self.assertEqual(result["far_denominator"], 1)
            self.assertEqual(epoch["cumulative_validation_evaluations"], 10)
            self.assertEqual(store.load_skill(1, attempt=0), "improved")
            self.assertEqual(store.load_skill(1, attempt=1), "improved")
            self.assertEqual(len(store.load_predictions("test", 1, attempt=0)), 2)
            self.assertEqual(len(store.load_predictions("test", 1, attempt=1)), 2)
            calls_before_resume = len(solver.calls)
            run_experiment(
                self.bundle, solver=solver, proposer=AlwaysImproveProposer(),
                store=store, spec=spec,
            )
            self.assertEqual(len(solver.calls), calls_before_resume)


if __name__ == "__main__":
    unittest.main()
