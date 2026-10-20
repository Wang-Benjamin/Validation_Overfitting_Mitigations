"""Exhausted proposal slots preserve other candidates and never fabricate scores."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from fakes import FakeSolver, _example
from validation_overfitting.datasets.base import DatasetBundle
from validation_overfitting.optimization.evidence import training_error_dossier
from validation_overfitting.optimization.loop import RunSpec, run_experiment
from validation_overfitting.optimization.proposer import SkillProposer, _write_candidates
from validation_overfitting.results.store import RunStore


def _call(predictor, **kwargs):
    return predictor(**kwargs)


class ProposalExhaustionTests(unittest.TestCase):
    def test_one_duplicate_slot_does_not_discard_three_valid_candidates(self):
        calls = []

        def write(**kwargs):
            number, attempt = kwargs["candidate_number"], kwargs["candidate_attempt"]
            calls.append((number, attempt))
            return {"skill_document": "old skill" if number == 1 else f"new corrective procedure {number}"}

        with tempfile.TemporaryDirectory() as temp:
            state_path = Path(temp) / "proposal.json"
            candidates = _write_candidates(
                "old skill", "ledger", 4, "harp", candidate_generator=write, call=_call,
                max_duplicate_retries=2, allow_partial=True, state_path=state_path,
            )
            report = json.loads(state_path.read_text())
        self.assertEqual(candidates, [f"new corrective procedure {number}" for number in (2, 3, 4)])
        self.assertEqual([pair for pair in calls if pair[0] != 1], [(2, 1), (3, 1), (4, 1)])
        self.assertEqual([pair for pair in calls if pair[0] == 1], [(1, 1), (1, 2), (1, 3)])
        self.assertEqual((report["valid_count"], report["skipped_count"]), (3, 1))
        self.assertEqual(report["slots"][0]["status"], "skipped")
        self.assertEqual([item["reason"] for item in report["slots"][0]["rejections"]], ["duplicate"] * 3)

    def test_retry_cannot_displace_an_already_valid_higher_numbered_slot(self):
        def write(**kwargs):
            text = "old skill" if kwargs["candidate_number"] == 1 and kwargs["candidate_attempt"] == 1 else "new skill"
            return {"skill_document": text}

        candidates = _write_candidates(
            "old skill", "ledger", 2, "harp", candidate_generator=write, call=_call,
            max_duplicate_retries=1, allow_partial=True,
        )
        self.assertEqual(candidates, ["new skill"])

    def test_duplicate_retry_switches_training_error_without_showing_prior_text(self):
        records = [
            {"task": f"problem {index}", "answer": "wrong", "correct": False, "details": {}, "split": "train"}
            for index in range(4)
        ]
        dossier = training_error_dossier(records)
        calls = []

        def write(**kwargs):
            calls.append(kwargs)
            return {"skill_document": "old procedure" if kwargs["candidate_attempt"] == 1 else "a different correction"}

        _write_candidates(
            "", "ledger", 1, "harp", candidate_generator=write, call=_call,
            max_duplicate_retries=1, dossier=dossier, avoid_skills=["old procedure"], allow_partial=True,
        )
        self.assertNotEqual(calls[0]["focus_error_id"], calls[1]["focus_error_id"])
        self.assertNotIn("old procedure", calls[1]["previous_candidates"])
        self.assertTrue(all(call["training_evidence"] == dossier.text for call in calls))

    def test_endpoint_failure_propagates_and_completed_response_is_reused(self):
        calls = []
        fail = [True]

        def write(**kwargs):
            number = kwargs["candidate_number"]
            calls.append(number)
            if number == 2 and fail[0]:
                fail[0] = False
                raise RuntimeError("endpoint unavailable")
            return {"skill_document": f"candidate {number}, draw {calls.count(number)}"}

        with tempfile.TemporaryDirectory() as temp:
            state_path = Path(temp) / "proposal.json"
            options = dict(candidate_generator=write, call=_call, max_duplicate_retries=1,
                           allow_partial=True, state_path=state_path)
            with self.assertRaisesRegex(RuntimeError, "endpoint unavailable"):
                _write_candidates("", "ledger", 3, "harp", **options)
            self.assertEqual(json.loads(state_path.read_text())["slots"][0]["status"], "generated")
            candidates = _write_candidates("", "ledger", 3, "harp", **options)
        self.assertEqual(calls, [1, 2, 2, 3])
        self.assertEqual(candidates, ["candidate 1, draw 1", "candidate 2, draw 2", "candidate 3, draw 1"])

    def test_completed_empty_batch_is_reused_without_new_requests(self):
        calls = []

        def write(**kwargs):
            calls.append(kwargs)
            return {"skill_document": "old skill"}

        with tempfile.TemporaryDirectory() as temp:
            options = dict(candidate_generator=write, call=_call, max_duplicate_retries=0,
                           allow_partial=True, state_path=Path(temp) / "proposal.json")
            self.assertEqual(_write_candidates("old skill", "ledger", 1, "harp", **options), [])
            self.assertEqual(_write_candidates("old skill", "ledger", 1, "harp", **options), [])
            with self.assertRaisesRegex(ValueError, "does not match its inputs"):
                _write_candidates("changed incumbent", "ledger", 1, "harp", **options)
        self.assertEqual(len(calls), 1)

    def test_restart_does_not_reset_a_duplicate_slots_retry_budget(self):
        attempts = []
        fail = [True]

        def write(**kwargs):
            attempt = kwargs["candidate_attempt"]
            attempts.append(attempt)
            if attempt == 2 and fail[0]:
                fail[0] = False
                raise RuntimeError("interrupted during retry")
            return {"skill_document": "old skill"}

        with tempfile.TemporaryDirectory() as temp:
            state_path = Path(temp) / "proposal.json"
            options = dict(candidate_generator=write, call=_call, max_duplicate_retries=2,
                           allow_partial=True, state_path=state_path)
            with self.assertRaisesRegex(RuntimeError, "interrupted during retry"):
                _write_candidates("old skill", "ledger", 1, "harp", **options)
            self.assertEqual(_write_candidates("old skill", "ledger", 1, "harp", **options), [])
            report = json.loads(state_path.read_text())
        self.assertEqual(attempts, [1, 2, 2, 3])
        self.assertEqual([item["attempt"] for item in report["slots"][0]["rejections"]], [1, 2, 3])


class EmptyProposalEpochTests(unittest.TestCase):
    def test_partial_batch_scores_only_survivors_and_records_slot_mapping(self):
        bundle = DatasetBundle(
            name="harp", train=(_example("train", 0),),
            validation=(_example("validation", 0), _example("validation", 1)),
            test=(_example("test", 0), _example("test", 1)), revision="fixture", seed=0,
        )

        def write(**kwargs):
            return {"skill_document": {1: "", 2: "improved", 3: "worse"}[kwargs["candidate_number"]]}

        proposer = SkillProposer(
            summary_predictor=lambda **kwargs: {"updated_summary": "training ledger"},
            proposal_predictor=write, summary_mode="rolling", threads=1, max_duplicate_retries=0,
        )
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            run_experiment(bundle, solver=FakeSolver(), proposer=proposer, store=store, spec=RunSpec(
                model="fixture", dataset="harp", seed=0, validation_fraction=1.0, epochs=1, candidate_count=3,
            ))
            history = store.load_history()
            baseline = next(event for event in history if event["record_type"] == "baseline")
            epoch = next(event for event in history if event["record_type"] == "epoch")
            self.assertEqual(epoch["proposal_status"], "partial")
            self.assertEqual((epoch["candidate_count_requested"], epoch["candidate_count_valid"], epoch["candidate_count_skipped"]), (3, 2, 1))
            self.assertEqual(epoch["cumulative_validation_evaluations"], baseline["cumulative_validation_evaluations"] + 4)
            self.assertEqual(epoch["accepted_candidate"], 0)
            self.assertEqual(len(epoch["candidate_validation_accuracies"]), 2)
            report = json.loads((Path(temp) / "train/epoch_001_proposals.json").read_text())
            self.assertEqual([(slot["slot"], slot["candidate_index"]) for slot in report["slots"] if slot["status"] == "ready"], [(1, 0), (2, 1)])

    def test_empty_epoch_retains_skill_and_next_epoch_runs(self):
        bundle = DatasetBundle(
            name="harp", train=(_example("train", 0), _example("train", 1)),
            validation=(_example("validation", 0), _example("validation", 1)),
            test=(_example("test", 0), _example("test", 1)), revision="fixture", seed=0,
        )
        ledger_calls = []

        def summarize(**kwargs):
            ledger_calls.append(kwargs)
            return {"updated_summary": f"ledger for epoch {len(ledger_calls)}"}

        def write(**kwargs):
            if kwargs["training_summary"] == "ledger for epoch 1":
                return {"skill_document": ""}
            return {"skill_document": "improved" if kwargs["candidate_number"] == 1 else "worse"}

        proposer = SkillProposer(
            summary_predictor=summarize, proposal_predictor=write,
            summary_mode="rolling", threads=1, max_duplicate_retries=1,
        )
        solver = FakeSolver()
        spec = RunSpec(model="fixture", dataset="harp", seed=0, validation_fraction=1.0,
                       epochs=2, candidate_count=2)
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            result = run_experiment(bundle, solver=solver, proposer=proposer, store=store, spec=spec)
            history = store.load_history()
            baseline = next(event for event in history if event["record_type"] == "baseline")
            epochs = [event for event in history if event["record_type"] == "epoch"]
            self.assertEqual(result["completed_epochs"], 2)
            first = epochs[0]
            self.assertEqual(first["proposal_status"], "no_valid_candidates")
            self.assertEqual((first["candidate_count_valid"], first["candidate_count_skipped"]), (0, 2))
            self.assertEqual(first["skill_version"], 0)
            self.assertFalse(first["accepted"])
            self.assertFalse(first["test_evaluated"])
            self.assertIsNone(first["selected_candidate"])
            self.assertEqual(first["candidate_validation_accuracies"], [])
            for key in ("validation_accuracy", "test_accuracy", "cumulative_validation_evaluations", "far_denominator"):
                self.assertEqual(first[key], baseline[key])
            self.assertTrue(epochs[1]["accepted"])
            self.assertEqual(len([event for event in history if event["record_type"] == "candidate"]), 2)
            report = json.loads((Path(temp) / "train/epoch_001_proposals.json").read_text())
            self.assertEqual(report["skipped_count"], 2)
            self.assertTrue(report["complete"])
            calls_before = len(solver.calls)
            run_experiment(bundle, solver=solver, proposer=proposer, store=store, spec=spec)
            self.assertEqual(len(solver.calls), calls_before)


if __name__ == "__main__":
    unittest.main()
