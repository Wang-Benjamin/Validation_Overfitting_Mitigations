"""The proposer uses training errors as evidence and skips recycled skills."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest

from validation_overfitting.optimization.evidence import training_error_dossier
from validation_overfitting.optimization.proposer import SkillProposer, _has_error_rule, _minor_rewrite, _write_candidates
from validation_overfitting.optimization.loop import RunSpec, _propose, run_experiment
from validation_overfitting.datasets.base import DatasetBundle, Example
from validation_overfitting.results.store import RunStore


def _record(index: int, *, correct: bool = False, symptom: str = "incorrect verified result") -> dict:
    details = {
        "grader": "math-verify",
        "gold_answer": str(index + 1),
        "parsed_prediction": [] if symptom == "unparseable final answer" else [str(index)],
    }
    return {
        "id": f"train-{index}", "task": f"Solve training question {index}",
        "answer": f"The result is {index}", "correct": correct,
        "details": details, "split": "train", "validation_accuracy": "MUST_NOT_LEAK",
    }


class ErrorDossierTests(unittest.TestCase):
    def test_only_training_fields_and_wrong_answers_are_in_dossier(self):
        records = [_record(index, correct=index in {1, 3}) for index in range(10)]
        records[0]["details"]["parsed_prediction"] = []
        dossier = training_error_dossier(records, max_examples=4)
        lines = [json.loads(line) for line in dossier.text.splitlines()]
        self.assertEqual(lines[0]["training_examples"], 10)
        self.assertEqual(lines[0]["incorrect"], 8)
        self.assertEqual(lines[0]["correct"], 2)
        self.assertEqual(lines[0]["grader_symptoms"], {
            "incorrect verified result": 7, "unparseable final answer": 1,
        })
        self.assertEqual(len(dossier.focus_ids), 4)
        self.assertIn("train_record_0", dossier.focus_ids)  # rare parse failure remains visible
        self.assertEqual([line["evidence_id"] for line in lines[1:]], list(dossier.focus_ids))
        self.assertNotIn("MUST_NOT_LEAK", dossier.text)
        self.assertNotIn("Solve training question 1", dossier.text)
        self.assertIn("reference_answer", lines[1])

    def test_explicit_validation_record_is_rejected(self):
        record = _record(0)
        record["split"] = "validation"
        with self.assertRaisesRegex(ValueError, "not from the training split"):
            training_error_dossier([record])

    def test_no_errors_is_reported_without_a_fabricated_focus(self):
        dossier = training_error_dossier([_record(0, correct=True)])
        self.assertEqual(dossier.focus_ids, ())
        self.assertEqual(json.loads(dossier.text)["incorrect"], 0)


class CandidateEvidenceTests(unittest.TestCase):
    def test_each_candidate_receives_training_evidence_and_a_distinct_focus(self):
        dossier = training_error_dossier([_record(index) for index in range(4)])
        calls = []

        def generate(**kwargs):
            calls.append(kwargs)
            return {"skill_document": f"New procedure for focus {kwargs['candidate_number']}"}

        result = _write_candidates(
            "", "error ledger", 4, "harp", candidate_generator=generate,
            call=lambda predictor, **kwargs: predictor(**kwargs),
            max_duplicate_retries=1, dossier=dossier,
        )
        self.assertEqual(len(result), 4)
        self.assertEqual(
            [call["focus_error_id"] for call in calls], list(dossier.focus_ids)
        )
        self.assertTrue(all(call["training_evidence"] == dossier.text for call in calls))
        self.assertTrue(all(call["training_summary"] == "error ledger" for call in calls))

    def test_prior_epoch_repeat_is_retried_without_validation_feedback(self):
        old = "When a denominator can vanish, check its zero cases before cancellation."
        calls = []

        def generate(**kwargs):
            calls.append(kwargs)
            if kwargs["candidate_attempt"] == 1:
                return {"skill_document": "  " + old.upper() + "  "}
            return {"skill_document": "For a ratio identity, cross multiply only after checking each denominator is nonzero."}

        result = _write_candidates(
            "", "ledger", 1, "harp", candidate_generator=generate,
            call=lambda predictor, **kwargs: predictor(**kwargs),
            max_duplicate_retries=1, avoid_skills=[old],
        )
        self.assertEqual(len(result), 1)
        self.assertEqual([call["candidate_attempt"] for call in calls], [1, 2])
        self.assertIn("earlier candidates are hidden", calls[1]["previous_candidates"])
        self.assertNotIn(old, calls[1]["previous_candidates"])

    def test_minor_deletion_is_rejected_but_substantive_addition_is_allowed(self):
        old = " ".join(f"step{index}" for index in range(100))
        self.assertTrue(_minor_rewrite(" ".join(old.split()[:-8]), old))
        added = old + " When a denominator can be zero, list those cases before cancellation and substitute each one into the original equation."
        self.assertFalse(_minor_rewrite(added, old))

    def test_generic_essay_is_retried_until_it_has_a_trigger_and_check(self):
        dossier = training_error_dossier([_record(0)])
        replies = iter([
            "The domain requires a deep understanding of mathematics and careful checking.",
            "## Error-driven correction\nWhen a final answer cannot be parsed, write it in the required box and verify that the box contains only the final expression.",
        ])
        calls = []

        def generate(**kwargs):
            calls.append(kwargs)
            return {"skill_document": next(replies)}

        result = _write_candidates(
            "", "ledger", 1, "harp", candidate_generator=generate,
            call=lambda predictor, **kwargs: predictor(**kwargs),
            max_duplicate_retries=1, dossier=dossier, require_error_rule=True,
        )
        self.assertTrue(_has_error_rule(result[0]))
        self.assertEqual([call["candidate_attempt"] for call in calls], [1, 2])
        self.assertIn("Error-driven correction", calls[1]["previous_candidates"])


class PriorCandidateStoreTests(unittest.TestCase):
    def test_only_text_from_earlier_epochs_is_returned(self):
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            for epoch, text in [(1, "first"), (2, "second"), (3, "current")]:
                path = Path(temp) / "skills" / "candidates" / f"epoch_{epoch:03d}" / "candidate_00.md"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            self.assertEqual(store.prior_candidate_skills(3), ["first", "second"])
            evidence_path = store.save_training_evidence(3, '{"incorrect": 1}')
            self.assertEqual(evidence_path.read_text(), '{"incorrect": 1}\n')

    def test_loop_passes_only_prior_texts_and_saves_training_dossier(self):
        class Proposer:
            def summarize(self, skill, records, domain, *, state_path):
                return "grounded ledger"

            def write_candidates(self, skill, summary, count, domain, *, dossier, avoid_skills):
                self.dossier = dossier
                self.avoid_skills = avoid_skills
                return ["a new candidate"]

        class Meter:
            def stage(self, *args, **kwargs):
                return nullcontext()

        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            prior = Path(temp) / "skills/candidates/epoch_001/candidate_00.md"
            prior.parent.mkdir(parents=True)
            prior.write_text("previous skill")
            proposer = Proposer()
            result = _propose(
                proposer, "current skill", [_record(0)], 1, "harp",
                store.checkpoint("epoch_002"), store, 2, Meter(),
            )
            self.assertEqual(result, ["a new candidate"])
            self.assertEqual(proposer.avoid_skills, ["previous skill"])
            saved = (Path(temp) / "train/epoch_002_error_evidence.jsonl").read_text()
            self.assertEqual(saved.strip(), proposer.dossier.text)
            self.assertNotIn("MUST_NOT_LEAK", saved)


class LoopIntegrationTests(unittest.TestCase):
    def test_second_epoch_regenerates_a_previous_candidate_without_math_verify(self):
        def example(split, index):
            return Example(
                id=f"{split}-{index}", domain="harp", task=f"{split} task {index}",
                grading_payload={"format": "choice", "answer_choice": "A"},
            )

        class Solver:
            def solve(self, task, skill, domain):
                letter = "A" if task.startswith("validation") and skill == "improved" else "B"
                return rf"\boxed{{\text{{({letter})}}}}"

        calls = []

        def propose(**kwargs):
            calls.append((kwargs["candidate_attempt"], kwargs["focus_error_id"]))
            if len(calls) == 1 or kwargs["candidate_attempt"] == 1:
                return {"skill_document": "improved"}
            return {"skill_document": "a new denominator procedure"}

        proposer = SkillProposer(
            summary_predictor=lambda **kwargs: {"updated_summary": "one wrong final choice"},
            proposal_predictor=propose, summary_mode="rolling", threads=1,
        )
        bundle = DatasetBundle(
            name="harp", train=(example("train", 0), example("train", 1)),
            validation=(example("validation", 0),), test=(example("test", 0),),
            revision="fixture", seed=0,
        )
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            run_experiment(
                bundle, solver=Solver(), proposer=proposer, store=store,
                spec=RunSpec(
                    model="fixture", dataset="harp", seed=0,
                    validation_fraction=1.0, epochs=2, candidate_count=1,
                ),
            )
            second = (Path(temp) / "skills/candidates/epoch_002/candidate_00.md").read_text()
            evidence = (Path(temp) / "train/epoch_002_error_evidence.jsonl").read_text()
            self.assertEqual(second, "a new denominator procedure")
            self.assertIn('"incorrect": 2', evidence)
            self.assertEqual([attempt for attempt, _ in calls], [1, 1, 2])
            self.assertTrue(all(focus != "none" for _, focus in calls))


if __name__ == "__main__":
    unittest.main()
