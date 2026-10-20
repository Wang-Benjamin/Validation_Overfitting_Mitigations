"""The two halves of the proposal step: rolling feedback summary, then candidate writing."""

from __future__ import annotations

import contextlib
import io
import threading
import unittest

from validation_overfitting.optimization.feedback import _summarize_feedback
from validation_overfitting.optimization.prompts import (
    _DUPLICATE_RETRY_NOTE, _EMPTY_RETRY_NOTE, _TRUNCATED_RETRY_NOTE,
)
from validation_overfitting.optimization.proposer import _write_candidates


def _call(predictor, **kwargs):
    return predictor(**kwargs)


def _record(index: int) -> dict:
    return {"task": f"task {index}", "answer": f"answer {index}", "correct": index % 2 == 0, "details": {}}


class SummarizeFeedbackTests(unittest.TestCase):
    def test_every_chunk_updates_one_rolling_memory_in_order(self):
        calls = []

        def summarizer(**kwargs):
            calls.append(kwargs)
            return {"updated_summary": f"memory after chunk {kwargs['chunk_number']}"}

        memory = _summarize_feedback(
            "skill", [_record(index) for index in range(3)], "harp",
            summarizer=summarizer, call=_call, max_chunk_chars=150, max_summary_chars=100,
        )
        self.assertEqual(memory, f"memory after chunk {len(calls)}")
        self.assertGreater(len(calls), 1)
        self.assertEqual([call["chunk_number"] for call in calls], list(range(1, len(calls) + 1)))
        self.assertEqual(calls[0]["previous_summary"], "")
        self.assertEqual(calls[1]["previous_summary"], "memory after chunk 1")
        self.assertTrue(all(call["total_chunks"] == len(calls) for call in calls))
        joined = "".join(call["feedback_chunk"] for call in calls)
        self.assertTrue(all(f"task {index}" in joined for index in range(3)))

    def test_no_records_gives_a_fixed_memory_without_model_calls(self):
        def summarizer(**kwargs):
            raise AssertionError("no feedback, no summary call")

        memory = _summarize_feedback("", [], "harp", summarizer=summarizer, call=_call,
                                     max_chunk_chars=100, max_summary_chars=100)
        self.assertEqual(memory, "No training feedback was provided.")

    def test_overlong_memory_is_compressed_then_accepted(self):
        replies = iter(["x" * 50, "short"])
        calls = []

        def summarizer(**kwargs):
            calls.append(kwargs)
            return {"updated_summary": next(replies)}

        memory = _summarize_feedback("", [_record(0)], "harp", summarizer=summarizer, call=_call,
                                     max_chunk_chars=1000, max_summary_chars=10)
        self.assertEqual(memory, "short")
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[1]["feedback_chunk"].startswith("[No new feedback."))
        self.assertEqual(calls[1]["previous_summary"], "x" * 50)

    def test_memory_that_stays_too_long_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "exceeded max_summary_chars"):
            _summarize_feedback("", [_record(0)], "harp", summarizer=lambda **kwargs: {"updated_summary": "x" * 50},
                                call=_call, max_chunk_chars=1000, max_summary_chars=10)


class WriteCandidatesTests(unittest.TestCase):
    def test_missing_skill_document_is_retried_with_a_specific_note(self):
        calls = []

        def generator(**kwargs):
            calls.append(kwargs)
            if kwargs["candidate_number"] == 2 and kwargs["candidate_attempt"] == 1:
                return {"skill_document": ""}
            return {"skill_document": f"candidate {kwargs['candidate_number']} " + "x" * 40}

        candidates = _write_candidates(
            "", "memory", 2, "harp", candidate_generator=generator, call=_call,
            max_duplicate_retries=1, min_candidate_chars=30,
        )
        self.assertEqual(len(candidates), 2)
        self.assertEqual(len(calls), 3)
        retry = next(call for call in calls if call["candidate_attempt"] == 2)
        self.assertEqual(retry["candidate_number"], 2)
        self.assertEqual(retry["previous_candidates"], _EMPTY_RETRY_NOTE)

    def test_persistent_missing_skill_document_reports_candidate_and_attempts(self):
        with self.assertRaisesRegex(ValueError, "candidate 1: model response has no nonempty 'skill_document' field after 2 attempts"):
            _write_candidates(
                "", "memory", 1, "harp", candidate_generator=lambda **kwargs: {},
                call=_call, max_duplicate_retries=1,
            )

    def test_short_candidates_are_rejected_logged_and_regenerated(self):
        calls = []

        def generator(**kwargs):
            calls.append(kwargs)
            number, attempt = kwargs["candidate_number"], kwargs["candidate_attempt"]
            text = "too short" if number == 2 and attempt == 1 else f"candidate {number} " + "x" * 40
            return {"skill_document": text}

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            candidates = _write_candidates("", "memory", 2, "harp", candidate_generator=generator, call=_call,
                                           max_duplicate_retries=1, min_candidate_chars=30)
        self.assertEqual(candidates, ["candidate 1 " + "x" * 40, "candidate 2 " + "x" * 40])
        retry = next(call for call in calls if call["candidate_attempt"] == 2)
        self.assertEqual(retry["candidate_number"], 2)
        self.assertIn("only 9 characters", retry["previous_candidates"])
        self.assertIn("at least 30 characters", retry["previous_candidates"])
        self.assertIn("candidate 2: rejected attempt 1, 9 characters is under min_candidate_chars=30", stderr.getvalue())

    def test_failed_candidate_logs_bounded_raw_completion(self):
        diagnostic = {
            "finish_reason": "length", "completion_tokens": 8192,
            "content_chars": 40000, "content_head": "BEGIN", "content_tail": "END",
        }
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaisesRegex(ValueError, "nonempty 'skill_document'"):
                _write_candidates(
                    "", "memory", 1, "harp", candidate_generator=lambda **kwargs: {},
                    call=_call, max_duplicate_retries=0,
                    response_diagnostic=lambda: diagnostic,
                )
        self.assertIn("finish_reason='length'", stderr.getvalue())
        self.assertIn("completion_tokens=8192", stderr.getvalue())
        self.assertIn("raw_head='BEGIN'", stderr.getvalue())
        self.assertIn("raw_tail='END'", stderr.getvalue())

    def test_truncated_candidate_is_retried_even_when_its_text_is_long_enough(self):
        calls = []
        diagnostics = iter([
            {"finish_reason": "length", "completion_tokens": 8192,
             "content_chars": 1000, "content_head": "unfinished skill", "content_tail": "unfinished rule"},
            None,
        ])

        def generator(**kwargs):
            calls.append(kwargs)
            return {"skill_document": "A sufficiently long replacement skill document."}

        candidates = _write_candidates(
            "", "memory", 1, "harp", candidate_generator=generator, call=_call,
            max_duplicate_retries=1, min_candidate_chars=30,
            response_diagnostic=lambda: next(diagnostics),
        )
        self.assertEqual(candidates, ["A sufficiently long replacement skill document."])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["previous_candidates"], _TRUNCATED_RETRY_NOTE)

    def test_a_candidate_that_stays_short_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "of at least 30 characters after 2 attempts"):
            _write_candidates("", "memory", 1, "harp", candidate_generator=lambda **kwargs: {"skill_document": "short"},
                              call=_call, max_duplicate_retries=1, min_candidate_chars=30)

    def test_min_candidate_chars_is_configurable(self):
        from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig, ProposerConfig

        models, datasets = (ModelConfig(name="m", model="openai/m", api_base="http://x"),), (DatasetConfig(name="harp"),)
        self.assertEqual(ExperimentConfig(models=models, datasets=datasets).proposer.min_candidate_chars, 200)
        config = ExperimentConfig(models=models, datasets=datasets, proposer={"min_candidate_chars": 50})
        self.assertEqual(config.proposer, ProposerConfig(min_candidate_chars=50))
        with self.assertRaisesRegex(ValueError, "min_candidate_chars"):
            ProposerConfig(min_candidate_chars=-1)

    def test_candidates_are_distinct_and_written_independently(self):
        calls = []

        def generator(**kwargs):
            calls.append(kwargs)
            return {"skill_document": f"candidate {kwargs['candidate_number']}"}

        candidates = _write_candidates("current", "memory", 3, "harp", candidate_generator=generator,
                                       call=_call, max_duplicate_retries=2)
        self.assertEqual(candidates, ["candidate 1", "candidate 2", "candidate 3"])
        self.assertTrue(all(call["previous_candidates"] == "" for call in calls))
        self.assertTrue(all(call["training_summary"] == "memory" for call in calls))

    def test_candidates_are_written_concurrently_in_candidate_order(self):
        started = threading.Barrier(3, timeout=5)
        threads = set()

        def generator(**kwargs):
            threads.add(threading.get_ident())
            started.wait()  # all three must be in flight at once
            return {"skill_document": f"candidate {kwargs['candidate_number']}"}

        candidates = _write_candidates("", "memory", 3, "harp", candidate_generator=generator,
                                       call=_call, max_duplicate_retries=0, threads=3)
        self.assertEqual(candidates, ["candidate 1", "candidate 2", "candidate 3"])
        self.assertEqual(len(threads), 3)

    def test_each_repeated_candidate_retries_on_its_own(self):
        calls = []

        def generator(**kwargs):
            calls.append((kwargs["candidate_number"], kwargs["candidate_attempt"]))
            if kwargs["candidate_number"] == 3 and kwargs["candidate_attempt"] < 3:
                return {"skill_document": "candidate 1"}
            return {"skill_document": f"candidate {kwargs['candidate_number']}"}

        candidates = _write_candidates("", "memory", 3, "harp", candidate_generator=generator,
                                       call=_call, max_duplicate_retries=2, threads=3)
        self.assertEqual(candidates, ["candidate 1", "candidate 2", "candidate 3"])
        self.assertEqual(sorted(calls), [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3)])

    def test_a_repeat_of_the_current_skill_is_regenerated_without_earlier_candidates(self):
        replies = iter(["current", "new skill"])
        calls = []

        def generator(**kwargs):
            calls.append(kwargs)
            return {"skill_document": next(replies)}

        candidates = _write_candidates("current", "memory", 1, "harp", candidate_generator=generator,
                                       call=_call, max_duplicate_retries=2)
        self.assertEqual(candidates, ["new skill"])
        self.assertEqual([call["candidate_attempt"] for call in calls], [1, 2])
        self.assertEqual(calls[1]["previous_candidates"], _DUPLICATE_RETRY_NOTE)

    def test_duplicates_beyond_the_retry_limit_are_an_error(self):
        with self.assertRaisesRegex(ValueError, "distinct skill candidate 1 of at least 0 characters after 2 attempts"):
            _write_candidates("current", "memory", 1, "harp",
                              candidate_generator=lambda **kwargs: {"skill_document": "current"},
                              call=_call, max_duplicate_retries=1)


if __name__ == "__main__":
    unittest.main()
