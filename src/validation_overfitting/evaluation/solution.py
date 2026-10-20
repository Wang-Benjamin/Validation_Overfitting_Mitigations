"""One stored solver output: the step-by-step reasoning, then the final answer.

The solver writes its reasoning before a short final answer. Both are kept in
one text, separated by ``FINAL_ANSWER_MARKER``, so answer logs, saved
predictions and the proposer's training feedback carry the full solution.
Grading reads only the part after the last marker; a text without the marker
(for example an injected predictor or an older run) is graded whole.
"""

from __future__ import annotations

FINAL_ANSWER_MARKER = "\n\n[[ final answer ]]\n"


def join_solution(reasoning: str | None, answer: str) -> str:
    """The stored text of one solution: ``reasoning``, the marker, then ``answer``."""

    reasoning = (reasoning or "").strip()
    answer = answer.strip()
    return f"{reasoning}{FINAL_ANSWER_MARKER}{answer}" if reasoning else answer


def final_answer(text: str) -> str:
    """The part of a stored solution that is graded."""

    return text.rsplit(FINAL_ANSWER_MARKER, 1)[-1].strip()


__all__ = ["FINAL_ANSWER_MARKER", "final_answer", "join_solution"]
