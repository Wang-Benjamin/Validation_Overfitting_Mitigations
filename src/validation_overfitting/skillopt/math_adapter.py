"""MATH-specific reflection guidance on the existing math rollout adapter.

Batching, solver instructions, grading, privacy boundaries, reflection,
and optimizer JSON/LaTeX correction all reuse the HARP integration.
"""

from .adapter import HarpAdapter


class MathAdapter(HarpAdapter):
    @staticmethod
    def _math_prompt() -> str:
        return (
            "These are MATH competition mathematics problems. Diagnose algebra, arithmetic, geometry, "
            "counting, domain constraints, and answer extraction using the supplied training references. "
            r"Answers must end in \boxed{expression}. Distinguish faulty mathematics from formatting "
            "failures. Encode concise reusable solving/checking procedures; never copy problem-specific "
            "numbers, answers, or reference solutions into the skill. A missing patch must be represented "
            "by a valid JSON patch with an empty edits list."
        )
