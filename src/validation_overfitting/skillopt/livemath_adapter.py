"""LiveMath MCQ rollout and reflection on the shared SkillOpt integration."""

from ..datasets.livemath import INSTRUCTION
from .adapter import HarpAdapter


class LiveMathAdapter(HarpAdapter):
    instruction = INSTRUCTION

    @staticmethod
    def _math_prompt() -> str:
        return (
            "These are LiveMath research mathematics multiple-choice problems. Diagnose mistakes in "
            "quantifiers, hypotheses, extremal wording, equality conditions, and option comparison "
            "using the supplied training references. Answers must end in <answer>choice label</answer>. "
            "Distinguish faulty mathematics from answer extraction failures. Encode concise reusable "
            "solving/checking procedures; never copy problem-specific numbers, answers, theorem "
            "statements, or proof sketches into the skill. A missing patch must be represented by "
            "a valid JSON patch with an empty edits list."
        )
