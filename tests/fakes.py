"""Fake models and a fake ``dspy`` module shared by the tests; no network or DSPy needed."""

from __future__ import annotations

from types import SimpleNamespace

from validation_overfitting.datasets.base import Example


RIGHT, WRONG = "\\boxed{1}", "\\boxed{2}"


def _example(split: str, index: int, answer: str = "1") -> Example:
    return Example(
        id=f"{split}-{index}",
        domain="harp",
        task=f"{split}-{index}: compute the answer",
        grading_payload={"format": "expression", "answer": f"${answer}$"},
        category="fixture",
    )


class FakeSolver:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def solve(self, task: str, skill: str, domain: str) -> str:
        self.calls.append((task, skill, domain))
        if task.startswith("validation"):
            return RIGHT if skill == "improved" else WRONG
        if task.startswith("test"):
            return RIGHT if task.startswith("test-0") else WRONG
        return WRONG


class FakeProposer:
    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def propose(self, skill: str, records: list[dict], count: int, domain: str) -> list[str]:
        self.calls.append(records)
        if len(self.calls) == 1:
            return ["improved", "worse"]
        return ["tie", "worse"]


class FakeDSPyExample:
    def __init__(self, **fields):
        self.fields = fields
        for key, value in fields.items():
            setattr(self, key, value)
        self.input_names = ()

    def with_inputs(self, *names):
        self.input_names = names
        return self

    def inputs(self):
        return {name: self.fields[name] for name in self.input_names}


class FakeDSPyEvaluate:
    options: list[dict] = []
    suppress_metric = False

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.options.append(kwargs)

    def __call__(self, program):
        results = []
        for example in self.kwargs["devset"]:
            prediction = program(**example.inputs())
            score = False if self.suppress_metric else self.kwargs["metric"](example, prediction)
            results.append((example, prediction, score))
        # Deliberately inaccurate: selection must use exact per-example scores.
        return SimpleNamespace(score=0.0, results=results)


class FakeDSPySolver:
    supports_dspy_evaluation = True

    def __init__(self, answers):
        self.answers = answers
        self.program_inputs = []
        self.bindings = []

    def program_for(self, skill, domain):
        self.bindings.append((skill, domain))

        def program(**kwargs):
            self.program_inputs.append(kwargs)
            return SimpleNamespace(answer=self.answers[kwargs["task"]])

        return program

    def solve(self, task, skill, domain):
        raise AssertionError("DSPy evaluation should call the bound program")
