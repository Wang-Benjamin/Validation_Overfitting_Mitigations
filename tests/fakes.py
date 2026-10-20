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


SUBJECTS = ("algebra", "geometry")


def _row(index: int, **extra) -> dict:
    row = {
        "year": "2000",
        "contest": "AMC_10A",
        "number": index + 1,
        "level": 1 + index % 3,
        "subject": SUBJECTS[(index // 3) % 2],
        "problem": f"Synthetic problem {index}: compute {index} + {index}.",
        "answer": f"${2 * index}$",
        "solution_1": f"Add to get $\\boxed{{{2 * index}}}$.",
        "multiple_choice_only": False,
        "choices": None,
        "answer_choice": None,
        "other_appearances": None,
    }
    row.update(extra)
    return row


def _fixture_rows() -> list[dict]:
    """30 answerable problems in 6 (level, subject) strata, plus rows to drop."""

    rows = [_row(index) for index in range(30)]
    # Two multiple-choice-only problems: the answer needs the choices.
    for index in (0, 1):
        rows[index].update(
            multiple_choice_only=True,
            problem=f"Synthetic problem {index}: which choice is largest?",
            answer="$\\text{Increases}$",
            choices={"A": "$1$", "B": "$\\text{Increases}$", "C": "$3$", "D": "$4$", "E": "$5$"},
            answer_choice="B",
        )
    rows[7]["other_appearances"] = [{"year": "2000", "contest": "AMC_12A", "number": 4}]
    # Proof-only problems have no answer.
    rows += [_row(100, contest="USAMO", answer="", level=7), _row(101, contest="USAMO", answer=None, level=8)]
    # A repeated copy (same text and answer) and a conflicting pair (same text, different answers).
    rows.append({**rows[5], "contest": "AMC_12A"})
    rows += [
        _row(40, problem="Synthetic duplicate text.", answer="$1$"),
        _row(41, problem="Synthetic duplicate text.", answer="$2$"),
    ]
    return rows
