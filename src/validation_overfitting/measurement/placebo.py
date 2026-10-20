"""Placebo selection control: the winner's curse of picking 1 of k neutral skills.

Fixed neutral skills (format-only advice, no math content) are each scored
once on the full validation and full test splits. For every validation
fraction, the fraction's selected questions are taken from those answers (no
extra model calls), the placebo with the highest validation accuracy is
picked, and its validation and test gains over the empty skill are recorded.
Since no placebo should truly help, the validation gain minus the test gain
is the selection (winner's-curse) effect on that validation size.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..datasets.base import DatasetBundle
from ..datasets.splits import validation_subset
from ..evaluation.evaluate import evaluate_pass
from ..optimization.acceptance import AcceptanceRule
from ..optimization.baseline import SharedBaseline
from ..results.checkpoints import StageCheckpoint
from ..utils.io import _atomic_write, _load_jsonl
from ..utils.progress import progress
from .noise import _correctness_file


def load_placebo_skills(path: str | Path) -> list[dict[str, str]]:
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    skills = raw.get("skills") if isinstance(raw, dict) else None
    if not isinstance(skills, list) or not skills:
        raise ValueError(f"{path} needs a nonempty `skills` list")
    names = [skill.get("name") for skill in skills]
    if any(not isinstance(skill.get("text"), str) or not skill["text"].strip() for skill in skills) \
            or len(set(names)) != len(names) or not all(names):
        raise ValueError(f"{path}: every placebo skill needs a unique name and a nonempty text")
    return [{"name": str(skill["name"]), "text": skill["text"].strip()} for skill in skills]


def _score_placebos(directory: Path, bundle: DatasetBundle, skills: Sequence[Mapping[str, str]], solver: Any) -> None:
    checkpoint = StageCheckpoint(directory / "checkpoints")
    for skill in skills:
        for split, examples in (("validation", bundle.validation), ("test", bundle.test)):
            path = directory / f"placebo_{skill['name']}_{split}.jsonl"
            if path.exists():
                continue
            progress(f"placebo {skill['name']}: scoring {len(examples)} {split} questions")
            _, records = evaluate_pass(
                examples, solver=solver, skill=skill["text"],
                answer_log=checkpoint.answers(f"placebo_{skill['name']}_{split}"),
            )
            _correctness_file(path, records)
    checkpoint.remove()


def measure_placebo(
    directory: str | Path,
    bundle: DatasetBundle,
    baseline: SharedBaseline,
    *,
    solver: Any,
    skills: Sequence[Mapping[str, str]],
    fractions: Sequence[float],
    seed: int,
    rule: AcceptanceRule,
) -> dict[str, Any]:
    """Score the placebos (resumable) and write ``placebo_report.json``."""

    directory = Path(directory)
    _score_placebos(directory, bundle, skills, solver)
    correct = {
        (skill["name"], split): {
            record["id"]: bool(record["correct"])
            for record in _load_jsonl(directory / f"placebo_{skill['name']}_{split}.jsonl")
        }
        for skill in skills
        for split in ("validation", "test")
    }
    empty_test = baseline.test_accuracy
    report: dict[str, Any] = {
        "dataset": bundle.name,
        "seed": seed,
        "acceptance": rule.method,
        "placebo_skills": list(skills),
        "test_accuracies": {
            skill["name"]: sum(correct[(skill["name"], "test")].values()) / len(bundle.test) for skill in skills
        },
        "fractions": {},
    }
    for fraction in fractions:
        selected = validation_subset(bundle.validation, fraction, seed)
        empty_validation = baseline.validation_accuracy(selected)
        validation = [
            sum(correct[(skill["name"], "validation")][example.id] for example in selected) / len(selected)
            for skill in skills
        ]
        # The rule picks the winner from validation accuracies only.
        decision = rule.decide(validation, empty_validation)
        winner = skills[decision.best_index]["name"]
        validation_gain = validation[decision.best_index] - empty_validation
        test_gain = report["test_accuracies"][winner] - empty_test
        report["fractions"][f"{fraction:g}"] = {
            "validation_size": len(selected),
            "placebo_validation_accuracies": dict(zip((skill["name"] for skill in skills), validation)),
            "selected_placebo": winner,
            "validation_gain": validation_gain,
            "test_gain": test_gain,
            "winners_curse": validation_gain - test_gain,
            "accepted": decision.accepted,
            "test_did_not_rise": test_gain <= 0,
        }
    _atomic_write(directory / "placebo_report.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return report
