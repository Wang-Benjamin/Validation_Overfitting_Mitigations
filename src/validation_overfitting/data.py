"""Dataset adapters for independent MATH, BigCodeBench, and MMLU-Pro runs.

Only ``load_dataset_bundle`` performs I/O.  Importing this module never downloads
datasets, and ``rows_by_split`` permits deterministic, network-free fixture runs.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .datasets.base import DatasetBundle, Example
from .datasets.hub import _hf_loader, _required_text, _resolve_revision
from .datasets.splits import (
    _assert_disjoint,
    _category_seed,
    _deduplicate_examples,
    _normalize_task,
    _proportional_quotas,
    _random_70_15_15,
    _shuffle,
    _stratified_70_15_15,
)
from .utils.hashing import _stable_hash


MATH_REPO = "baber/hendrycks_math"
BIGCODE_REPO = "bigcode/bigcodebench"
MMLU_REPO = "TIGER-Lab/MMLU-Pro"
MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


def load_dataset_bundle(
    name: str,
    seed: int,
    validation_fraction: float = 0.15,
    revision: str | None = None,
    bigcode_version: str = "v0.1.4",
    rows_by_split: Mapping[str, Any] | None = None,
) -> DatasetBundle:
    """Load one dataset and make fixed, disjoint splits.

    ``name`` accepts ``math``, ``bigcodebench``, or ``mmlu_pro`` (with common
    punctuation variants).  For MATH, validation is taken only from published
    training data.  The other datasets use seeded 70/15/15 repartitions.
    ``rows_by_split`` bypasses Hugging Face and accepts its split-shaped rows.
    """

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    normalized = re.sub(r"[^a-z0-9]", "", name.lower())
    aliases = {
        "math": "math",
        "hendrycksmath": "math",
        "bigcodebench": "bigcodebench",
        "bigcodebenchinstruct": "bigcodebench",
        "mmlupro": "mmlu_pro",
    }
    if normalized not in aliases:
        raise ValueError(f"unsupported dataset: {name!r}")
    dataset = aliases[normalized]
    repo = {"math": MATH_REPO, "bigcodebench": BIGCODE_REPO, "mmlu_pro": MMLU_REPO}[dataset]
    if rows_by_split is not None:
        pinned_revision = revision or "fixture"
    else:
        # baber/hendrycks_math's main branch is a legacy dataset script. The
        # maintained auto-converted Parquet ref is loadable by datasets>=5.
        source_ref = revision or ("refs/convert/parquet" if dataset == "math" else None)
        pinned_revision = _resolve_revision(repo, source_ref)

    if dataset == "math":
        source = _load_math_rows(rows_by_split, pinned_revision)
        published_train = []
        published_test = []
        for subject, splits in source.items():
            for split, destination in (("train", published_train), ("test", published_test)):
                for index, row in enumerate(splits[split]):
                    destination.append(
                        Example(
                            id=f"math/{subject}/{split}/{index}",
                            domain="math",
                            task=_required_text(row, "problem"),
                            grading_payload={"solution": _required_text(row, "solution")},
                            category=str(row.get("type") or subject),
                        )
                    )
        # The published MATH training split repeats some problems, and a few
        # may also appear in the published test split. Remove them before the
        # seeded split so one problem never lands in two splits.
        published_train_count = len(published_train)
        usable_train, dropped_train_ids = _deduplicate_math_train(published_train, published_test)
        if rows_by_split is None and (published_train_count, len(published_test)) != (7500, 5000):
            raise ValueError("published MATH split counts changed; expected 7500 train / 5000 test")
        shuffled = _shuffle(usable_train, seed)
        n_val = round(len(shuffled) * validation_fraction)
        if n_val == 0 or n_val == len(shuffled):
            raise ValueError("MATH needs at least one training and one validation example")
        bundle = DatasetBundle(
            name=dataset,
            train=tuple(shuffled[n_val:]),
            validation=tuple(shuffled[:n_val]),
            test=tuple(published_test),
            revision=pinned_revision,
            seed=seed,
            metadata={
                "source_repo": repo,
                "published_train_count": published_train_count,
                "published_test_count": len(published_test),
                "validation_fraction_of_published_train": validation_fraction,
                "deduplicated_count": sum(len(ids) for ids in dropped_train_ids.values()),
                "dropped_train_ids": dropped_train_ids,
            },
        )
    elif dataset == "bigcodebench":
        rows = _load_bigcode_rows(rows_by_split, pinned_revision, bigcode_version)
        examples = [
            Example(
                id=_required_text(row, "task_id"),
                domain="bigcodebench",
                task=_required_text(row, "instruct_prompt"),
                grading_payload={
                    # The official evaluator supports BIGCODEBENCH_OVERRIDE_PATH.
                    # Preserve the exact pinned problem for an offline container.
                    "problem": dict(row),
                    "dataset_version": bigcode_version,
                },
            )
            for row in rows
        ]
        examples, dropped_ids = _deduplicate_examples(examples)
        train, validation, test = _random_70_15_15(examples, seed)
        bundle = DatasetBundle(
            name=dataset,
            train=train,
            validation=validation,
            test=test,
            revision=pinned_revision,
            seed=seed,
            metadata={
                "source_repo": repo,
                "dataset_version": bigcode_version,
                "format": "instruct",
                "deduplicated_count": len(dropped_ids),
                "dropped_duplicate_ids": dropped_ids,
            },
        )
    else:
        rows = _load_mmlu_rows(rows_by_split, pinned_revision)
        examples = []
        for source_split in ("validation", "test"):
            for index, row in enumerate(rows[source_split]):
                raw_options = row.get("options")
                if not isinstance(raw_options, (list, tuple)):
                    raise ValueError("MMLU-Pro options must be a list")
                options = [
                    (chr(ord("A") + option_index), str(option))
                    for option_index, option in enumerate(raw_options)
                    if str(option).strip() != "N/A"
                ]
                answer = _required_text(row, "answer").strip().upper()
                valid_choices = [letter for letter, _ in options]
                if answer not in valid_choices:
                    raise ValueError(f"MMLU-Pro answer {answer!r} is outside visible options")
                answer_index = row.get("answer_index")
                if answer_index is not None and answer_index != ord(answer) - ord("A"):
                    raise ValueError(f"MMLU-Pro answer and answer_index disagree for question {index}")
                question = _required_text(row, "question")
                task = "Question: " + question + "\nOptions:\n" + "\n".join(
                    f"{letter}. {option}" for letter, option in options
                )
                examples.append(
                    Example(
                        id=f"mmlu_pro/{source_split}/{row.get('question_id', index)}",
                        domain="mmlu_pro",
                        task=task,
                        grading_payload={
                            "answer": answer,
                            "options_count": len(raw_options),
                            "valid_choices": valid_choices,
                        },
                        category=_required_text(row, "category"),
                    )
                )
        examples, dropped_ids = _deduplicate_examples(examples)
        train, validation, test = _stratified_70_15_15(examples, seed)
        bundle = DatasetBundle(
            name=dataset,
            train=train,
            validation=validation,
            test=test,
            revision=pinned_revision,
            seed=seed,
            metadata={
                "source_repo": repo,
                "original_split_counts": {k: len(v) for k, v in rows.items()},
                "repartitioned": True,
                "stratification": "category",
                "leaderboard_comparable": False,
                "deduplicated_count": len(dropped_ids),
                "dropped_duplicate_ids": dropped_ids,
            },
        )

    _assert_disjoint(bundle)
    return bundle


def _load_math_rows(rows: Mapping[str, Any] | None, revision: str) -> Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]:
    if rows is not None:
        if "train" in rows and "test" in rows:
            return {"fixture": {"train": rows["train"], "test": rows["test"]}}
        for subject, splits in rows.items():
            if not isinstance(splits, Mapping) or "train" not in splits or "test" not in splits:
                raise ValueError(f"MATH fixture subject {subject!r} needs train and test rows")
        return rows
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise RuntimeError("install huggingface_hub to download pinned MATH Parquet files") from exc
    available = HfApi().list_repo_files(MATH_REPO, repo_type="dataset", revision=revision)
    load_dataset = _hf_loader()
    result = {}
    for subject in MATH_SUBJECTS:
        result[subject] = {}
        for split in ("train", "test"):
            prefix = f"{subject}/{split}/"
            filenames = sorted(path for path in available if path.startswith(prefix) and path.endswith(".parquet"))
            if not filenames:
                raise ValueError(
                    f"MATH revision {revision} has no {prefix}*.parquet files; "
                    "use a commit from refs/convert/parquet"
                )
            paths = [
                hf_hub_download(MATH_REPO, filename=filename, repo_type="dataset", revision=revision)
                for filename in filenames
            ]
            result[subject][split] = load_dataset("parquet", data_files={split: paths}, split=split)
    return result


def _load_bigcode_rows(rows: Mapping[str, Any] | None, revision: str, version: str) -> Sequence[Mapping[str, Any]]:
    if rows is not None:
        for key in (version, "all", "train"):
            if key in rows:
                return rows[key]
        raise ValueError(f"BigCodeBench fixture needs {version!r}, 'all', or 'train' rows")
    return _hf_loader()(BIGCODE_REPO, split=version, revision=revision)


def _load_mmlu_rows(rows: Mapping[str, Any] | None, revision: str) -> Mapping[str, Sequence[Mapping[str, Any]]]:
    if rows is not None:
        if "test" not in rows or "validation" not in rows:
            raise ValueError("MMLU-Pro fixture needs validation and test rows")
        return {"validation": rows["validation"], "test": rows["test"]}
    load_dataset = _hf_loader()
    return {
        split: load_dataset(MMLU_REPO, split=split, revision=revision)
        for split in ("validation", "test")
    }


def _deduplicate_math_train(
    train: Sequence[Example], test: Sequence[Example]
) -> tuple[list[Example], dict[str, list[str]]]:
    """Drop repeated MATH training problems before the train/validation split.

    A training problem whose text is also in the published test split is dropped.
    Repeated training problems keep their first copy when every copy has the same
    boxed answer; when the boxed answers differ, the label is ambiguous and every
    copy is dropped.
    """

    from .graders import extract_last_boxed

    test_tasks = {_normalize_task(example.task) for example in test}
    groups: dict[str, list[Example]] = {}
    for example in train:
        groups.setdefault(_normalize_task(example.task), []).append(example)

    kept: list[Example] = []
    dropped: dict[str, list[str]] = {
        "overlaps_test": [],
        "repeated_in_train": [],
        "conflicting_answers": [],
    }

    for task, group in groups.items():
        if task in test_tasks:
            dropped["overlaps_test"].extend(example.id for example in group)
            continue

        answers = {
            re.sub(r"\s+", "", extract_last_boxed(str(example.grading_payload["solution"])) or "")
            for example in group
        }
        if len(answers) > 1:
            dropped["conflicting_answers"].extend(example.id for example in group)
            continue

        kept.append(group[0])
        dropped["repeated_in_train"].extend(example.id for example in group[1:])

    return kept, dropped


# The moved split and source helpers stay importable from this module.
__all__ = [
    "BIGCODE_REPO",
    "MATH_REPO",
    "MATH_SUBJECTS",
    "MMLU_REPO",
    "DatasetBundle",
    "Example",
    "load_dataset_bundle",
    "_assert_disjoint",
    "_category_seed",
    "_deduplicate_examples",
    "_hf_loader",
    "_normalize_task",
    "_proportional_quotas",
    "_random_70_15_15",
    "_required_text",
    "_resolve_revision",
    "_shuffle",
    "_stable_hash",
    "_stratified_70_15_15",
]
