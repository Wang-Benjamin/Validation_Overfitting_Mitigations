"""Dataset adapters for independent MATH, BigCodeBench, and MMLU-Pro runs.

Only ``load_dataset_bundle`` performs I/O.  Importing this module never downloads
datasets, and ``rows_by_split`` permits deterministic, network-free fixture runs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
import random
import re
from typing import Any, Mapping, Sequence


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


@dataclass(frozen=True)
class Example:
    """A single prompt and private grading data; only ``task`` goes to the solver."""

    id: str
    domain: str
    task: str
    grading_payload: Mapping[str, Any]
    category: str | None = None


@dataclass(frozen=True)
class DatasetBundle:
    """One domain's disjoint splits and enough metadata to reproduce them."""

    name: str
    train: tuple[Example, ...]
    validation: tuple[Example, ...]
    test: tuple[Example, ...]
    revision: str
    seed: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def split_ids(self) -> dict[str, tuple[str, ...]]:
        return {
            split: tuple(example.id for example in getattr(self, split))
            for split in ("train", "validation", "test")
        }

    @property
    def split_hashes(self) -> dict[str, str]:
        """SHA-256 of ordered IDs and source content, including private labels."""

        return {
            split: _stable_hash(
                [
                    {
                        "id": ex.id,
                        "task": ex.task,
                        "grading_payload": ex.grading_payload,
                    }
                    for ex in getattr(self, split)
                ]
            )
            for split in ("train", "validation", "test")
        }

    def manifest(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "revision": self.revision,
            "seed": self.seed,
            "metadata": dict(self.metadata),
            "split_ids": {k: list(v) for k, v in self.split_ids.items()},
            "split_hashes": self.split_hashes,
        }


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


def _resolve_revision(repo: str, revision: str | None) -> str:
    if revision and re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError("install huggingface_hub to resolve dataset revisions") from exc
    info = HfApi().dataset_info(repo, revision=revision)
    if not info.sha:
        raise RuntimeError(f"could not resolve a commit SHA for {repo}")
    return info.sha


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


def _hf_loader():
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("install datasets to load Hugging Face datasets") from exc
    return load_dataset


def _required_text(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing nonempty {key!r} field")
    return value


def _shuffle(examples: Sequence[Example], seed: int) -> list[Example]:
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    return shuffled


def _random_70_15_15(examples: Sequence[Example], seed: int) -> tuple[tuple[Example, ...], ...]:
    shuffled = _shuffle(examples, seed)
    n_train = round(0.70 * len(shuffled))
    n_val = round(0.15 * len(shuffled))
    if min(n_train, n_val, len(shuffled) - n_train - n_val) <= 0:
        raise ValueError("dataset needs enough rows for nonempty 70/15/15 splits")
    return (tuple(shuffled[:n_train]), tuple(shuffled[n_train:n_train + n_val]), tuple(shuffled[n_train + n_val:]))


def _stratified_70_15_15(examples: Sequence[Example], seed: int) -> tuple[tuple[Example, ...], ...]:
    groups: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        groups[example.category or ""].append(example)
    ordered = {category: _shuffle(group, _category_seed(seed, category)) for category, group in sorted(groups.items())}
    total = len(examples)
    n_train, n_val = round(total * 0.70), round(total * 0.15)
    if min(n_train, n_val, total - n_train - n_val) <= 0:
        raise ValueError("dataset needs enough rows for nonempty 70/15/15 splits")
    train_quotas = _proportional_quotas({k: len(v) for k, v in ordered.items()}, n_train)
    remaining = {k: len(v) - train_quotas[k] for k, v in ordered.items()}
    val_quotas = _proportional_quotas(remaining, n_val)
    train: list[Example] = []
    validation: list[Example] = []
    test: list[Example] = []
    for category, group in ordered.items():
        train_end = train_quotas[category]
        val_end = train_end + val_quotas[category]
        train.extend(group[:train_end])
        validation.extend(group[train_end:val_end])
        test.extend(group[val_end:])
    return tuple(_shuffle(train, seed)), tuple(_shuffle(validation, seed + 1)), tuple(_shuffle(test, seed + 2))


def _proportional_quotas(group_sizes: Mapping[str, int], target: int) -> dict[str, int]:
    total = sum(group_sizes.values())
    if not 0 <= target <= total:
        raise ValueError("invalid stratified split target")
    if total == 0:
        return {group: 0 for group in group_sizes}
    ideals = {group: target * size / total for group, size in group_sizes.items()}
    quotas = {group: math.floor(ideal) for group, ideal in ideals.items()}
    remainder = target - sum(quotas.values())
    by_remainder = sorted(group_sizes, key=lambda group: (-(ideals[group] - quotas[group]), group))
    for group in by_remainder[:remainder]:
        quotas[group] += 1
    return quotas


def _category_seed(seed: int, category: str) -> int:
    digest = hashlib.sha256(f"{seed}:{category}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _assert_disjoint(bundle: DatasetBundle) -> None:
    seen_ids: dict[str, str] = {}
    seen_tasks: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        for example in getattr(bundle, split):
            if example.id in seen_ids:
                raise ValueError(f"duplicate example ID {example.id!r} in {seen_ids[example.id]} and {split}")
            seen_ids[example.id] = split
            normalized_task = re.sub(r"\s+", " ", example.task).strip()
            other_split = seen_tasks.get(normalized_task)
            if other_split is not None and other_split != split:
                raise ValueError(f"task text appears in both {other_split} and {split}: {example.id}")
            seen_tasks[normalized_task] = split


def _normalize_task(task: str) -> str:
    return re.sub(r"\s+", " ", task).strip()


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


def _deduplicate_examples(examples: Sequence[Example]) -> tuple[list[Example], list[str]]:
    """Drop exact task duplicates before repartition; reject conflicting labels."""

    by_id: dict[str, Example] = {}
    by_task: dict[str, Example] = {}
    unique: list[Example] = []
    dropped: list[str] = []
    for example in examples:
        normalized_task = re.sub(r"\s+", " ", example.task).strip()
        prior = by_id.get(example.id) or by_task.get(normalized_task)
        if prior is None:
            by_id[example.id] = example
            by_task[normalized_task] = example
            unique.append(example)
            continue
        prior_payload = dict(prior.grading_payload)
        example_payload = dict(example.grading_payload)
        if prior.domain == "bigcodebench" and example.domain == "bigcodebench":
            prior_payload["problem"] = {k: v for k, v in prior_payload["problem"].items() if k != "task_id"}
            example_payload["problem"] = {k: v for k, v in example_payload["problem"].items() if k != "task_id"}
        if (
            prior.task != example.task
            or prior.category != example.category
            or _stable_hash(prior_payload) != _stable_hash(example_payload)
        ):
            raise ValueError(f"duplicate task or ID has conflicting labels: {prior.id} vs {example.id}")
        dropped.append(example.id)
    return unique, dropped
