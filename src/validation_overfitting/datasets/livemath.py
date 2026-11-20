"""LiveMathematicianBench with SkillOpt's published split (train 35, val 17, test 125).

The four monthly ``qa_<month>_final.json`` files are downloaded from the
Hugging Face dataset at a fixed revision (an immutable commit). Their SHA-256
is recorded in the bundle metadata and checked against
``LIVEMATH_SHA256``. Rows are normalized by
upstream SkillOpt's own loader, so items are byte-for-byte what its
``livemathematicianbench`` environment uses.

The split is not drawn here: ``livemath_split.json`` is SkillOpt's ID split,
copied unchanged from the pinned upstream commit. Run seeds therefore share
one split; they change SkillOpt's choice shuffling, epoch order and sampling.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping, Sequence
import urllib.request

from ..evaluation.types import GradeResult, GraderExecutionError
from .base import DatasetBundle, Example
from .hub import DEFAULT_CACHE_DIR, _sha256_file

LIVEMATH_REPO = "LiveMathematicianBench/LiveMathematicianBench"
LIVEMATH_REVISION = "b72450f6ce96c26158d64d945a5d31ef7727be41"
LIVEMATH_FILES = (
    "data/202511/qa_202511_final.json",
    "data/202512/qa_202512_final.json",
    "data/202601/qa_202601_final.json",
    "data/202602/qa_202602_final.json",
)
# Content of the four files at LIVEMATH_REVISION (first verified download).
LIVEMATH_SHA256: dict[str, str] = {
    "data/202511/qa_202511_final.json": "5dafc9d65c0b593a7f3be5fc62fb7ad741bccff51f22c1fce5baa2564a0b24ea",
    "data/202512/qa_202512_final.json": "e54b5300763db319f36efd4ddc4ee97f24da1381d9de9d0a71ea815429548561",
    "data/202601/qa_202601_final.json": "15b36733086c9a348f8e3227f31a411819dfeeaee5196d618a02ce714ca29027",
    "data/202602/qa_202602_final.json": "39092b91f0045b689522d8ddcc3188ea24c33d590da79826ef7f036c71e52611",
}
SPLIT_FILE = Path(__file__).with_name("livemath_split.json")
SPLIT_NAMES = {"train": "train", "validation": "val", "test": "test"}


def _upstream_loader() -> Any:
    try:
        from skillopt.envs.livemathematicianbench import dataloader
    except ImportError as exc:
        raise ImportError(
            "LiveMathematicianBench uses SkillOpt's loader; install with pip install -e '.[skillopt]'"
        ) from exc
    return dataloader


def split_manifest() -> dict[str, Any]:
    return json.loads(SPLIT_FILE.read_text(encoding="utf-8"))


def _download(path: str, cache_dir: str | Path | None = None) -> Path:
    """Revision-pinned download into ``<cache>/livemath/<revision>/``; HF_TOKEN if set."""
    directory = Path(cache_dir or DEFAULT_CACHE_DIR).expanduser() / "livemath" / LIVEMATH_REVISION
    target = directory / Path(path).name
    if not target.exists():
        directory.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{LIVEMATH_REPO}/resolve/{LIVEMATH_REVISION}/{path}"
        request = urllib.request.Request(url)
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        fd, temp = tempfile.mkstemp(prefix=f".{target.name}.", dir=directory)
        try:
            with os.fdopen(fd, "wb") as stream, urllib.request.urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, stream)
            os.replace(temp, target)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    expected = LIVEMATH_SHA256.get(path)
    if expected and _sha256_file(target) != expected:
        raise ValueError(f"{target} does not match the pinned SHA-256 {expected}; delete it to download again")
    return target


def _normalized_rows(rows: Mapping[str, Any] | None, cache_dir: str | Path | None) -> tuple[list[dict], dict[str, str]]:
    loader = _upstream_loader()
    if rows is not None:
        if "raw" not in rows:
            raise ValueError("LiveMathematicianBench fixture needs 'raw': {source_file: [rows]}")
        files = {name: list(items) for name, items in rows["raw"].items()}
        hashes = {name: "fixture" for name in files}
        with tempfile.TemporaryDirectory() as temp:
            for name, items in files.items():
                (Path(temp) / Path(name).name).write_text(json.dumps(items), encoding="utf-8")
            normalized = loader.load_items(temp)
        sources = {Path(name).name: name for name in files}
    else:
        paths = {name: _download(name, cache_dir) for name in LIVEMATH_FILES}
        hashes = {name: _sha256_file(path) for name, path in paths.items()}
        directory = next(iter(paths.values())).parent
        normalized = loader.load_items(str(directory))
        sources = {Path(name).name: name for name in LIVEMATH_FILES}
    for item in normalized:
        # Upstream records the absolute local path; keep the repository path.
        item["source_path"] = sources.get(Path(item["source_path"]).name, item["source_path"])
    return normalized, hashes


def _example(item: dict) -> Example:
    choices = "\n".join(f"({choice['label']}) {choice['text']}" for choice in item["choices"])
    kinds = item.get("theorem_type") or ["math_mcq"]
    return Example(
        id=str(item["id"]), domain="livemath",
        task=f"{item['question']}\n\nAnswer choices:\n{choices}",
        # The complete upstream item: SkillOpt's environment reads it from the
        # materialized split; theorem/sketch reach the optimizer only for train.
        grading_payload={"format": "livemath_choice", "item": item},
        category=str(kinds[0]),
    )


class LiveMathDataset:
    """LiveMathematicianBench on SkillOpt's fixed published split."""

    name = "livemath"
    instruction = "Provide the final answer inside <answer>...</answer> tags."

    def load(
        self,
        seed: int,
        *,
        rows_by_split: Mapping[str, Any] | None = None,
        cache_dir: str | Path | None = None,
        split_seed: int = 0,
        **options: Any,
    ) -> DatasetBundle:
        if options:
            raise ValueError(f"LiveMathematicianBench takes no options {sorted(options)}")
        manifest = split_manifest()
        items, hashes = _normalized_rows(rows_by_split, cache_dir)
        by_id: dict[str, dict] = {}
        for item in items:
            if str(item["id"]) in by_id:
                raise ValueError(f"duplicate LiveMathematicianBench ID {item['id']!r}")
            by_id[str(item["id"])] = item
        splits: dict[str, tuple[Example, ...]] = {}
        for split, upstream in SPLIT_NAMES.items():
            entries = manifest["splits"][upstream]
            missing = [entry["id"] for entry in entries if entry["id"] not in by_id]
            if missing:
                raise ValueError(f"source rows lack split IDs {missing[:5]} ({len(missing)} missing)")
            wrong = [entry["id"] for entry in entries if by_id[entry["id"]]["source_path"] != entry["source_file"]]
            if wrong:
                raise ValueError(f"split IDs come from unexpected files: {wrong[:5]}")
            splits[split] = tuple(_example(by_id[entry["id"]]) for entry in entries)
        used = {example.id for examples in splits.values() for example in examples}
        return DatasetBundle(
            name=self.name, train=splits["train"], validation=splits["validation"], test=splits["test"],
            revision="fixture" if rows_by_split is not None else LIVEMATH_REVISION, seed=seed,
            metadata={
                "source_repo": LIVEMATH_REPO, "source_revision": LIVEMATH_REVISION,
                "source_sha256": hashes, "source_items": len(items), "unused_items": len(items) - len(used),
                "split": "skillopt_id_split", "split_file_sha256": _sha256_file(SPLIT_FILE),
                "upstream_split_commit": manifest["upstream_commit"],
                "upstream_split_seed": manifest["manifest"]["split_seed"],
                "split_sizes": {split: len(examples) for split, examples in splits.items()},
                "configured_split_seed_ignored": split_seed,
            },
        )

    def grade(self, examples: Sequence[Example], predictions: Sequence[str]) -> list[GradeResult]:
        """Upstream's evaluator on the unshuffled item (runs grade shuffled items upstream)."""
        try:
            from skillopt.envs.livemathematicianbench.evaluator import evaluate
        except ImportError as exc:
            raise GraderExecutionError("install the skillopt extra for LiveMathematicianBench grading") from exc
        results = []
        for example, prediction in zip(examples, predictions, strict=True):
            item = example.grading_payload["item"]
            outcome = evaluate(prediction, item["correct_choice"], item["choices"])
            results.append(GradeResult(correct=bool(outcome["em"]), details={
                "grader": "skillopt-livemathematicianbench", "gold_answer": outcome["correct_label"],
                "predicted_label": outcome["predicted_label"]}))
        return results


def split_items(examples: Sequence[Example]) -> list[dict]:
    """Upstream item dicts of these examples, in order."""
    return [dict(example.grading_payload["item"]) for example in examples]


__all__ = ["LIVEMATH_FILES", "LIVEMATH_REVISION", "LiveMathDataset", "split_items", "split_manifest"]
