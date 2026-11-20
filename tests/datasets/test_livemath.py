"""Exact SkillOpt membership, MCQ normalization, and held-out privacy."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from validation_overfitting.config import DatasetConfig
from validation_overfitting.datasets import REGISTRY, load_dataset_bundle
from validation_overfitting.datasets.base import reference_solution
from validation_overfitting.datasets.hub import download_pinned
from validation_overfitting.datasets.livemath import LIVEMATH_MANIFEST_PATH
import validation_overfitting.datasets.livemath as livemath
from validation_overfitting.evaluation.grading import grade_many
from validation_overfitting.skillopt.config import load_config
from validation_overfitting.skillopt.runner import _validation, estimate
from validation_overfitting.utils.hashing import _stable_hash


def fixture_rows():
    manifest = json.loads(LIVEMATH_MANIFEST_PATH.read_text())
    rows = []
    for ids in manifest["split_ids"].values():
        for item_id in ids:
            month, number = item_id.split(":")
            rows.append({
                "month": month, "no": int(number),
                "theorem_type": ["Universal" if int(number) % 2 else "Existence", "Bound"],
                "theorem": f"PRIVATE_THEOREM_{item_id}", "sketch": f"PRIVATE_SKETCH_{item_id}",
                "mcq": {"question": f"Synthetic question {item_id}: which statement follows?",
                        "choices": [{"label": label, "text": f"Distractor {label}"} for label in "BCDE"],
                        "correct_choice": {"label": "A", "text": "The strongest true result"}},
            })
    return rows


def load(seed=0, rows=None, **kwargs):
    return load_dataset_bundle("LiveMath", seed,
                               rows_by_split={"raw": fixture_rows() if rows is None else rows}, **kwargs)


def test_exact_released_ids_order_counts_and_seed_independence():
    first, other = load(), load(seed=17)
    assert [len(first.split_ids[split]) for split in ("train", "validation", "test")] == [35, 17, 125]
    # Hashes of the ordered IDs fetched from the pinned upstream split files.
    assert {split: _stable_hash(ids) for split, ids in first.split_ids.items()} == {
        "train": "e114d6d05dcf4f2454361251ed6d5169235d48b53996a9551f52d05406326ef2",
        "validation": "fbc35b69c6d156f874e44fe64b16a7063ab102d5bd56ab80263e58d536548e00",
        "test": "d12ba0ae485c5b811023ef0b3de40f2a9e90e11102157322a7fe226db4a5f951",
    }
    assert first.split_ids == other.split_ids
    assert first.split_hashes == other.split_hashes
    assert first.manifest() == load().manifest()
    assert first.split_hashes == load(rows=list(reversed(fixture_rows()))).split_hashes
    assert first.split_hashes == load_dataset_bundle(
        "LiveMathematicianBench", 0, rows_by_split={"raw": fixture_rows()}).split_hashes
    assert first.metadata["split"] == "skillopt_manifest"
    assert first.metadata["split_seed"] == first.metadata["choice_shuffle_seed"] == 42


def test_reconstructs_and_shuffles_correct_option_without_reference_leakage():
    bundle = load()
    examples = bundle.train + bundle.validation + bundle.test
    assert {ex.grading_payload["answer_choice"] for ex in examples} == set("ABCDE")
    for example in examples:
        payload = example.grading_payload
        assert example.domain == "livemath"
        assert len(payload["choices"]) == 5
        assert [choice["label"] for choice in payload["choices"]] == list("ABCDE")
        assert next(choice["text"] for choice in payload["choices"]
                    if choice["label"] == payload["answer_choice"]) == payload["answer"]
        assert f"{payload['answer_choice']}. {payload['answer']}" in example.task
        assert "PRIVATE_" not in example.task
    assert all("PRIVATE_THEOREM_" in reference_solution(ex) and "PRIVATE_SKETCH_" in reference_solution(ex)
               for ex in bundle.train)
    assert all(not ex.private_metadata for ex in bundle.validation + bundle.test)
    assert all(result.correct for result in grade_many(examples, [
        f"<answer>{ex.grading_payload['answer_choice']}</answer>" for ex in examples]))


@pytest.mark.parametrize("mutation,match", [
    (lambda rows: rows.pop(), "missing="),
    (lambda rows: rows.append(rows[0]), "Duplicate"),
    (lambda rows: rows[0].update(no=999), "extra="),
    (lambda rows: rows[0]["mcq"].update(question=""), "question"),
    (lambda rows: rows[0]["mcq"]["correct_choice"].update(text=""), "missing its correct"),
    (lambda rows: rows[0]["mcq"]["choices"].append({"label": "B", "text": "Duplicate"}), "duplicate choice"),
])
def test_malformed_or_changed_source_fails_instead_of_changing_split(mutation, match):
    rows = fixture_rows()
    mutation(rows)
    with pytest.raises(ValueError, match=match):
        load(rows=rows)


def test_source_with_correct_option_already_present_is_not_duplicated():
    rows = fixture_rows()
    rows[0]["mcq"]["choices"].insert(0, dict(rows[0]["mcq"]["correct_choice"]))
    assert load(rows=rows).split_hashes == load().split_hashes
    rows[0]["mcq"]["correct_choice"]["text"] = "Inconsistent answer"
    with pytest.raises(ValueError, match="inconsistent"):
        load(rows=rows)


@pytest.mark.parametrize("prediction,correct", [
    ("<answer>B</answer>", True),
    ("Earlier <answer>A</answer>\nFinal <ANSWER> b </ANSWER>", True),
    ("Reasoning\nB.", True),
    ("B because the hypotheses hold", True),
    ("the strongest true result", True),
    ("<answer>A</answer>", False),
    ("<answer>A</answer>\n<answer>C</answer>", False),
    (r"\boxed{B}", False),
    ("No final answer", False),
    ("", False),
])
def test_grading_matches_skillopt_answer_tag_and_last_line_contract(prediction, correct):
    example = replace(load().train[0], grading_payload={
        "format": "choice", "answer_choice": "B", "answer": "The strongest true result",
        "choices": [{"label": "A", "text": "Wrong"}, {"label": "B", "text": "The strongest true result"}],
    })
    assert grade_many([example], [prediction])[0].correct is correct


def test_verified_source_cache_and_provenance(tmp_path, monkeypatch):
    source = tmp_path / "livemath.json"
    source.write_text(json.dumps(fixture_rows()))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    cache = tmp_path / "cache"
    monkeypatch.setattr(livemath, "download_pinned", lambda url, sha: download_pinned(url, sha, cache))
    bundle = load_dataset_bundle("livemath", 0, source_url=source.as_uri(), sha256=digest)
    assert bundle.revision == digest
    assert bundle.split_hashes == load().split_hashes
    source.unlink()
    assert load_dataset_bundle("livemath", 0, source_url=source.as_uri(), sha256=digest).manifest() == bundle.manifest()
    next(cache.iterdir()).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="delete it"):
        load_dataset_bundle("livemath", 0, source_url=source.as_uri(), sha256=digest)


def test_default_downloads_each_pinned_month(tmp_path, monkeypatch):
    manifest = json.loads(LIVEMATH_MANIFEST_PATH.read_text())
    calls = []
    rows = fixture_rows()

    def download(url, sha):
        source_file = url.split("/resolve/")[1].split("/", 1)[1]
        assert manifest["source_revision"] in url
        assert sha == manifest["source_sha256"][source_file]
        calls.append(source_file)
        path = tmp_path / Path(source_file).name
        month = source_file.split("/")[1]
        path.write_text(json.dumps([row for row in rows if row["month"] == month]))
        return path

    monkeypatch.setattr(livemath, "download_pinned", download)
    bundle = load_dataset_bundle("livemath", 0)
    assert calls == manifest["source_files"]
    assert bundle.revision == manifest["source_revision"]
    assert bundle.split_hashes == load().split_hashes


def test_configs_and_ensemble_keep_released_validation_and_test(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    standard = load_config(root / "configs/skillopt_livemath.yaml")
    pooled = load_config(root / "configs/skillopt_livemath_multi_holdout.yaml")
    smoke = load_config(root / "configs/skillopt_livemath_smoke.yaml")
    assert standard.datasets == (DatasetConfig("livemath", split="skillopt_manifest", split_seed=42),)
    assert standard.models[0].model == "openai/Qwen/Qwen3-4B"
    assert not standard.models[0].enable_thinking
    assert standard.train_examples == 35
    assert standard.models == pooled.models == smoke.models
    assert standard.epochs == pooled.epochs
    assert smoke.epochs == 1 and smoke.batch_size == smoke.train_examples == 8
    assert pooled.validation_fractions == (1.0,)
    assert pooled.validation_holdouts == 3 and pooled.validation_holdout_strategy == "majority_pooled"
    bundle = load()
    selected, ensemble = _validation(pooled, bundle, 1.0, 0)
    assert {ex.id for ex in selected} == set(bundle.split_ids["validation"])
    assert [len(ids) for ids in ensemble.partitions] == [6, 6, 5]
    assert ensemble.required_votes == 2
    assert {item_id for ids in ensemble.partitions for item_id in ids} == set(bundle.split_ids["validation"])
    assert not set(bundle.split_ids["train"] + bundle.split_ids["test"]) & {ex.id for ex in selected}
    monkeypatch.setattr("validation_overfitting.skillopt.runner.load_dataset_bundle", lambda *a, **kw: bundle)
    result = estimate(replace(pooled, output_dir=str(tmp_path)), {"seeds": [0]})[0]
    assert result["test_size"] == 125 and result["validation_size"] == 17
    assert result["validation_holdout_sizes"] == [6, 6, 5]
    assert result["train_examples_per_epoch"] == 35 and result["steps_per_epoch"] == 1
    assert "<answer>" in REGISTRY["livemath"].instruction


def test_rejects_incompatible_split_configuration():
    assert DatasetConfig("livemath").split_seed == 42
    assert DatasetConfig("harp").split_seed == DatasetConfig("math").split_seed == 0
    for options in ({"split_seed": 0}, {"split": "stratified_70_15_15"},
                    {"stratify_by": ["level", "subject"]}):
        with pytest.raises(ValueError):
            DatasetConfig("livemath", **options)
    with pytest.raises(ValueError, match="split_seed"):
        load(split_seed=0)
    with pytest.raises(ValueError, match="'raw'"):
        load_dataset_bundle("livemath", 0, rows_by_split={"train": []})
