import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("skillopt")
from skillopt.model import openai_compatible_backend as transport
from validation_overfitting.datasets import load_dataset_bundle
from validation_overfitting.datasets.livemath import extract_answer
from validation_overfitting import livemath_plateau as pilot
from validation_overfitting.skillopt import backend


def fixture_bundle():
    rows = [dict(month="202603", no=i, paper_link=f"https://arxiv.org/abs/2603.{i//2:05d}v{i%2+1}",
                 theorem_type=["Existence"], mcq=dict(question=f"Question {i}",
                 correct_choice={"text": "correct"}, choices=[{"text": f"other {j}"} for j in range(4)]))
            for i in range(120)]
    return load_dataset_bundle("livemath", 0, rows_by_split={"train": rows})


def test_grouping_and_grading():
    bundle = fixture_bundle()
    parts = bundle.metadata["partition_ids"]
    papers = bundle.metadata["source_paper_ids"]
    groups = [{papers[key] for key in part} for part in parts.values()]
    assert sum(map(len, groups)) == len(set.union(*groups)) == 60
    assert list(map(len, parts.values())) == [90, 12, 6, 12]
    for ex in bundle.train:
        assert f"{ex.grading_payload['answer_choice']}. correct" in ex.task
        assert all(ex.task.count(f"\n{c}. ") == 1 for c in "ABCDE")
    assert [extract_answer(s) for s in [
        r"Answer B. \boxed{e} then \boxed{D}", "boxed{a}", "The answer is: c",
        "Answer (d)", "Finally E.", "none", ""]] == ["E", "A", "C", "D", "E", None, None]


def test_live_cli_with_fake_endpoint(tmp_path, monkeypatch, capsys):
    bundle = fixture_bundle()
    monkeypatch.setattr(pilot, "load_dataset_bundle", lambda *args: bundle)
    monkeypatch.setattr(backend, "ChatTokenCounter", lambda cfg: SimpleNamespace(
        source="fixture", count=lambda *a, **kw: 128))
    def complete(role, **kw):
        assert kw["model"] == pilot.MODEL and not kw["extra_body"]["chat_template_kwargs"]["enable_thinking"]
        user = kw["messages"][-1]["content"]
        reason = "stop"
        if role == "optimizer":
            edits = [{"op": "append", "content": "Check the quantifiers and all stated hypotheses."}]
            content = json.dumps({"ready": True} if '"ready": true' in user else
                                 {"patch": {"edits": edits}, "edits": edits, "selected_indices": [0]})
        elif "Question 1\n" in user:
            content, reason = "incomplete", "length"
        else:
            content = r"\boxed{A}"
        raw = dict(model=kw["model"], choices=[dict(message=dict(role="assistant", content=content),
                                                    finish_reason=reason)])
        return SimpleNamespace(model_dump=lambda **kwargs: raw)
    monkeypatch.setattr(transport, "_get_client", lambda role: SimpleNamespace(
        models=SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=pilot.MODEL)])),
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: complete(role, **kw)))))
    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["pilot", *args, "--output-dir", str(tmp_path)])
        pilot.main()
        capsys.readouterr()
    invoke("prepare")
    with pytest.raises(SystemExit):
        invoke("run", "--arm", "fixed")
    invoke("preflight")
    root = tmp_path / "qwen/seed_0"
    report = json.loads((root / "preflight/probe.json").read_text())
    assert report["n"] == 20 and report["passed"]
    assert report["correct"] + report["wrong"] + report["unparsed"] == 20
    for arm in pilot.harp_plateau.ARMS:
        invoke("run", "--arm", arm)
        invoke("resume", "--arm", arm)
    invoke("compare")
    comparison = json.loads((root / "comparison.json").read_text())
    assert comparison["fixed"]["refreshes"] == []
    refresh = comparison["refresh_on_plateau"]
    assert [event["epoch"] for event in refresh["refreshes"]] == [3, 6]
    assert refresh["extra_validation_predictions"] == 20
    assert refresh["accepted_updates"] == refresh["update_denominator"] == 0
    assert len(refresh["rounds"]) == 6
