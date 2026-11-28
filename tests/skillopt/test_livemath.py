"""LiveMathematicianBench through SkillOpt's own environment."""

import hashlib
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation_overfitting.config import DatasetConfig
from validation_overfitting.datasets import livemath as livemath_data
from validation_overfitting.datasets import load_dataset_bundle
from validation_overfitting.skillopt import backend as backend_module
from validation_overfitting.skillopt.config import SkillOptConfig, SkillOptModelConfig, load_config

ROOT = Path(__file__).resolve().parents[2]
# The first validation item with an even question number.
UNLUCKY_ITEM = next(entry["id"] for entry in livemath_data.split_manifest()["splits"]["val"]
                    if int(entry["id"].split(":")[1]) % 2 == 0)
SPLIT_SHA256 = "95a7239a158bafbc17c0c9a7e99684b193eac323ae571043269167bba8c6000d"


def _raw_rows():
    """One fixture row per manifest ID, in upstream's raw file format."""
    files: dict[str, list[dict]] = {}
    for entries in livemath_data.split_manifest()["splits"].values():
        for entry in entries:
            month, number = entry["id"].split(":")
            files.setdefault(entry["source_file"], []).append({
                "month": month, "no": int(number), "theorem_type": ["analysis"],
                "theorem": f"THEOREM {entry['id']}", "sketch": f"SKETCH {entry['id']}",
                "mcq": {"question": f"QUESTION {entry['id']}: which statement holds?",
                        "choices": [{"label": label, "text": f"{'right' if label == 'C' else 'wrong'} {label}"}
                                    for label in "ABCDE"],
                        "correct_choice": {"label": "C"}},
            })
    return {"raw": files}


def test_published_split_is_vendored_unchanged():
    manifest = livemath_data.split_manifest()
    assert hashlib.sha256(livemath_data.SPLIT_FILE.read_bytes()).hexdigest() == SPLIT_SHA256
    ids = {name: [entry["id"] for entry in entries] for name, entries in manifest["splits"].items()}
    assert {name: len(values) for name, values in ids.items()} == {"train": 35, "val": 17, "test": 125}
    assert len(set().union(*ids.values())) == 177
    assert manifest["manifest"]["source_revision"] == livemath_data.LIVEMATH_REVISION


def test_loader_builds_the_published_split_with_upstream_items():
    pytest.importorskip("skillopt")
    bundle = load_dataset_bundle("LiveMathematicianBench", 3, rows_by_split=_raw_rows())
    manifest = livemath_data.split_manifest()["splits"]
    assert [example.id for example in bundle.train] == [entry["id"] for entry in manifest["train"]]
    assert [example.id for example in bundle.validation] == [entry["id"] for entry in manifest["val"]]
    assert [example.id for example in bundle.test] == [entry["id"] for entry in manifest["test"]]
    item = bundle.train[0].grading_payload["item"]
    assert item["source_path"] == manifest["train"][0]["source_file"]
    assert item["correct_choice"] == {"label": "C", "text": "right C"}
    graded = livemath_data.LiveMathDataset().grade(bundle.test[:2], ["<answer>C</answer>", "<answer>A</answer>"])
    assert [result.correct for result in graded] == [True, False]


def test_loader_rejects_missing_ids():
    pytest.importorskip("skillopt")
    rows = _raw_rows()
    first = next(iter(rows["raw"]))
    rows["raw"][first] = rows["raw"][first][1:]
    with pytest.raises(ValueError, match="lack split IDs"):
        load_dataset_bundle("livemath", 0, rows_by_split=rows)


def test_livemath_dataset_config_is_restricted():
    DatasetConfig("livemath", split="skillopt_id_split")
    with pytest.raises(ValueError, match="skillopt_id_split"):
        DatasetConfig("livemath", split="stratified_70_15_15")
    with pytest.raises(ValueError, match="pinned source"):
        DatasetConfig("livemath", source_url="https://example.invalid/x.json", sha256="0" * 64)


def test_livemath_config():
    config = load_config(ROOT / "configs" / "skillopt_livemath.yaml")
    model = config.models[0]
    assert (model.model, model.max_tokens, model.target_request) == ("openai/Qwen/Qwen3.5-4B", 16384, "upstream")
    assert (model.optimizer_model, model.optimizer_reasoning_effort) == ("openai/gpt-5.5", "medium")
    assert model.optimizer_api_base == "https://openrouter.ai/api/v1"
    assert config.datasets[0].name == "livemath" and config.validation_fractions == (1.0,)
    assert (config.epochs, config.train_examples, config.batch_size, config.learning_rate) == (4, "all", 40, 4)
    assert not config.slow_update_gate and config.proposal_guidance == "none"
    assert config.candidate_test_evaluation and config.output_dir == "results_v9"
    with pytest.raises(ValueError, match="target_request"):
        SkillOptModelConfig("x", "openai/x", target_request="other")


def test_failed_calls_stop_the_run_and_are_retried_on_resume(tmp_path):
    from validation_overfitting.skillopt.livemath import _strict_rollout

    calls = []

    def rollout(items, skill, out_dir, **kwargs):
        calls.append(sorted(json.loads(line)["id"] for line in
                            (Path(out_dir) / "results.jsonl").read_text().splitlines())
                     if (Path(out_dir) / "results.jsonl").exists() else [])
        rows = [{"id": "a", "hard": 1, "fail_reason": ""},
                {"id": "b", "hard": 0, "fail_reason": "task-timeout-360s"},
                {"id": "c", "hard": 0, "fail_reason": "error: connection refused"}]
        (Path(out_dir) / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return rows

    strict = _strict_rollout(rollout)
    with pytest.raises(RuntimeError, match="1 target call"):
        strict([], "", str(tmp_path))
    kept = [json.loads(line)["id"] for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert kept == ["a", "b"]  # the timeout stays scored, as upstream
    with pytest.raises(RuntimeError):
        strict([], "", str(tmp_path))
    assert calls[-1] == ["a", "b"]


def _fake_endpoints(monkeypatch, *, lucky=False, unlucky=False, streak=0, base_mod=2):
    """Fake Qwen3.5 (right answer iff the skill has a CHECK line) and gpt-5.5.

    lucky=True: a CHECK skill is right only the first time it sees a prompt
    (one lucky validation pass), and the initial skill is right on even
    question numbers (a stable ~50%).
    unlucky=True: a CHECK skill's first pass is the initial skill's answers
    minus one validation item (one item below the incumbent), and every
    later pass is right (a better candidate with one unlucky pass).
    streak=n: a CHECK skill is right on its first n passes of a prompt and
    wrong afterwards (lucky selection passes, poor fresh passes); the initial
    skill is then right unless the question number is a multiple of base_mod
    (2: ~50%, 3: ~67%)."""
    from skillopt.model import openai_compatible_backend as transport
    from validation_overfitting.skillopt import runner

    rows = _raw_rows()
    monkeypatch.setattr(runner, "load_dataset_bundle",
                        lambda name, seed, **kw: load_dataset_bundle(name, seed, rows_by_split=rows))
    monkeypatch.setenv("OPENAI_API_KEY", "local-vllm-key")
    monkeypatch.setenv("OPTIMIZER_FIXTURE_KEY", "hosted-optimizer-secret")

    class TokenCounter:
        source = "fake_endpoint"

        def __init__(self, config):
            pass

        def count(self, messages, **kwargs):
            return sum(len(str(message.get("content", ""))) for message in messages) // 4 + 20

    monkeypatch.setattr(backend_module, "ChatTokenCounter", TokenCounter)
    target_requests, optimizer_requests = [], []

    def response(content):
        return SimpleNamespace(model_dump=lambda mode="json": {
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})

    seen: set = set()
    counts: dict = {}
    lock = threading.Lock()

    def target_create(**request):
        target_requests.append(request)
        system, user = request["messages"][0]["content"], request["messages"][-1]["content"]
        if user == "Reply with ready.":
            return response("ready")
        right = next(line[0] for line in user.splitlines() if line[1:].startswith(". right"))
        wrong = next(line[0] for line in user.splitlines() if line[1:].startswith(". wrong"))
        correct = "CHECK:" in system
        number = re.search(r"QUESTION (\d+:\d+):", user).group(1)
        if streak:
            if correct:
                with lock:
                    count = counts.get((system, user), 0)
                    counts[(system, user)] = count + 1
                correct = count < streak
            else:
                correct = int(number.split(":")[1]) % base_mod != 0 if base_mod != 2 \
                    else int(number.split(":")[1]) % 2 == 0
        elif unlucky:
            even = int(number.split(":")[1]) % 2 == 0
            if correct:
                with lock:
                    first = (system, user) not in seen
                    seen.add((system, user))
                correct = (even and number != UNLUCKY_ITEM) if first else True
            else:
                correct = even
        elif lucky:
            if correct:
                with lock:
                    correct = (system, user) not in seen
                    seen.add((system, user))
            else:
                correct = int(re.search(r"QUESTION \d+:(\d+):", user).group(1)) % 2 == 0
        return response(f"<answer>{right if correct else wrong}</answer>")

    def optimizer_create(**request):
        optimizer_requests.append(request)
        user = request["messages"][-1]["content"]
        if '"ready": true' in user:
            return response('{"ready": true}')
        edits = [{"op": "append", "content": "CHECK: compare every option with the exact theorem."},
                 *[{"op": "append", "content": f"CHECK: alternative {index}."} for index in range(4)]]
        return response(json.dumps({
            "patch": {"reasoning": "Use a reusable check.", "edits": edits},
            "edits": edits, "selected_indices": [0],
            "slow_update_content": "Keep checks that fixed training answers.",
            "meta_skill_content": "Prefer checks that improved paired training outcomes.",
        }))

    monkeypatch.setattr(transport, "_get_client", lambda role: SimpleNamespace(
        models=SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="Qwen/Qwen3.5-4B")])),
        chat=SimpleNamespace(completions=SimpleNamespace(create=target_create))))
    monkeypatch.setattr(backend_module, "make_optimizer_client", lambda optimizer, timeout: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=optimizer_create))))

    return target_requests, optimizer_requests


def _run_fixture(tmp_path, *, epochs, **overrides):
    from validation_overfitting.skillopt import runner

    config = SkillOptConfig(
        models=(SkillOptModelConfig(
            "qwen35", "openai/Qwen/Qwen3.5-4B", api_base="http://fake/v1", max_tokens=16384,
            context_window=32768, enable_thinking=True, target_request="upstream",
            optimizer_model="gpt-5.5", optimizer_api_base="http://optimizer/v1",
            optimizer_api_key_env="OPTIMIZER_FIXTURE_KEY", optimizer_reasoning_effort="medium",
            optimizer_context_window=200000, optimizer_max_tokens=16384),),
        datasets=(DatasetConfig("livemath", split="skillopt_id_split"),), seeds=(3,),
        validation_fractions=(1.0,), epochs=epochs, train_examples="all", batch_size=40, minibatch_size=8,
        workers=8, analyst_workers=4, slow_update_samples=4, slow_update_gate=False,
        output_dir=str(tmp_path), **{"proposal_guidance": "none", "candidate_test_evaluation": True, **overrides},
    )
    return runner.execute(config, plot=False)[0]


def test_livemath_pipeline_end_to_end(tmp_path, monkeypatch):
    """Real trainer and upstream LiveMathematicianBench environment; fake endpoints."""
    pytest.importorskip("skillopt")
    from validation_overfitting.skillopt import livemath

    target_requests, optimizer_requests = _fake_endpoints(monkeypatch)
    summary = _run_fixture(tmp_path, epochs=1)
    run_dir = Path(summary["run_dir"])
    assert summary["completed_epochs"] == 1
    assert (run_dir / "initial_skill.md").read_text() == livemath.initial_skill()
    split = run_dir / "data" / "livemath_split"
    assert [len(json.loads((split / name / "items.json").read_text())) for name in ("train", "val", "test")] == [35, 17, 125]

    # Upstream's target request form; Qwen3.5's server defaults decide thinking.
    rollouts = [request for request in target_requests if request["messages"][-1]["content"] != "Reply with ready."]
    assert rollouts and all(set(request) == {"model", "messages", "max_tokens", "timeout"} for request in rollouts)
    assert all(request["model"] == "Qwen/Qwen3.5-4B" and request["max_tokens"] == 16384 for request in rollouts)
    assert all(request["timeout"] == 300 for request in rollouts)
    assert all("Live Mathematical MCQ Heuristics" in request["messages"][0]["content"] for request in rollouts)

    # Only training items reach the optimizer, without theorem or proof sketch.
    # The analyst sees their trajectories (upstream #309 fix backported: the
    # pinned reader looked for predictions/<raw id> beside _mapped-<sha256>).
    optimizer_text = json.dumps([request["messages"] for request in optimizer_requests])
    train_ids = [entry["id"] for entry in livemath_data.split_manifest()["splits"]["train"]]
    assert "### Trajectory" in optimizer_text
    assert sum(f"QUESTION {item_id}:" in optimizer_text for item_id in train_ids) == 35
    held_out = [entry["id"] for name in ("val", "test") for entry in livemath_data.split_manifest()["splits"][name]]
    assert not any(f"QUESTION {item_id}:" in optimizer_text for item_id in held_out)
    assert "THEOREM " not in optimizer_text and "SKETCH " not in optimizer_text

    events = [json.loads(line) for line in (run_dir / "metrics" / "events.jsonl").read_text().splitlines()]
    baseline = events[0]
    assert baseline["validation_accuracy"] == 0 and baseline["test_accuracy"] == 0
    fast = [event for event in events if event.get("update_type") == "fast"]
    assert fast and fast[0]["accepted"] and fast[0]["candidate_test_accuracy"] == 1.0
    assert (run_dir / "test" / f"candidate_{fast[0]['event_id']}" / "results.jsonl").exists()
    selection = summary["candidate_selection"]["accepted"]
    assert selection["n"] == 1 and selection["mean_validation_delta"] == 1.0 and selection["mean_test_delta"] == 1.0
    epoch = [event for event in events if event["record_type"] == "epoch"][-1]
    assert epoch["test_accuracy"] == 1.0

    # Test choices are shuffled with the run seed, as upstream's evaluation.
    test_rows = [json.loads(line) for line in (run_dir / "test" / "baseline" / "results.jsonl").read_text().splitlines()]
    assert len(test_rows) == 125 and len({row["correct_label"] for row in test_rows}) > 1


def test_remeasure_separates_gate_luck_from_transfer(tmp_path, monkeypatch):
    """Fresh repeated measurements of every gated candidate; the run is untouched."""
    pytest.importorskip("skillopt")
    from validation_overfitting.measurement import livemath_remeasure

    target_requests, optimizer_requests = _fake_endpoints(monkeypatch)
    run_dir = Path(_run_fixture(tmp_path, epochs=2)["run_dir"])
    events_before = (run_dir / "metrics" / "events.jsonl").read_bytes()
    calls_before = len(target_requests)
    optimizer_before = len(optimizer_requests)

    report = livemath_remeasure.remeasure(run_dir, val_reps=2, test_reps=1)
    # 3 unique skills (v0, v1 = s1, s2) x (2 x 17 validation + 1 x 125 test), all fresh calls.
    assert len(target_requests) - calls_before == 3 * (2 * 17 + 125)
    assert len(optimizer_requests) == optimizer_before
    assert (run_dir / "metrics" / "events.jsonl").read_bytes() == events_before
    labels = [row["skill"] for row in report["skills"]]
    assert "v1=s1" in labels and "s2" in labels and "v0" in labels
    accepted, rejected = report["decisions"]
    assert accepted["accepted"] and accepted["remeasured_validation_delta"] == 1.0
    assert accepted["remeasured_test_delta"] == 1.0 and accepted["selection_luck"] == 0.0
    assert not rejected["accepted"] and rejected["remeasured_test_delta"] == 0.0
    assert report["accepted"]["n"] == 1 and report["rejected"]["n"] == 1

    # Rerunning resumes: nothing is asked again.
    before = len(target_requests)
    livemath_remeasure.remeasure(run_dir, val_reps=2, test_reps=1)
    assert len(target_requests) == before
    livemath_remeasure.print_report(livemath_remeasure.remeasure(run_dir, val_reps=2, test_reps=1, report_only=True))


def test_single_pass_gate_accepts_a_lucky_candidate(tmp_path, monkeypatch):
    """Upstream's gate: one lucky validation pass is enough to accept."""
    pytest.importorskip("skillopt")
    _fake_endpoints(monkeypatch, lucky=True)
    run_dir = Path(_run_fixture(tmp_path, epochs=1, candidate_test_evaluation=False)["run_dir"])
    events = [json.loads(line) for line in (run_dir / "metrics" / "events.jsonl").read_text().splitlines()]
    fast = [event for event in events if event.get("update_type") == "fast"]
    assert fast[0]["accepted"] and fast[0]["candidate_validation_accuracy"] == 1.0
    assert fast[0]["gate_recheck"] is None


def test_recheck_gate_rejects_the_lucky_candidate(tmp_path, monkeypatch):
    """gate_recheck_passes: the candidate's later passes and the incumbent's
    mean decide; every pass is a fresh sample; the run remains resumable."""
    pytest.importorskip("skillopt")
    target_requests, _ = _fake_endpoints(monkeypatch, lucky=True)
    summary = _run_fixture(tmp_path, epochs=1, candidate_test_evaluation=False, gate_recheck_passes=3)
    run_dir = Path(summary["run_dir"])
    record = json.loads((run_dir / "native" / "steps" / "step_0001" / "step_record.json").read_text())
    recheck = record["recheck"]
    assert recheck["screened_in"] and recheck["candidate_first_hard"] == 1.0
    assert recheck["candidate_pass_hards"] == [1.0, 0.0, 0.0]  # fresh samples, not the cache
    assert recheck["new_passes"] == 4  # candidate passes 2-3, incumbent passes 2-3
    baseline = json.loads((run_dir / "metrics" / "events.jsonl").read_text().splitlines()[0])
    assert 0 < recheck["incumbent_mean_score"] == pytest.approx(baseline["validation_accuracy"])
    assert record["action"] == "reject" and recheck["candidate_mean_hard"] < recheck["incumbent_mean_score"]
    passes = sorted(path.parent.name for path in (run_dir / "native" / "recheck").glob("*/pass_*/results.jsonl"))
    assert passes == ["pass_2", "pass_2", "pass_3", "pass_3"]

    events = [json.loads(line) for line in (run_dir / "metrics" / "events.jsonl").read_text().splitlines()]
    fast = [event for event in events if event.get("update_type") == "fast"][0]
    assert not fast["accepted"] and fast["gate_recheck"]["screened_in"]
    assert fast["candidate_validation_delta"] == pytest.approx(
        recheck["candidate_mean_hard"] - recheck["incumbent_mean_score"])
    assert fast["cumulative_validation_evaluations"] == 17 + 17 + 4 * 17
    assert summary["far_numerator"] == 0

    # Resuming a finished run measures nothing again.
    before = len(target_requests)
    _run_fixture(tmp_path, epochs=1, candidate_test_evaluation=False, gate_recheck_passes=3)
    assert len(target_requests) == before


def test_recheck_config():
    config = load_config(ROOT / "configs" / "skillopt_livemath_recheck.yaml")
    plain = load_config(ROOT / "configs" / "skillopt_livemath.yaml")
    assert config.gate_recheck_passes == 4 and plain.gate_recheck_passes == 0
    assert config.output_dir == "results_v10_recheck" != plain.output_dir
    assert config.models == plain.models and config.epochs == plain.epochs
    with pytest.raises(ValueError, match="slow_update_gate"):
        SkillOptConfig(models=plain.models, datasets=plain.datasets, slow_update_gate=True, gate_recheck_passes=2)


@pytest.mark.parametrize("margin, accepted", [(0, False), (1, True)])
def test_near_miss_recheck_recovers_an_unlucky_better_candidate(tmp_path, monkeypatch, margin, accepted):
    """A better candidate one item below the incumbent on its first pass is
    rejected outright by the plain re-check gate and accepted on the mean of
    its passes with gate_recheck_margin_items: 1."""
    pytest.importorskip("skillopt")
    _fake_endpoints(monkeypatch, unlucky=True)
    run_dir = Path(_run_fixture(tmp_path, epochs=1, candidate_test_evaluation=False,
                                gate_recheck_passes=3, gate_recheck_margin_items=margin)["run_dir"])
    record = json.loads((run_dir / "native" / "steps" / "step_0001" / "step_record.json").read_text())
    recheck = record["recheck"]
    incumbent = recheck["incumbent_score_before"]
    assert not recheck["first_pass_beats"]
    assert recheck["candidate_first_hard"] == pytest.approx(incumbent - 1 / 17)
    assert recheck["screened_in"] is accepted
    assert (record["action"] == "accept_new_best") is accepted
    if accepted:
        assert recheck["candidate_pass_hards"][1:] == [1.0, 1.0]
        assert recheck["candidate_mean_hard"] > recheck["incumbent_mean_score"]


def test_near_miss_config():
    near = load_config(ROOT / "configs" / "skillopt_livemath_recheck_near.yaml")
    recheck = load_config(ROOT / "configs" / "skillopt_livemath_recheck.yaml")
    assert (near.gate_recheck_passes, near.gate_recheck_margin_items) == (4, 1)
    assert recheck.gate_recheck_margin_items == 0
    assert near.output_dir == "results_v11_recheck_near" and near.models == recheck.models
    with pytest.raises(ValueError, match="requires gate_recheck_passes"):
        SkillOptConfig(models=near.models, datasets=near.datasets, gate_recheck_margin_items=1)


@pytest.mark.parametrize("fresh", [False, True])
def test_fresh_score_separates_selection_from_scoring(tmp_path, monkeypatch, fresh):
    """A candidate whose re-check passes are all lucky is accepted either way;
    with gate_recheck_fresh_score its score (incumbent, best, reported) comes
    from fresh passes measured after the decision."""
    pytest.importorskip("skillopt")
    _fake_endpoints(monkeypatch, streak=3)
    summary = _run_fixture(tmp_path, epochs=1, candidate_test_evaluation=False,
                           gate_recheck_passes=3, gate_recheck_fresh_score=fresh)
    run_dir = Path(summary["run_dir"])
    record = json.loads((run_dir / "native" / "steps" / "step_0001" / "step_record.json").read_text())
    recheck = record["recheck"]
    assert record["action"] == "accept_new_best" and recheck["candidate_pass_hards"] == [1.0, 1.0, 1.0]
    events = [json.loads(line) for line in (run_dir / "metrics" / "events.jsonl").read_text().splitlines()]
    fast = [event for event in events if event.get("update_type") == "fast"][0]
    assert fast["candidate_validation_accuracy"] == 1.0
    rescored = sorted(path.parent.name for path in (run_dir / "native" / "rescore").glob("*/pass_*/results.jsonl"))
    if fresh:
        assert recheck["fresh_pass_hards"] == [0.0, 0.0, 0.0] and recheck["fresh_score"] == 0.0
        assert record["current_score"] == record["best_score"] == 0.0
        assert fast["validation_accuracy"] == 0.0  # reported: the fresh score
        assert rescored == ["pass_1", "pass_2", "pass_3"]
        assert recheck["new_passes"] == 2 + 2 + 3
    else:
        assert "fresh_score" not in recheck and record["best_score"] == 1.0
        assert fast["validation_accuracy"] == 1.0 and rescored == []


def test_fresh_config():
    fresh = load_config(ROOT / "configs" / "skillopt_livemath_recheck_fresh.yaml")
    assert (fresh.gate_recheck_passes, fresh.gate_recheck_margin_items, fresh.gate_recheck_fresh_score) == (4, 1, True)
    assert fresh.output_dir == "results_v12_recheck_fresh"
    assert not load_config(ROOT / "configs" / "skillopt_livemath_recheck_near.yaml").gate_recheck_fresh_score
    with pytest.raises(ValueError, match="fresh_score requires gate_recheck_passes"):
        SkillOptConfig(models=fresh.models, datasets=fresh.datasets, gate_recheck_fresh_score=True)


@pytest.mark.parametrize("confirm", [False, True])
def test_best_confirm_keeps_the_deployed_skill(tmp_path, monkeypatch, confirm):
    """Selection passes all lucky (1.0), fresh passes all wrong (0.0): the
    8-pass mean (0.5) is below the initial skill (~0.65). With
    gate_best_confirm the candidate replaces only the training skill."""
    pytest.importorskip("skillopt")
    _fake_endpoints(monkeypatch, streak=3, base_mod=3)
    run_dir = Path(_run_fixture(tmp_path, epochs=1, candidate_test_evaluation=False, gate_recheck_passes=3,
                                gate_recheck_fresh_score=True, gate_best_confirm=confirm)["run_dir"])
    record = json.loads((run_dir / "native" / "steps" / "step_0001" / "step_record.json").read_text())
    recheck = record["recheck"]
    baseline = json.loads((run_dir / "metrics" / "events.jsonl").read_text().splitlines()[0])["validation_accuracy"]
    assert 0.5 < baseline < 0.7 and recheck["candidate_mean_hard"] == 1.0 and recheck["fresh_score"] == 0.0
    events = [json.loads(line) for line in (run_dir / "metrics" / "events.jsonl").read_text().splitlines()]
    epoch = [event for event in events if event["record_type"] == "epoch"][-1]
    if confirm:
        assert recheck["best_confirm_score"] == 0.5 and recheck["best_confirmed"] is False
        assert record["action"] == "accept" and record["best_score"] == pytest.approx(baseline)
        assert record["current_score"] == 0.0
        assert epoch["skill_version"] == 1 and epoch["deployed_skill_version"] == 0
        best = (run_dir / "native" / "best_skill.md").read_text()
        assert "CHECK:" not in best  # the deployed skill is still the initial one
    else:
        assert "best_confirmed" not in recheck and record["action"] == "accept_new_best"
        assert record["best_score"] == 0.0 and epoch["deployed_skill_version"] == 1


def test_noise_margin_rechecks_a_near_miss_before_noise_is_known(tmp_path, monkeypatch):
    """gate_recheck_margin_sd: with one pass per skill the noise is the binomial
    maximum sqrt(0.25/17), so a first pass one item below is re-checked."""
    pytest.importorskip("skillopt")
    _fake_endpoints(monkeypatch, unlucky=True)
    run_dir = Path(_run_fixture(tmp_path, epochs=1, candidate_test_evaluation=False,
                                gate_recheck_passes=3, gate_recheck_margin_sd=1.0)["run_dir"])
    recheck = json.loads((run_dir / "native" / "steps" / "step_0001" / "step_record.json").read_text())["recheck"]
    assert recheck["noise"]["source"] == "binomial_max"
    assert recheck["noise"]["pass_sd"] == pytest.approx((0.25 / 17) ** 0.5)
    assert recheck["margin_score"] == pytest.approx((0.25 / 17) ** 0.5 * (1 + 1 / 3) ** 0.5)
    assert recheck["screened_in"] and not recheck["first_pass_beats"]


def test_final_gate_and_qwen_optimizer_configs():
    confirm = load_config(ROOT / "configs" / "skillopt_livemath_recheck_confirm.yaml")
    assert (confirm.gate_recheck_passes, confirm.gate_recheck_margin_items, confirm.gate_recheck_margin_sd) == (4, 0, 1.0)
    assert confirm.gate_recheck_fresh_score and confirm.gate_best_confirm
    assert confirm.output_dir == "results_v13_recheck_confirm"
    for name, out, gated in (("skillopt_livemath_qwenopt.yaml", "results_v14_qwenopt", False),
                             ("skillopt_livemath_qwenopt_confirm.yaml", "results_v16_qwenopt_confirm", True)):
        config = load_config(ROOT / "configs" / name)
        model = config.models[0]
        assert model.optimizer_model is None and not model.separate_optimizer
        assert (model.context_window, model.max_tokens, model.enable_thinking) == (65536, 16384, True)
        assert config.output_dir == out and config.gate_best_confirm is gated
        assert (config.epochs, config.batch_size, config.learning_rate) == (confirm.epochs, confirm.batch_size, confirm.learning_rate)
    with pytest.raises(ValueError, match="not both"):
        SkillOptConfig(models=confirm.models, datasets=confirm.datasets, gate_recheck_passes=2,
                       gate_recheck_margin_items=1, gate_recheck_margin_sd=1.0)
    with pytest.raises(ValueError, match="requires gate_recheck_fresh_score"):
        SkillOptConfig(models=confirm.models, datasets=confirm.datasets, gate_recheck_passes=2, gate_best_confirm=True)


def test_constrained_corrections_turn_thinking_off():
    from validation_overfitting.skillopt.structured import constrained_extra_body

    body = constrained_extra_body({"chat_template_kwargs": {"enable_thinking": True, "other": 1}})
    assert body["chat_template_kwargs"] == {"enable_thinking": False, "other": 1} and "structured_outputs" in body
    assert constrained_extra_body({"chat_template_kwargs": {"enable_thinking": False}})["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in constrained_extra_body(None)
    assert load_config(ROOT / "configs" / "skillopt_livemath_qwenopt_confirm.yaml").models[0].api_timeout == 1800
