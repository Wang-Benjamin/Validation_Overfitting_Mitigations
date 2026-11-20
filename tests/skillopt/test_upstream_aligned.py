"""Upstream-aligned SkillOpt: separate optimizer endpoint, upstream prompts,
force-accepted slow updates and whole-split epochs."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation_overfitting.config import DatasetConfig
from validation_overfitting.skillopt import backend as backend_module
from validation_overfitting.skillopt.backend import CachedBackend, resolve_model_config
from validation_overfitting.skillopt.config import (
    SkillOptConfig, SkillOptModelConfig, load_config, samples_per_epoch,
)
from validation_overfitting.skillopt.text_integrity import TEXT_VALIDATION_VERSION

ROOT = Path(__file__).resolve().parents[2]
MARKER = f"[SkillOpt {TEXT_VALIDATION_VERSION}"
OPTIMIZER = dict(optimizer_model="gpt-5.5", optimizer_api_base="http://optimizer/v1",
                 optimizer_reasoning_effort="medium", optimizer_context_window=200000)


@pytest.mark.parametrize("name", ["skillopt_vanilla.yaml", "skillopt_math_vanilla.yaml"])
def test_vanilla_configs_follow_upstream_defaults(name):
    config = load_config(ROOT / "configs" / name)
    model = config.models[0]
    assert (config.epochs, config.train_examples, config.batch_size, config.minibatch_size) == (4, "all", 40, 8)
    assert (config.learning_rate, config.min_learning_rate, config.lr_scheduler) == (4, 2, "cosine")
    assert config.use_slow_update and config.use_meta_skill and not config.slow_update_gate
    assert config.proposal_guidance == "none" and config.output_dir == "results_v8"
    assert (model.model, model.max_tokens, model.enable_thinking) == ("openai/Qwen/Qwen3-4B", 16384, False)
    assert (model.optimizer_model, model.optimizer_reasoning_effort, model.optimizer_max_tokens) == ("gpt-5.5", "medium", 16384)
    assert model.optimizer_api_key_env == "OPTIMIZER_API_KEY"


def test_existing_configs_keep_their_protocol():
    for name in ("skillopt.yaml", "skillopt_math.yaml"):
        config = load_config(ROOT / "configs" / name)
        assert config.slow_update_gate and config.proposal_guidance == "dataset"
        assert all(model.optimizer_model is None for model in config.models)


@pytest.mark.parametrize("fields, message", [
    ({"optimizer_api_base": "http://x/v1"}, "require optimizer_model"),
    ({"optimizer_model": "gpt-5.5"}, "optimizer_api_base"),
    ({**OPTIMIZER, "optimizer_reasoning_effort": "huge"}, "optimizer_reasoning_effort"),
    ({**OPTIMIZER, "optimizer_context_window": 1000, "optimizer_max_tokens": 4096}, "smaller than context_window"),
])
def test_optimizer_settings_are_validated(fields, message):
    with pytest.raises(ValueError, match=message):
        SkillOptModelConfig("m", "openai/m", api_base="http://t/v1", **fields)


def test_separate_optimizer_may_exceed_the_target_context():
    model = SkillOptModelConfig("m", "openai/m", api_base="http://t/v1", optimizer_max_tokens=40000, **OPTIMIZER)
    assert model.separate_optimizer and model.effective_optimizer_context_window == 200000


def test_training_split_size_and_guidance_are_validated():
    base = dict(models=(SkillOptModelConfig("m", "openai/m", api_base="http://t/v1"),), datasets=(DatasetConfig("harp"),))
    assert samples_per_epoch(SkillOptConfig(**base, train_examples="all"), 3568) == 3568
    assert samples_per_epoch(SkillOptConfig(**base, train_examples=200), 150) == 150
    for bad in ({"train_examples": "most"}, {"proposal_guidance": "harp"}, {"slow_update_gate": "no"}):
        with pytest.raises(ValueError):
            SkillOptConfig(**base, **bad)


class Counter:
    source = "fixture"

    def count(self, messages, **kwargs):
        return sum(len(message["content"]) for message in messages)


def _response(content, finish="stop"):
    raw = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
           "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
    return SimpleNamespace(model_dump=lambda **kwargs: raw)


def _client(calls, replies):
    def create(**kwargs):
        calls.append(kwargs)
        return _response(replies.pop(0) if len(replies) > 1 else replies[0])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _backend(tmp_path, monkeypatch, optimizer_replies, **config):
    target_calls, optimizer_calls = [], []
    target = _client(target_calls, ["\\boxed{1}"])
    module = SimpleNamespace(_get_client=lambda role: target, tracker=SimpleNamespace(record=lambda *a: None))
    created = []

    def make(optimizer, timeout):
        created.append((optimizer, timeout))
        return _client(optimizer_calls, optimizer_replies)

    monkeypatch.setattr(backend_module, "make_optimizer_client", make)
    monkeypatch.setenv("OPTIMIZER_FIXTURE_KEY", "secret-optimizer-key")
    value = CachedBackend({"model": "openai/Qwen/Qwen3-4B", "api_base": "http://target/v1",
        "context_window": 5000, "max_tokens": 100, "optimizer_max_tokens": 16384,
        "optimizer_api_key_env": "OPTIMIZER_FIXTURE_KEY", "proposal_guidance": "none",
        **OPTIMIZER, **config}, tmp_path, seed=7, module=module, token_counter=Counter())
    return value, target_calls, optimizer_calls, created


def test_optimizer_requests_use_upstream_reasoning_form(tmp_path, monkeypatch):
    value, target_calls, optimizer_calls, created = _backend(tmp_path, monkeypatch, ['{"patch": {"edits": []}}'])
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "abc"}]
    value.chat_messages(messages, 16384, 1, "analyst", role="optimizer")
    value.chat_messages([{"role": "user", "content": "solve"}], 4096, 1, "harp_train", role="target")
    request = optimizer_calls[0]
    assert request["model"] == "gpt-5.5" and request["max_completion_tokens"] == 16384
    assert request["reasoning_effort"] == "medium"
    assert not {"temperature", "seed", "max_tokens", "extra_body"} & set(request)
    assert request["messages"] == messages  # proposal_guidance none: upstream prompt unchanged
    assert created[0][0]["api_key"] == "secret-optimizer-key" and created[0][0]["api_base"] == "http://optimizer/v1"
    assert target_calls[0]["model"] == "Qwen/Qwen3-4B" and target_calls[0]["temperature"] == 0.0
    saved = [json.loads(path.read_text()) for path in (tmp_path / "calls").rglob("*.json")]
    optimizer_record = next(record for record in saved if record["role"] == "optimizer")
    assert optimizer_record["base_url"] == "http://optimizer/v1"
    assert "secret-optimizer-key" not in json.dumps(saved)
    # A completed optimizer call is reused from the cache on resume.
    value.chat_messages(messages, 16384, 1, "analyst", role="optimizer")
    assert len(optimizer_calls) == 1


def test_hosted_optimizer_correction_is_unconstrained_and_keeps_feedback(tmp_path, monkeypatch):
    value, _, optimizer_calls, _ = _backend(
        tmp_path, monkeypatch, ['{"patch": {"edits": [', '{"patch": {"edits": []}}'])
    value.chat_messages([{"role": "user", "content": "abc"}], 16384, 1, "analyst", role="optimizer")
    assert len(optimizer_calls) == 2
    correction = optimizer_calls[1]
    assert "extra_body" not in correction and "seed" not in correction
    assert correction["max_completion_tokens"] == 16384
    assert len(correction["messages"]) > 1


def test_dataset_guidance_is_still_added_when_requested(tmp_path, monkeypatch):
    value, _, optimizer_calls, _ = _backend(tmp_path, monkeypatch, ['{"patch": {"edits": []}}'],
                                            proposal_guidance="dataset")
    value.chat_messages([{"role": "user", "content": "abc"}], 16384, 1, "analyst", role="optimizer")
    assert MARKER in json.dumps(optimizer_calls[0]["messages"])


def test_optimizer_key_is_required_when_configured(monkeypatch):
    monkeypatch.delenv("MISSING_OPTIMIZER_KEY", raising=False)
    with pytest.raises(ValueError, match="MISSING_OPTIMIZER_KEY"):
        resolve_model_config({"model": "m", "api_base": "http://t/v1", **OPTIMIZER,
                              "optimizer_api_key_env": "MISSING_OPTIMIZER_KEY"})


def test_upstream_aligned_pipeline_end_to_end(tmp_path, monkeypatch):
    """Real trainer, adapter, grader and observer; only both endpoints are fake."""
    pytest.importorskip("skillopt")
    from skillopt.model import openai_compatible_backend as transport
    from validation_overfitting.datasets.base import DatasetBundle, Example
    from validation_overfitting.skillopt import runner

    def examples(split):
        return tuple(Example(
            id=f"{split}/{index}", domain="harp",
            task=f"{split} problem {index}: choose the correct option. (A) 1 (B) 2",
            grading_payload={"format": "choice", "answer": "1", "answer_choice": "A"},
            category="level_1/algebra",
            private_metadata={"reference_solutions": ["TRAINING_ONLY_SOLUTION"]} if split == "train" else {},
        ) for index in range(4))

    # Two validation questions are selected (fraction 0.5); five training
    # problems with batch 2 give three steps per epoch only with train "all".
    train = examples("train") + (Example(
        id="train/4", domain="harp", task="train problem 4: choose. (A) 1 (B) 2",
        grading_payload={"format": "choice", "answer": "1", "answer_choice": "A"},
        category="level_1/algebra", private_metadata={"reference_solutions": ["TRAINING_ONLY_SOLUTION"]}),)
    bundle = DatasetBundle("harp", train, examples("validation"), examples("test"), "fixture", 0)
    monkeypatch.setattr(runner, "load_dataset_bundle", lambda *a, **kw: bundle)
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

    def target_create(**request):
        target_requests.append(request)
        user = request["messages"][-1]["content"]
        system = request["messages"][0]["content"]
        content = "ready" if user == "Reply with ready." else (
            r"\boxed{A}" if "CHECK:" in system and not user.startswith("test") else r"\boxed{B}")
        return _response(content)

    def optimizer_create(**request):
        optimizer_requests.append(request)
        user = request["messages"][-1]["content"]
        if '"ready": true' in user:
            return _response('{"ready": true}')
        edit = {"op": "append", "content": r"CHECK: verify arithmetic before \boxed{A}."}
        edits = [edit, *[{"op": "append", "content": f"CHECK: alternative {index}."} for index in range(4)]]
        return _response(json.dumps({
            "patch": {"reasoning": "Use a reusable check.", "edits": edits},
            "edits": edits, "selected_indices": [0],
            "slow_update_content": "Keep checks that fixed training answers.",
            "meta_skill_content": "Prefer checks that improved paired training outcomes.",
        }))

    monkeypatch.setattr(transport, "_get_client", lambda role: SimpleNamespace(
        models=SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="Qwen/Qwen3-4B")])),
        chat=SimpleNamespace(completions=SimpleNamespace(create=target_create))))
    monkeypatch.setattr(backend_module, "make_optimizer_client", lambda optimizer, timeout: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=optimizer_create))))

    config = SkillOptConfig(
        models=(SkillOptModelConfig("fixture", "openai/Qwen/Qwen3-4B", api_base="http://fake/v1",
                                    optimizer_api_key_env="OPTIMIZER_FIXTURE_KEY", optimizer_max_tokens=16384,
                                    **OPTIMIZER),),
        datasets=(DatasetConfig("harp"),), seeds=(0,), validation_fractions=(0.5,),
        epochs=2, train_examples="all", batch_size=2, minibatch_size=1, workers=2, analyst_workers=2,
        slow_update_samples=2, slow_update_gate=False, proposal_guidance="none", output_dir=str(tmp_path),
    )
    summary = runner.execute(config, plot=False)[0]
    run_dir = Path(summary["run_dir"])
    assert summary["completed_epochs"] == 2
    settings = json.loads((run_dir / "config.json").read_text())
    assert settings["training"]["slow_update_gate"] is False
    assert settings["model_config"]["optimizer_model"] == "gpt-5.5"
    assert "hosted-optimizer-secret" not in json.dumps(settings)
    assert json.loads((run_dir / "training_plan.json").read_text())["samples_per_epoch"] == 5

    # Optimizer calls go only to the hosted optimizer, in upstream's request form,
    # with upstream prompts; the target only answers problems.
    assert optimizer_requests and all(request["model"] == "gpt-5.5" for request in optimizer_requests)
    assert all("temperature" not in request and "max_completion_tokens" in request for request in optimizer_requests)
    assert MARKER not in json.dumps(optimizer_requests)
    assert all(request["model"] == "Qwen/Qwen3-4B" for request in target_requests)
    assert not any('"ready": true' in request["messages"][-1]["content"] for request in target_requests)
    optimizer_text = json.dumps([request["messages"] for request in optimizer_requests])
    assert "test problem" not in optimizer_text and "validation problem" not in optimizer_text

    # Slow updates are force-accepted into the training skill only; they are
    # recorded but never become the tested (validated, best) skill.
    events = [json.loads(line) for line in (run_dir / "metrics" / "events.jsonl").read_text().splitlines()]
    slow = [event for event in events if event.get("update_type") == "slow"]
    assert slow and all(event["action"] == "force_accept" and event["accepted"] is False for event in slow)
    assert all(event["unvalidated_training_change"] for event in slow)
    for event in slow:
        training_skill = (run_dir / event["training_skill_path"]).read_text()
        assert "Keep checks that fixed training answers." in training_skill
        assert event["skill_version"] == events[events.index(event) - 1]["skill_version"]
    assert summary["proposal_outcomes"]["slow"]["force_accepted"] == len(slow)
    assert all(not event.get("unvalidated_training_change") for event in events if event["record_type"] == "epoch")
    tested = [event for event in events if event["record_type"] == "epoch" and event.get("test_evaluated")]
    for event in tested:
        assert (run_dir / event["skill_path"]).exists()
        assert "skills/accepted/" in event["skill_path"]
