from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation_overfitting.skillopt.backend import CachedBackend, resolve_model_config
from validation_overfitting.skillopt.context import ContextBudgetError, OptimizerResponseError
from validation_overfitting.skillopt.recovery import OPTIMIZER_RECOVERY_VERSION, RECOVERY_MARKER


class Counter:
    source = "fixture"

    def count(self, messages, **kwargs):
        return sum(len(message["content"]) for message in messages)


def backend(tmp_path, *, content='{"patch": {"edits": []}}', finish_reason="stop", **config):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        raw = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
               "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
        return SimpleNamespace(model_dump=lambda **kwargs: raw)

    tracker = SimpleNamespace(record=lambda *args: None)
    module = SimpleNamespace(_get_client=lambda role: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create))), tracker=tracker)
    value = CachedBackend({"model": "openai/Qwen/Qwen3-4B", "api_base": "http://fixture/v1",
        "context_window": 5000, "max_tokens": 100, "optimizer_max_tokens": 200, **config},
        tmp_path, seed=7, module=module, token_counter=Counter())
    return value, calls


def call(value, role="optimizer"):
    return value.chat_messages([{"role": "user", "content": "abc"}], 4096, 1, "analyst", role=role)


def test_cache_is_scoped_to_operation_and_restores_full_responses(tmp_path):
    value, calls = backend(tmp_path)
    with value.operation("epoch_1/step_1"):
        first = call(value)
        assert call(value) == first
    assert len(calls) == 1
    restarted, restarted_calls = backend(tmp_path)
    with restarted.operation("epoch_1/step_1"):
        assert call(restarted) == first
    assert restarted_calls == []
    with restarted.operation("epoch_2/step_1"):
        call(restarted)
    assert len(restarted_calls) == 1
    record = json.loads(next((tmp_path / "calls").rglob("*.json")).read_text())
    assert record["finish_reason"] == "stop"
    assert json.loads(record["response"]["choices"][0]["message"]["content"]) == {"patch": {"edits": []}}


def test_optimizer_and_target_decoding_and_qwen_thinking(tmp_path):
    value, calls = backend(tmp_path)
    call(value)
    call(value, "target")
    assert calls[0]["max_tokens"] == 200
    assert calls[0]["temperature"] == 0.7
    assert calls[1]["max_tokens"] == 100
    assert calls[1]["temperature"] == 0.0
    assert calls[0]["model"] == "Qwen/Qwen3-4B"
    assert calls[0]["seed"] == 7
    assert calls[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_worker_threads_inherit_operation_and_deduplicate_inflight_requests(tmp_path):
    value, calls = backend(tmp_path)
    with value.operation("epoch_3/step_2"):
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: call(value), range(4)))
    assert len(calls) == 1 and all(result == results[0] for result in results)
    record = json.loads(next((tmp_path / "calls").rglob("*.json")).read_text())
    assert record["operation"] == "epoch_3/step_2"


def test_grounded_legacy_sample_alias_is_valid_but_unknown_id_gets_specific_recovery(tmp_path):
    value, _ = backend(tmp_path, context_window=16000)
    payload = {"samples": [{"id": "202602_45_49c1d13ff032",
                            "training_reference": {"example_id": "202602:45"}}]}
    messages = [{"role": "user", "content": json.dumps(payload)}]
    def response(ids):
        return json.dumps({"decision": "update", "rules": [{
            "example_ids": ids, "observed_error": "A hypothesis was dropped.", "when": "invoking a theorem",
            "procedure": "Match the hypotheses to the assumptions.", "check": "Reject unsupported invocations.",
        }]})
    calls = []
    def create(**request):
        calls.append(request)
        if len(calls) == 1:
            content = response(["invented-example"])
        else:
            system = request["messages"][0]["content"]
            assert '"202602:45"' in system and "nonempty JSON array" in system
            assert "rules[0].example_ids" in system
            content = response(["202602_45_49c1d13ff032"])
        return SimpleNamespace(model_dump=lambda **kw: {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {}})
    value.module._get_client = lambda role: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = value.chat_messages(messages, 200, 1, "grounded_slow_update", role="optimizer")
    assert json.loads(result[0])["rules"][0]["example_ids"] == ["202602_45_49c1d13ff032"]
    assert len(calls) == 2
    assert value.chat_messages(messages, 200, 1, "grounded_slow_update", role="optimizer") == result
    assert len(calls) == 2
    value.check_errors()


def test_budget_failure_happens_before_model_call(tmp_path):
    value, calls = backend(tmp_path, context_window=100)
    with pytest.raises(ContextBudgetError):
        call(value)
    with pytest.raises(ContextBudgetError):
        value.check_errors()
    assert calls == []


@pytest.mark.parametrize("content,finish", [('{"patch": {"edits": []}}', "length"),
    ("", "stop"), ("malformed", "stop"), ('{"unrelated": true}', "stop")])
def test_invalid_optimizer_response_is_diagnostic_only_and_final_failure_is_sticky(tmp_path, content, finish):
    value, calls = backend(tmp_path, content=content, finish_reason=finish, api_retries=0)
    with pytest.raises(OptimizerResponseError):
        call(value)
    assert len(calls) == 1 and len(list((tmp_path / "calls" / "invalid").rglob("*.json"))) == 1
    assert not list((tmp_path / "calls").glob("??/*.json"))
    with pytest.raises(OptimizerResponseError):
        value.check_errors()
    with pytest.raises(OptimizerResponseError):
        call(value)
    assert len(calls) == 2
    assert calls[0]["seed"] != calls[1]["seed"]


def test_valid_optimizer_response_after_invalid_attempt_is_reused_without_sticky_error(tmp_path):
    value, _ = backend(tmp_path, api_retries=2)
    calls = []
    responses = ["not JSON", '{"patch": {"edits": []}}']

    def create(**kwargs):
        calls.append(kwargs)
        raw = {"choices": [{"message": {"role": "assistant", "content": responses.pop(0)}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
        return SimpleNamespace(model_dump=lambda **_: raw)

    value.module._get_client = lambda role: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with value.operation("epoch_1/step_1"):
        first = call(value)
        assert call(value) == first
    assert len(calls) == 2
    assert calls[0]["seed"] != calls[1]["seed"]
    assert RECOVERY_MARKER not in calls[0]["messages"][0]["content"]
    assert RECOVERY_MARKER in calls[1]["messages"][0]["content"]
    assert "not JSON" in calls[1]["messages"][0]["content"]
    assert calls[1]["messages"][-1] == calls[0]["messages"][-1]
    assert "structured_outputs" not in calls[0].get("extra_body", {})
    assert "grammar" in calls[1]["extra_body"]["structured_outputs"]
    value.check_errors()
    invalid = list((tmp_path / "calls" / "invalid").rglob("*.json"))
    assert len(invalid) == 1
    diagnostic = json.loads(invalid[0].read_text())
    assert diagnostic["response"]["choices"][0]["message"]["content"] == "not JSON"
    assert diagnostic["validation_error"]
    restarted, restarted_calls = backend(tmp_path)
    with restarted.operation("epoch_1/step_1"):
        assert call(restarted) == first
    assert restarted_calls == []


def test_resume_retries_after_invalid_output_with_new_deterministic_seed(tmp_path):
    failed, failed_calls = backend(tmp_path, content="malformed", api_retries=1)
    with failed.operation("epoch_1/step_1"):
        with pytest.raises(OptimizerResponseError):
            call(failed)
    assert len(failed_calls) == 2  # one initial attempt plus one configured retry
    restarted, restarted_calls = backend(tmp_path, api_retries=1)
    with restarted.operation("epoch_1/step_1"):
        result = call(restarted)
    restarted.check_errors()
    assert json.loads(result[0]) == {"patch": {"edits": []}}
    assert len({request["seed"] for request in failed_calls + restarted_calls}) == 3
    assert len(list((tmp_path / "calls" / "invalid").rglob("*.json"))) == 2
    assert RECOVERY_MARKER in restarted_calls[0]["messages"][0]["content"]
    assert "malformed" in restarted_calls[0]["messages"][0]["content"]


def test_legacy_invalid_reusable_cache_is_archived_and_retried(tmp_path):
    original, _ = backend(tmp_path)
    with original.operation("epoch_1/step_1"):
        call(original)
    cache = next((tmp_path / "calls").glob("??/*.json"))
    legacy = json.loads(cache.read_text())
    legacy["response"]["choices"][0]["message"]["content"] = "old poisoned cache"
    cache.write_text(json.dumps(legacy))
    restarted, restarted_calls = backend(tmp_path)
    with restarted.operation("epoch_1/step_1"):
        call(restarted)
    assert len(restarted_calls) == 1
    assert restarted_calls[0]["seed"] != 7
    archived = next((tmp_path / "calls" / "invalid").rglob("*.json"))
    assert "old poisoned cache" in archived.read_text()
    # The corrected request records its escaped error feedback, but the
    # reusable response itself must contain only newly validated output.
    assert "old poisoned cache" not in json.loads(cache.read_text())["response"]["choices"][0]["message"]["content"]
    restarted.check_errors()


@pytest.mark.parametrize("content", ['{"patch": {}}', '{"patch": {"edits": [null]}}',
                                    '{"patch": {"edits": [{"op": "unknown"}]}}'])
def test_nested_invalid_analyst_edits_are_not_reusable(tmp_path, content):
    value, _ = backend(tmp_path, content=content, api_retries=0)
    with pytest.raises(OptimizerResponseError, match="Malformed optimizer edit"):
        call(value)
    assert not list((tmp_path / "calls").glob("??/*.json"))
    assert len(list((tmp_path / "calls" / "invalid").rglob("*.json"))) == 1


def test_missing_optimizer_choices_are_saved_and_resume_can_retry(tmp_path):
    value, _ = backend(tmp_path, api_retries=0)
    value.module._get_client = lambda role: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: SimpleNamespace(model_dump=lambda **_: {"choices": [], "usage": {}}))))
    with pytest.raises(OptimizerResponseError, match="Incomplete optimizer output"):
        call(value)
    archived = next((tmp_path / "calls" / "invalid").rglob("*.json"))
    assert json.loads(archived.read_text())["response"]["choices"] == []
    resumed, resumed_calls = backend(tmp_path)
    call(resumed)
    assert len(resumed_calls) == 1


def test_network_retry_does_not_consume_invalid_output_attempt_or_stick_on_success(tmp_path, monkeypatch):
    value, _ = backend(tmp_path, api_retries=0)
    calls = []
    sleeps = []
    monkeypatch.setattr("validation_overfitting.skillopt.backend.time.sleep", sleeps.append)

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ConnectionError("temporary fixture failure")
        return SimpleNamespace(model_dump=lambda **_: {
            "choices": [{"message": {"role": "assistant", "content": '{"patch": {"edits": []}}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})

    value.module._get_client = lambda role: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    value.chat_messages([{"role": "user", "content": "abc"}], 4096, 2, "analyst", role="optimizer")
    value.check_errors()
    assert len(calls) == 2 and calls[0]["seed"] == calls[1]["seed"] == 7
    assert sleeps == [1]
    assert not list((tmp_path / "calls" / "invalid").rglob("*.json"))


def test_failed_preflight_schema_is_diagnostic_only(tmp_path):
    value, _ = backend(tmp_path, content='{"ready": false}', api_retries=0)
    with pytest.raises(OptimizerResponseError, match="failed the JSON preflight"):
        value.chat_messages([{"role": "user", "content": "abc"}], 64, 1,
                            "preflight_optimizer", role="optimizer")
    assert not list((tmp_path / "calls").glob("??/*.json"))


def test_endpoint_env_and_model_translation(monkeypatch):
    monkeypatch.setenv("FIXTURE_BASE", "http://configured/v1")
    monkeypatch.setenv("FIXTURE_KEY", "secret")
    config = resolve_model_config({"model": "openai/Meta-Llama-3-8B", "api_base_env": "FIXTURE_BASE",
                                   "api_key_env": "FIXTURE_KEY"})
    assert config["model"] == "Meta-Llama-3-8B"
    assert config["api_base"] == "http://configured/v1" and config["api_key"] == "secret"
    with pytest.raises(ValueError, match="explicit endpoint"):
        resolve_model_config({"model": "fixture"})


def test_session_routes_dispatcher_and_restores_globals(tmp_path, monkeypatch):
    pytest.importorskip("skillopt")
    import skillopt.model as dispatcher
    from skillopt.model import openai_compatible_backend as module
    from validation_overfitting.skillopt.backend import backend_session

    previous = (module._chat_messages_impl, dispatcher.get_target_backend(), dispatcher.get_optimizer_backend())
    env_before = dict(os.environ)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        response_text = '{"ready": true}' if "exactly" in kwargs["messages"][-1]["content"] else "ready"
        return SimpleNamespace(model_dump=lambda **_: {
            "choices": [{"message": {"role": "assistant", "content": response_text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}})

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
                             models=SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="fixture")])))
    monkeypatch.setattr(module, "_get_client", lambda role: client)
    with backend_session({"model": "fixture", "api_base": "http://fixture/v1"}, tmp_path) as value:
        value.token_counter = Counter()
        assert dispatcher.get_target_backend() == "openai_compatible"
        result = value.preflight()
        assert result["optimizer_json"]
        assert len(calls) == 3
        assert "structured_outputs" in calls[2]["extra_body"]
        value.check_errors()
    assert module._chat_messages_impl is previous[0]
    assert dispatcher.get_target_backend() == previous[1]
    assert dispatcher.get_optimizer_backend() == previous[2]
    assert dict(os.environ) == env_before


@pytest.mark.parametrize("stage,payload", [
    ("analyst", {"patch": {"edits": [{"op": "append", "content": "\boxed{A}"}]}}),
    ("analyst", {"patch": {"reasoning": "bad\t", "edits": []}}),
    ("merge", {"edits": [{"op": "replace", "target": "bad\r", "content": "good"}]}),
    ("ranking", {"selected_indices": [0], "reasoning": "bad\f"}),
    ("slow_update", {"slow_update_content": "bad\x7f"}),
    ("meta_skill", {"meta_skill_content": "bad\b"}),
])
def test_corruption_in_all_optimizer_stages_is_never_cached(tmp_path, stage, payload):
    value, calls = backend(tmp_path, content=json.dumps(payload), api_retries=0)
    with pytest.raises(OptimizerResponseError, match="U\\+"):
        value.chat_messages([{"role": "user", "content": "Evidence"}], 200, 1, stage, role="optimizer")
    assert len(calls) == 1
    assert not list((tmp_path / "calls").glob("??/*.json"))
    assert len(list((tmp_path / "calls" / "invalid").rglob("*.json"))) == 1


def test_underescaped_latex_poisoned_cache_is_retried_and_correct_latex_survives(tmp_path):
    good = {"patch": {"edits": [{"op": "append", "content": r"Use \boxed{\frac{1}{2}}."}]}}
    value, calls = backend(tmp_path, content=json.dumps(good))
    call(value)
    path = next((tmp_path / "calls").glob("??/*.json"))
    record = json.loads(path.read_text())
    record["response"]["choices"][0]["message"]["content"] = r'{"patch":{"edits":[{"op":"append","content":"Use \boxed{A}."}]}}'
    path.write_text(json.dumps(record))
    result = call(value)
    assert len(calls) == 2
    assert json.loads(result[0]) == good
    assert len(list((tmp_path / "calls" / "invalid").rglob("*.json"))) == 1


def test_prepared_messages_are_budgeted_and_sent_once_and_target_is_untouched(tmp_path):
    from validation_overfitting.skillopt.text_integrity import prepare_optimizer_messages, OPTIMIZER_INSTRUCTIONS
    value, calls = backend(tmp_path)
    messages = [{"role": "user", "content": "abc"}]
    expected = prepare_optimizer_messages(messages)
    expected_count = sum(len(message["content"]) for message in expected)
    assert value.ensure_budget(messages, 200) == expected_count
    call(value)
    assert calls[0]["messages"] == expected
    assert calls[0]["messages"][0]["content"].count(OPTIMIZER_INSTRUCTIONS) == 1
    call(value, "target")
    assert calls[1]["messages"] == messages
    value.config["context_window"] = expected_count + 199
    with pytest.raises(ContextBudgetError):
        value.ensure_budget(messages, 200)
    # Before guidance was counted, this tiny input would have passed.
    assert len(calls) == 2


def test_target_responses_with_controls_are_preserved(tmp_path):
    value, _ = backend(tmp_path, content="raw\banswer")
    assert call(value, "target")[0] == "raw\banswer"


@pytest.mark.parametrize("stage,bad,good", [
    ("analyst", {"success_patterns": ["final answer in the form \boxed{expression}"], "patch": {"edits": []}},
                {"success_patterns": [r"final answer in the form \boxed{expression}"], "patch": {"edits": []}}),
    ("analyst", {"patch": {"edits": [{"op": "replace", "target": "bad\b", "content": "check"}]}},
                {"patch": {"edits": [{"op": "replace", "target": r"bad\b", "content": "check"}]}}),
    ("merge", {"edits": [{"op": "append", "content": "\frac{1}{2}"}]},
              {"edits": [{"op": "append", "content": r"\frac{1}{2}"}]}),
    ("ranking", {"selected_indices": [0], "reasoning": "\theta"},
                {"selected_indices": [0], "reasoning": r"\theta"}),
    ("slow_update", {"slow_update_content": "\rho"}, {"slow_update_content": r"\rho"}),
    ("meta_skill", {"meta_skill_content": "\text{check}"}, {"meta_skill_content": r"\text{check}"}),
    ("analyst", {"patch": {}}, {"patch": {"edits": []}}),
])
def test_all_stages_regenerate_only_when_given_error_feedback(tmp_path, stage, bad, good):
    import hashlib
    from validation_overfitting.utils.io import _json_bytes
    value, _ = backend(tmp_path)
    calls = []

    def create(**request):
        calls.append(request)
        correcting = RECOVERY_MARKER in request["messages"][0]["content"]
        return SimpleNamespace(model_dump=lambda **_: {
            "choices": [{"message": {"content": json.dumps(good if correcting else bad)}, "finish_reason": "stop"}],
            "usage": {},
        })

    value.module._get_client = lambda role: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    messages = [{"role": "user", "content": "Pool (1 edits, budget=1): original evidence"}]
    result = value.chat_messages(messages, 200, 1, stage, role="optimizer")
    assert json.loads(result[0]) == good
    assert len(calls) == 2 and calls[1]["messages"][-1] == messages[0]
    assert all(value.count_messages(r["messages"]) + r["max_tokens"] <= value.config["context_window"] for r in calls)
    value.check_errors()
    record = json.loads(next((tmp_path / "calls").glob("??/*.json")).read_text())
    assert record["optimizer_recovery_version"] == OPTIMIZER_RECOVERY_VERSION
    assert record["correction_of_attempt"] == 0
    assert record["optimizer_grammar_version"] == "json_text_integrity_ebnf_v1"
    assert record["request_sha256"] == hashlib.sha256(_json_bytes(calls[-1])).hexdigest()
    assert value.chat_messages(messages, 200, 1, stage, role="optimizer")[0] == result[0]
    assert len(calls) == 2


def test_packed_correction_budgets_actual_feedback_and_records_smaller_completion_cap(tmp_path):
    value, _ = backend(tmp_path, optimizer_max_tokens=2000)
    base = [{"role": "user", "content": "abc"}]
    value.config["context_window"] = value.ensure_budget(base, 2000) + 2010
    calls = []

    def create(**request):
        calls.append(request)
        content = '{"patch":{"edits":[]}}' if len(calls) > 1 else "bad JSON" * 1000
        return SimpleNamespace(model_dump=lambda **_: {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {}})

    value.module._get_client = lambda role: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    call(value)
    assert len(calls) == 2
    assert 256 <= calls[1]["max_tokens"] < calls[0]["max_tokens"]
    assert calls[1]["messages"][-1] == base[0]
    assert value.count_messages(calls[1]["messages"]) + calls[1]["max_tokens"] <= value.config["context_window"]
    record = json.loads(next((tmp_path / "calls").glob("??/*.json")).read_text())
    assert record["completion_budget_reduced"] is True


def test_no_room_for_correction_stops_before_oversized_request(tmp_path):
    value, calls = backend(tmp_path, content="invalid")
    base = [{"role": "user", "content": "abc"}]
    value.config["context_window"] = value.ensure_budget(base, 200) + 201
    with pytest.raises(ContextBudgetError, match="correction cannot fit"):
        call(value)
    assert len(calls) == 1
    assert len(list((tmp_path / "calls" / "invalid").rglob("*.json"))) == 1


def test_supplied_missing_quote_recovers_on_resume_from_old_generic_diagnostic(tmp_path):
    raw = (Path(__file__).parent / "fixtures" / "analyst_missing_quote.txt").read_text()
    failed, _ = backend(tmp_path, content=raw, api_retries=0)
    with pytest.raises(OptimizerResponseError, match='"line": 7'):
        call(failed)
    archived_path = next((tmp_path / "calls" / "invalid").rglob("*.json"))
    archived = json.loads(archived_path.read_text())
    assert archived["json_issue"]["column"] == 123
    # Reproduce the user's old on-disk record: no parser locations were saved.
    archived.pop("json_issue")
    archived["validation_error"] = "Invalid optimizer JSON in analyst"
    archived_path.write_text(json.dumps(archived))
    original_archive = archived_path.read_bytes()
    resumed, _ = backend(tmp_path)
    requests = []
    good = {"patch": {"edits": [{"op": "append", "content": "### Final Answer\n" + r"Use \boxed{expression}."}]}}

    def create(**request):
        requests.append(request)
        system = request["messages"][0]["content"]
        assert '"json_issue"' in system and '"line": 7' in system and '"column": 123' in system
        assert "missing closing double quote" in system
        return SimpleNamespace(model_dump=lambda **_: {
            "choices": [{"message": {"content": json.dumps(good)}, "finish_reason": "stop"}], "usage": {}})

    resumed.module._get_client = lambda role: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = call(resumed)
    assert json.loads(result[0]) == good
    assert len(requests) == 1
    assert archived_path.read_bytes() == original_archive
    assert call(resumed) == result and len(requests) == 1
    resumed.check_errors()


def test_endpoint_rejecting_constraints_fails_once_without_unconstrained_fallback(tmp_path):
    value, _ = backend(tmp_path)
    requests = []

    class Rejected(RuntimeError):
        status_code = 400

    def create(**request):
        requests.append(request)
        raise Rejected("unsupported structured_outputs")

    value.module._get_client = lambda role: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(RuntimeError, match="Endpoint rejected constrained JSON"):
        value.chat_messages([{"role": "user", "content": "ready"}], 64, 3,
                            "preflight_optimizer_grammar", role="optimizer")
    assert len(requests) == 1
    assert "structured_outputs" in requests[0]["extra_body"]


@pytest.mark.parametrize("stage,field", [
    ("slow_update", "slow_update_content"), ("meta_skill", "meta_skill_content"),
])
def test_length_recovery_bounds_guidance_and_reuses_successful_response(tmp_path, stage, field):
    from validation_overfitting.skillopt.recovery import COMPLETION_RECOVERY_VERSION
    value, _ = backend(tmp_path, optimizer_max_tokens=4096, context_window=20000)
    requests = []

    def create(**request):
        requests.append(request)
        shortened = "within 4096 output tokens" in request["messages"][0]["content"]
        content = json.dumps({field: r"Check domain constraints before using \boxed{1}."}) if shortened else '{"reasoning":"' + "x" * 4096
        return SimpleNamespace(model_dump=lambda **_: {
            "choices": [{"message": {"content": content}, "finish_reason": "stop" if shortened else "length"}],
            "usage": {"completion_tokens": 30 if shortened else 4096},
        })

    value.module._get_client = lambda role: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    messages = [{"role": "system", "content": "You have no length limit."},
                {"role": "user", "content": "All paired training evidence."}]
    result = value.chat_messages(messages, 16384, 1, stage, role="optimizer")
    assert len(requests) == 2 and all(request["max_tokens"] == 4096 for request in requests)
    assert requests[1]["messages"][-1] == messages[-1]
    assert f'only the required "{field}" string' in requests[1]["messages"][0]["content"]
    assert "grammar" in requests[1]["extra_body"]["structured_outputs"]
    assert json.loads(result[0])[field] == r"Check domain constraints before using \boxed{1}."
    cached = json.loads(next((tmp_path / "calls").glob("??/*.json")).read_text())
    assert cached["optimizer_completion_recovery_version"] == COMPLETION_RECOVERY_VERSION
    value.check_errors()
    assert value.chat_messages(messages, 16384, 1, stage, role="optimizer") == result
    assert len(requests) == 2


def test_length_recovery_stays_bounded_after_a_json_failure(tmp_path):
    value, _ = backend(tmp_path, api_retries=2)
    requests = []
    responses = [('{"reasoning":"cut off', "length"), ('{"slow_update_content": unquoted}', "stop"),
                 ('{"slow_update_content": "Check signs."}', "stop")]

    def create(**request):
        requests.append(request)
        content, reason = responses.pop(0)
        return SimpleNamespace(model_dump=lambda **_: {
            "choices": [{"message": {"content": content}, "finish_reason": reason}], "usage": {},
        })

    value.module._get_client = lambda role: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    value.chat_messages([{"role": "user", "content": "Evidence"}], 16384, 1, "slow_update", role="optimizer")
    assert len(requests) == 3
    for request in requests[1:]:
        assert "within 200 output tokens" in request["messages"][0]["content"]
    assert "json_issue" in requests[-1]["messages"][0]["content"]
    value.check_errors()


def test_resume_uses_budget_feedback_from_legacy_truncation_archive(tmp_path):
    failed, _ = backend(tmp_path, content='{"reasoning":"unfinished', finish_reason="length", api_retries=0)
    messages = [{"role": "user", "content": "Original evidence"}]
    with pytest.raises(OptimizerResponseError):
        failed.chat_messages(messages, 16384, 1, "slow_update", role="optimizer")
    archive = next((tmp_path / "calls" / "invalid").rglob("*.json"))
    original_archive = archive.read_bytes()

    resumed, requests = backend(tmp_path, content='{"slow_update_content": "Check signs."}')
    resumed.chat_messages(messages, 16384, 1, "slow_update", role="optimizer")
    assert len(requests) == 1
    assert "within 200 output tokens" in requests[0]["messages"][0]["content"]
    assert requests[0]["messages"][-1] == messages[0]
    assert archive.read_bytes() == original_archive
    resumed.check_errors()
