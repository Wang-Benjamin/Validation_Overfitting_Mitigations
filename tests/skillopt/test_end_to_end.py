"""Exercise the actual dispatcher, HARP grader, optimizer stages, and reporting.

Only the endpoint and its tokenizer are fake. No optimizer/trainer/adapter
functions are replaced, so wire and stage-contract regressions are visible.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("skillopt")

from skillopt.model import openai_compatible_backend as transport
from validation_overfitting.config import DatasetConfig
from validation_overfitting.datasets.base import DatasetBundle, Example
from validation_overfitting.skillopt import backend, runner
from validation_overfitting.skillopt.config import SkillOptConfig, SkillOptModelConfig
from validation_overfitting.skillopt.context import OptimizerResponseError
from validation_overfitting.skillopt.recovery import RECOVERY_MARKER


@pytest.mark.parametrize("served_model", ["Meta-Llama-3-8B", "Qwen/Qwen3-4B", "DeepSeek-V2-Lite"])
@pytest.mark.parametrize("inject_corruption", [False, True, "until_resume", "missing_quote_until_resume", "slow_length_until_resume"])
@pytest.mark.parametrize("dataset", ["harp", "math", "livemath"])
def test_real_pipeline_with_each_model_contract(tmp_path, monkeypatch, served_model, inject_corruption, dataset,
                                              policy="legacy"):
    secret = "fixture-secret-must-never-enter-artifacts"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    def examples(split):
        return tuple(Example(
            id=f"{split}/{index}", domain=dataset,
            task=(f"{split} problem {index}: choose the correct option. (A) 1 (B) 2" if dataset != "math"
                  else f"{split} problem {index}: compute the requested value."),
            grading_payload=({"format": "choice", "answer": "1", "answer_choice": "A",
                              "choices": [{"label": "A", "text": "1"}, {"label": "B", "text": "2"}]}
                             if dataset != "math"
                             else {"format": "expression", "answer": "1"}),
            category="level_1/algebra",
            private_metadata={"reference_solutions": ["TRAINING_ONLY_SOLUTION"]} if split == "train" else {},
        ) for index in range(4))

    bundle = DatasetBundle(dataset, examples("train"), examples("validation"), examples("test"), "fixture", 0)
    monkeypatch.setattr(runner, "load_dataset_bundle", lambda *a, **kw: bundle)
    requests = []
    request_operations = {}
    blocked = inject_corruption in {"until_resume", "missing_quote_until_resume", "slow_length_until_resume",
                                   "grounded_ids_until_resume"}

    class Counter:
        source = "fake_endpoint"

        def __init__(self, config):
            pass

        def count(self, messages, **kwargs):
            return sum(len(str(message.get("content", ""))) for message in messages) // 4 + 20

    monkeypatch.setattr(backend, "ChatTokenCounter", Counter)

    def completion(role, **request):
        request_operations[id(request)] = transport._chat_messages_impl.__self__.operation_identity
        requests.append((role, request))
        user = request["messages"][-1]["content"]
        finish_reason = "stop"
        if role == "optimizer":
            payload = json.loads(user) if user.startswith("{") else {}
            if '"ready": true' in user:
                content = '{"ready": true}'
            else:
                edit = {"op": "append", "content": r"CHECK: verify arithmetic before \boxed{A}."}
                edits = [edit, *[{"op": "append", "content": f"CHECK: alternative check {index}."}
                                  for index in range(4)]]
                if policy == "guard_repair" and "rejected_edits" not in payload:
                    edits = [{**edit, "op": "insert_after", "target": "<!-- SLOW_UPDATE_START -->"}
                             for edit in edits]
                content = json.dumps({
                    "patch": {"reasoning": "Use a reusable check.", "edits": edits},
                    "edits": edits, "selected_indices": [0],
                    "slow_update_content": "CHECK: preserve successful arithmetic checks.",
                    "meta_skill_content": "Preserve checks that improved training trajectories.",
                    "decision": "keep" if policy == "grounded_keep" else "update",
                    "rules": [] if policy == "grounded_keep" else [{
                        "example_ids": [payload["samples"][0]["training_reference"]["example_id"]]
                                       if "samples" in payload else ["unused"],
                        "observed_error": "Arithmetic checking was omitted.",
                        "when": "an algebraic expression is simplified",
                        "procedure": "CHECK: substitute the result into the original equation.",
                        "check": "Verify that both sides agree.",
                    }],
                })
                if inject_corruption == "slow_length_until_resume":
                    if blocked and "## Previous Slow Update Guidance" in user:
                        content = '{"reasoning":"' + "Long analysis. " * 500
                        finish_reason = "length"
                elif inject_corruption == "grounded_ids_until_resume":
                    if blocked and "samples" in payload:
                        parsed = json.loads(content)
                        parsed["rules"][0]["example_ids"] = ["invented-training-id"]
                        content = json.dumps(parsed)
                elif inject_corruption and (blocked or "structured_outputs" not in request.get("extra_body", {})):
                    if inject_corruption == "missing_quote_until_resume":
                        content = (Path(__file__).parent / "fixtures" / "analyst_missing_quote.txt").read_text()
                    else:
                        content = content.replace(r"\\boxed", r"\boxed")
        elif user == "Reply with ready.":
            content = "ready"
        else:
            system = request["messages"][0]["content"]
            right, wrong = (r"\boxed{A}", r"\boxed{B}") if dataset == "harp" else (r"\boxed{1}", r"\boxed{2}")
            if dataset == "livemath":
                right, wrong = "<answer>A</answer>", "<answer>B</answer>"
                assert "<answer>" in system and "\\boxed" not in system.split("Current skill:")[0]
            content = right if "CHECK:" in system and not user.startswith("test") else wrong
        raw = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
               "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40}}
        return SimpleNamespace(model_dump=lambda **kwargs: raw)

    def client(role):
        return SimpleNamespace(
            models=SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=served_model)])),
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: completion(role, **kwargs))),
        )

    monkeypatch.setattr(transport, "_get_client", client)
    config = SkillOptConfig(
        models=(SkillOptModelConfig("fixture", "openai/" + served_model, api_base="http://fake/v1"),),
        datasets=(DatasetConfig(dataset),), seeds=(0,), validation_fractions=(1.0,),
        epochs=2, train_examples=4, batch_size=2, minibatch_size=1, workers=2, analyst_workers=2,
        slow_update_samples=2, output_dir=str(tmp_path),
        validation_holdouts=3 if dataset == "livemath" else 1,
        validation_holdout_strategy="majority_pooled" if dataset == "livemath" else "majority",
        guard_fast_edits=policy != "legacy",
        grounded_slow_updates=policy.startswith("grounded"),
    )
    if blocked:
        expected = ("finish_reason='length'" if inject_corruption == "slow_length_until_resume" else
                    "supplied training example IDs" if inject_corruption == "grounded_ids_until_resume" else
                    "Invalid optimizer JSON" if inject_corruption == "missing_quote_until_resume" else "U\\+0008")
        with pytest.raises(OptimizerResponseError, match=expected):
            runner.execute(config, plot=False)
        original_config = None
        if inject_corruption == "slow_length_until_resume":
            from validation_overfitting.skillopt.migration import _PRE_COMPLETION_IMPLEMENTATION, _PRE_COMPLETION_TRAINER
            path = next(tmp_path.glob("**/config.json"))
            saved = json.loads(path.read_text())
            saved.pop("optimizer_completion_recovery_version")
            saved["implementation_sha256"] = _PRE_COMPLETION_IMPLEMENTATION
            saved["trainer_sha256"] = _PRE_COMPLETION_TRAINER
            path.write_text(json.dumps(saved))
            original_config = path.read_bytes()
        if inject_corruption == "grounded_ids_until_resume":
            from validation_overfitting.skillopt.migration import _PRE_GROUNDED_IDS_IMPLEMENTATION
            path = next(tmp_path.glob("**/config.json"))
            saved = json.loads(path.read_text())
            saved.pop("grounded_evidence_id_version")
            saved["implementation_sha256"] = _PRE_GROUNDED_IDS_IMPLEMENTATION
            path.write_text(json.dumps(saved))
            original_config = path.read_bytes()
        blocked = False
        before_resume = len(requests)
        summary = runner.execute(config, action="resume", plot=False)[0]
        corrected = [request for role, request in requests[before_resume:] if role == "optimizer"]
        assert RECOVERY_MARKER in json.dumps(corrected[0]["messages"])
        if original_config is not None:
            assert path.read_bytes() == original_config
            if inject_corruption == "grounded_ids_until_resume":
                assert summary["grounded_evidence_id_mode"] == "continued"
                assert "allowed_example_ids list:" in corrected[0]["messages"][0]["content"]
                for role, request in requests[before_resume:]:
                    operation = request_operations[id(request)]
                    assert "/step_" not in operation
                    assert not (role == "target" and any(
                        f"/slow/rollout/{phase}/" in operation for phase in ("rollout_prev", "rollout_curr")))
            else:
                assert summary["optimizer_completion_recovery_mode"] == "continued"
                assert "within 4096 output tokens" in corrected[0]["messages"][0]["content"]
    else:
        summary = runner.execute(config, plot=False)[0]
    assert summary["completed_epochs"] == 2
    assert summary["baseline_validation_accuracy"] == 0
    assert summary["final_validation_accuracy"] == 1
    assert summary["final_test_accuracy"] == 0
    assert summary["accepted_updates"] == summary["far_denominator"] == 1
    assert summary["far_rate"] == 1
    def test_requests():
        return [request for role, request in requests if role == "target"
                and request["messages"][-1]["content"].startswith("test problem")]

    assert len(test_requests()) == 2 * len(bundle.test)  # Baseline and changed epoch one only.
    optimizer_inputs = [json.dumps(request["messages"]) for role, request in requests if role == "optimizer"]
    for role, request in requests:
        if role == "optimizer" and RECOVERY_MARKER in json.dumps(request["messages"]):
            assert "grammar" in request["extra_body"]["structured_outputs"]
    assert all("test problem" not in content and "validation problem" not in content for content in optimizer_inputs)
    assert any("TRAINING_ONLY_SOLUTION" in content for content in optimizer_inputs)
    expected_guidance = "LiveMath research mathematics" if dataset == "livemath" else f"{dataset.upper()} competition mathematics"
    assert any(expected_guidance in content for content in optimizer_inputs)
    assert all(f"For {dataset.upper()} proposals," in content for content in optimizer_inputs)
    settings = json.loads(next(tmp_path.glob("**/config.json")).read_text())
    assert settings["dataset"] == dataset and settings["protocol"].startswith(dataset + "_skillopt_")
    call_records = [json.loads(path.read_text()) for path in tmp_path.glob("**/calls/*/*.json")]
    target_stages = [record["stage"] for record in call_records if record.get("role") == "target"]
    assert any(stage == dataset + "_validation" for stage in target_stages)
    assert all(request["model"] == served_model for _, request in requests)
    assert all("\b" not in request["messages"][0]["content"] for role, request in requests if role == "target")
    if "Qwen" in served_model:
        assert all(request["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False for _, request in requests)
    calls = len(requests)
    repeated = runner.execute(config, action="resume", plot=False)[0]
    assert repeated["completed_epochs"] == 2
    assert len(requests) == calls  # even preflight completions are reusable
    extended = runner.execute(config, action="extend", additional_epochs=1, plot=False)[0]
    assert extended["completed_epochs"] == extended["target_epochs"] == 3
    assert len(test_requests()) == 2 * len(bundle.test)  # Epochs two and three reuse test accuracy.
    if inject_corruption and inject_corruption not in {"slow_length_until_resume", "grounded_ids_until_resume"}:
        invalid = [json.loads(path.read_text()) for path in tmp_path.glob("**/calls/invalid/**/*.json")]
        slow_stage = "grounded_slow_update" if policy.startswith("grounded") else "slow_update"
        assert {row["stage"] for row in invalid} >= {"analyst", "merge", "ranking", slow_stage, "meta_skill"}
        if inject_corruption == "missing_quote_until_resume":
            assert all(row["json_issue"]["line"] == 7 and row["json_issue"]["column"] == 123 for row in invalid)
        else:
            assert all("U+0008" in row["validation_error"] for row in invalid)
        from validation_overfitting.skillopt.text_integrity import text_issues
        assert all(not list(text_issues(path.read_bytes().decode())) for path in tmp_path.glob("**/skills/**/*.md"))
    assert all(secret not in path.read_text() for path in tmp_path.rglob("*.json"))
    if policy.startswith("grounded"):
        grounded = [request for role, request in requests if role == "optimizer"
                    and '"samples":' in request["messages"][-1]["content"]]
        assert grounded
        for request in grounded:
            assert "TRAINING_ONLY_SOLUTION" in request["messages"][-1]["content"]
            assert "validation problem" not in request["messages"][-1]["content"]
            assert "test problem" not in request["messages"][-1]["content"]
        assert settings["protocol"].startswith("livemath_skillopt_v4_edit_guard_v1_grounded_slow_v1")


@pytest.mark.parametrize("policy", ["edit_guard", "guard_repair", "grounded", "grounded_keep"])
@pytest.mark.parametrize("corruption", [False, "until_resume"])
def test_new_policies_start_resume_and_extend_through_real_dispatcher(tmp_path, monkeypatch, policy, corruption):
    test_real_pipeline_with_each_model_contract(tmp_path, monkeypatch, "Qwen/Qwen3-4B", corruption,
                                               "livemath", policy=policy)


def test_failed_grounded_ids_resume_previous_source_without_replaying_completed_calls(tmp_path, monkeypatch):
    test_real_pipeline_with_each_model_contract(tmp_path, monkeypatch, "Qwen/Qwen3-4B",
                                               "grounded_ids_until_resume", "livemath", policy="grounded")
