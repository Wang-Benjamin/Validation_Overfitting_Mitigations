"""Configuration guards and compatibility with existing endpoint settings."""

from dataclasses import replace
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from validation_overfitting.config import DatasetConfig, ModelConfig
from validation_overfitting.skillopt.config import SkillOptConfig, SkillOptModelConfig, load_config


def test_optimizer_fix_configs_are_opt_in_and_protocols_are_distinct():
    from dataclasses import replace
    from validation_overfitting.skillopt.runner import _settings
    root = Path(__file__).resolve().parents[2]
    legacy = load_config(root / "configs/skillopt_livemath.yaml")
    guarded = load_config(root / "configs/skillopt_livemath_edit_guard.yaml")
    grounded = load_config(root / "configs/skillopt_livemath_grounded.yaml")
    ensemble = load_config(root / "configs/skillopt_livemath_grounded_multi_holdout.yaml")
    assert not legacy.guard_fast_edits and not legacy.grounded_slow_updates
    assert guarded.guard_fast_edits and not guarded.grounded_slow_updates
    assert grounded.guard_fast_edits and grounded.grounded_slow_updates
    assert grounded.datasets == ensemble.datasets == legacy.datasets
    assert grounded.models == ensemble.models == legacy.models
    assert grounded.validation_fractions == guarded.validation_fractions == (1.0,)
    assert ensemble.validation_holdouts == 3 and ensemble.validation_holdout_strategy == "majority_pooled"
    protocols = [_settings(c, c.models[0], c.datasets[0], 0, 1.0, 10)["protocol"]
                 for c in (legacy, guarded, grounded, ensemble)]
    assert len(set(protocols)) == 4
    assert protocols[0] == "livemath_skillopt_v3_text_integrity"
    assert all("v4" in p for p in protocols[1:])
    with pytest.raises(ValueError, match="requires use_slow_update"):
        replace(grounded, use_slow_update=False)
    with pytest.raises(ValueError, match="must be a boolean"):
        replace(grounded, guard_fast_edits="yes")


def config(**kwargs):
    return SkillOptConfig(
        models=(SkillOptModelConfig(name="fixture", model="openai/fixture", api_base="http://fake/v1"),),
        datasets=(DatasetConfig(name="harp"),), **kwargs,
    )


def test_defaults_and_existing_model_compatibility():
    result = config()
    assert result.epochs == 10
    assert result.train_examples == 200
    assert result.batch_size == 40
    assert result.accumulation == 1
    assert result.minibatch_size == 8
    assert result.learning_rate == 4
    assert result.min_learning_rate == 2
    assert result.use_slow_update and result.use_meta_skill
    assert result.validation_fractions == (0.25, 0.5, 0.75, 1.0)
    assert result.output_dir == "results_v7"
    converted = replace(result, models=(ModelConfig("old", "openai/base"),))
    assert isinstance(converted.models[0], SkillOptModelConfig)
    assert converted.models[0].model == "openai/base"


@pytest.mark.parametrize("field,value", [
    ("epochs", 0), ("epochs", True), ("epochs", 1.5),
    ("train_examples", 0), ("train_examples", None), ("batch_size", -2),
    ("accumulation", False), ("workers", 0), ("analyst_workers", 0),
    ("slow_update_samples", 0), ("learning_rate", 1.5),
    ("min_learning_rate", 5), ("train_sampling", "random"),
    ("lr_scheduler", "unknown"), ("seeds", []), ("seeds", [0, 0]),
    ("seeds", [True]), ("seeds", [-1]),
    ("validation_fractions", []), ("validation_fractions", [0]),
    ("validation_fractions", [1.1]), ("validation_fractions", [float("nan")]),
    ("validation_fractions", [0.25, 0.25]), ("use_slow_update", "yes"),
    ("use_meta_skill", 1), ("solver_temperature", float("inf")),
    ("optimizer_temperature", -1), ("solver_max_tokens", False), ("output_dir", ""),
    ("validation_holdout_strategy", "unknown"), ("validation_holdout_strategy", "majority_pooled"),
])
def test_invalid_settings(field, value):
    with pytest.raises(ValueError):
        config(**{field: value})


def test_global_overrides_are_applied_to_models():
    result = config(solver_max_tokens=2000, optimizer_max_tokens=1000,
                    solver_temperature=0.2, optimizer_temperature=0.4)
    model = result.models[0]
    assert (model.max_tokens, model.optimizer_max_tokens) == (2000, 1000)
    assert (model.solver_temperature, model.proposer_temperature) == (0.2, 0.4)
    with pytest.raises(ValueError, match="context_window"):
        config(solver_max_tokens=32768)


def test_yaml_defaults_cli_overrides_and_unknown_fields(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("models:\n  - name: qwen\n    model: openai/Qwen/Qwen3-4B\ndatasets:\n  - name: harp\nepochs: 8\n", encoding="utf-8")
    result = load_config(path, {"train_examples": 40, "workers": None})
    assert result.epochs == 8
    assert result.train_examples == 40
    assert result.workers == 16
    assert result.models[0].model == "openai/Qwen/Qwen3-4B"
    with pytest.raises(ValueError, match="Unknown"):
        load_config(path, {"epohs": 4})
    path.write_text("models: invalid\ndatasets: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML list"):
        load_config(path)


def test_checked_in_configs_and_no_silent_llama_endpoint():
    root = Path(__file__).resolve().parents[2]
    result = load_config(root / "configs" / "skillopt.yaml")
    assert {model.name for model in result.models} == {"llama", "qwen", "deepseek"}
    llama = next(model for model in result.models if model.name == "llama")
    with patch.dict(os.environ, {"LLAMA_API_BASE": ""}):
        with pytest.raises(ValueError, match="no API base"):
            llama.resolved_api_base()
    smoke = load_config(root / "configs" / "skillopt_smoke.yaml")
    assert smoke.epochs == 1
    assert smoke.train_examples == 8
    assert smoke.validation_fractions == (0.25,)


def test_public_config_contains_environment_names_not_values():
    model = SkillOptModelConfig("fixture", "openai/fixture", api_key_env="FIXTURE_KEY")
    with patch.dict(os.environ, {"FIXTURE_KEY": "secret-value"}):
        result = replace(config(), models=(model,)).public_dict()
    assert result["models"][0]["api_key_env"] == "FIXTURE_KEY"
    assert "secret-value" not in str(result)


def test_pooled_strategy_is_serialized_and_defaults_preserve_legacy_settings():
    assert "validation_holdout_strategy" not in config(validation_holdouts=3).public_dict()
    result = config(validation_holdouts=3, validation_holdout_strategy="majority_pooled")
    assert result.public_dict()["validation_holdout_strategy"] == "majority_pooled"
