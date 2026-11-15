"""CLI contracts: epoch intent, filters, and lazy optional imports."""

import sys
from types import ModuleType
from unittest.mock import Mock, patch

import pytest

from validation_overfitting.cli import build_parser
from validation_overfitting import skillopt as skillopt_package
from validation_overfitting.skillopt import cli


def test_epoch_commands_are_distinct():
    parser = build_parser()
    run = parser.parse_args(["skillopt", "run", "--config", "c.yaml", "--epochs", "8"])
    assert run.epochs == 8
    extend = parser.parse_args(["skillopt", "extend", "--config", "c.yaml", "--additional-epochs", "8"])
    assert extend.additional_epochs == 8
    resume = parser.parse_args(["skillopt", "resume", "--config", "c.yaml"])
    assert not hasattr(resume, "epochs")
    for bad in (
        ["run", "--epochs", "0"], ["run", "--epochs", "-1"],
        ["extend"], ["extend", "--additional-epochs", "0"],
        ["resume", "--epochs", "8"], ["run", "--additional-epochs", "8"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(["skillopt", *bad, "--config", "c.yaml"])


def test_run_dispatch_preserves_initial_epoch_override(capsys):
    runner = ModuleType("validation_overfitting.skillopt.runner")
    runner.execute = Mock(return_value=[{"completed_epochs": 8}])
    args = build_parser().parse_args([
        "skillopt", "run", "--config", "c.yaml", "--epochs", "8", "--model", "qwen",
        "--model", "llama", "--dataset", "harp", "--seed", "0", "--seed", "1",
        "--validation-fraction", "0.25", "--train-examples", "40", "--workers", "2",
        "--solver-max-tokens", "1024", "--validation-holdouts", "3",
        "--validation-holdout-strategy", "majority_pooled", "--no-plots", "--skip-preflight",
    ])
    sentinel = object()
    with (
        patch.object(cli, "load_config", return_value=sentinel) as loader,
        patch.dict(sys.modules, {runner.__name__: runner}),
        patch.object(skillopt_package, "runner", runner, create=True),
    ):
        assert args.func(args) == 0
    runner.execute.assert_called_once_with(
        sentinel, action="run", filters={"models": ["qwen", "llama"], "datasets": ["harp"],
        "seeds": [0, 1], "validation_fractions": [0.25]}, epochs=8, additional_epochs=None,
        plot=False, preflight=False,
    )
    overrides = loader.call_args.kwargs["overrides"]
    assert overrides["train_examples"] == 40
    assert overrides["solver_max_tokens"] == 1024
    assert overrides["validation_holdouts"] == 3
    assert overrides["validation_holdout_strategy"] == "majority_pooled"
    assert "epochs" not in overrides
    assert '"completed_epochs": 8' in capsys.readouterr().out


@pytest.mark.parametrize("action", ["estimate", "status"])
def test_readonly_dispatch(action):
    runner = ModuleType("validation_overfitting.skillopt.runner")
    operation = Mock(return_value={})
    setattr(runner, action, operation)
    args = build_parser().parse_args(["skillopt", action, "--config", "c.yaml"])
    with (
        patch.object(cli, "load_config", return_value="config"),
        patch.dict(sys.modules, {runner.__name__: runner}),
        patch.object(skillopt_package, "runner", runner, create=True),
    ):
        args.func(args)
    operation.assert_called_once_with("config", {"models": None, "datasets": None, "seeds": None, "validation_fractions": None})


def test_optional_library_is_not_required_for_help():
    with patch.dict(sys.modules, {"skillopt": None}):
        parser = build_parser()
        args = parser.parse_args(["skillopt", "plot"])
        assert args.runs_dir == "results_v7"
        assert parser.parse_args(["run", "--config", "c.yaml"]).command == "run"
