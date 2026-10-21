"""The checked-in patch must describe every local change to the pinned trainer."""

import difflib
from pathlib import Path

import pytest

pytest.importorskip("skillopt")
import skillopt.engine.trainer as upstream
from validation_overfitting.skillopt._vendor import trainer


def test_vendored_patch_matches_installed_pinned_source():
    original = Path(upstream.__file__).read_text()
    local = Path(trainer.__file__)
    expected = "".join(difflib.unified_diff(
        original.splitlines(keepends=True), local.read_text().splitlines(keepends=True),
        fromfile="upstream/skillopt/engine/trainer.py",
        tofile="local/validation_overfitting/skillopt/_vendor/trainer.py",
    ))
    assert local.with_suffix(".patch").read_text() == expected
