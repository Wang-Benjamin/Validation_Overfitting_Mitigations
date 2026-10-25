import json
from pathlib import Path

import pytest

from validation_overfitting.skillopt.structured import JSON_TEXT_GRAMMAR, constrained_extra_body


@pytest.fixture(scope="module")
def accepts():
    xgr = pytest.importorskip("xgrammar", reason="Install .[structured-test] for native decoder checks")
    info = xgr.TokenizerInfo([bytes([index]) for index in range(256)] + [b"<eos>"], stop_token_ids=256)
    compiled = xgr.GrammarCompiler(info).compile_grammar(xgr.Grammar.from_ebnf(JSON_TEXT_GRAMMAR))

    def check(raw):
        matcher = xgr.GrammarMatcher(compiled)
        # Check EOS too: a valid prefix is not necessarily a complete object.
        return matcher.accept_string(raw) and matcher.accept_token(256)
    return check


def test_native_decoder_rejects_all_forbidden_controls_in_content_and_keys(accepts):
    for ordinal in [*range(32), *range(127, 160)]:
        if ordinal == 10:
            continue
        for ensure_ascii in (False, True):
            for value in ({"content": chr(ordinal)}, {"key" + chr(ordinal): "value"}):
                assert not accepts(json.dumps(value, ensure_ascii=ensure_ascii)), (ordinal, ensure_ascii)


@pytest.mark.parametrize("value", [
    r"Use \boxed{\frac{\theta}{\rho}} and \nabla f.",
    "Markdown \"quoted\" / slash \\ backslash\nnext\r\nlast",
    "Unicode α² ∈ ℝ 😀 中文", "", "heading\n\nbody",
])
def test_native_decoder_preserves_valid_latex_unicode_and_layout(accepts, value):
    raw = json.dumps({"content": value})
    assert accepts(raw)
    assert json.loads(raw)["content"] == value


def test_native_decoder_rejects_supplied_missing_quote_and_underescaped_boxed(accepts):
    raw = (Path(__file__).parent / "fixtures" / "analyst_missing_quote.txt").read_text()
    assert not accepts(raw)
    assert not accepts(r'{"patch":{"edits":[{"op":"append","content":"Use \boxed{A}."}]}}')
    assert accepts(r'{"patch":{"edits":[{"op":"append","content":"Use \\boxed{A}."}]}}')
    assert not accepts('{"patch":')


def test_native_decoder_handles_nested_arbitrary_optimizer_metadata_and_crlf_encodings(accepts):
    assert accepts(json.dumps({"nested": [{"whatever": [1, -0.5, True, None, {}]}]}))
    for encoded in [r'\r\n', r'\u000d\u000a', r'\r\u000A', r'\u000D\n']:
        assert accepts('{"content":"first' + encoded + 'last"}')


def test_constraints_preserve_qwen_template_settings():
    original = {"chat_template_kwargs": {"enable_thinking": False}}
    constrained = constrained_extra_body(original)
    assert "structured_outputs" not in original
    assert constrained["chat_template_kwargs"] == original["chat_template_kwargs"]
    assert constrained["structured_outputs"]["grammar"] == JSON_TEXT_GRAMMAR
