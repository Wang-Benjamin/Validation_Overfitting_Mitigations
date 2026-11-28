r"""vLLM JSON decoding grammar matching our decoded-text integrity policy.

JSON mode alone permits \b, \f, and Unicode-escaped controls. This grammar
excludes their encodings in every string, including keys, without prescribing
the optimizer's schema or mathematical content. Client validation remains final.
"""

GRAMMAR_VERSION = "json_text_integrity_ebnf_v1"

# Non-layout C0/C1 controls are forbidden in both literal and escaped forms.
# LF is allowed; CR is only allowed as one unit paired with LF. Every other
# Unicode escape is preserved, including correctly escaped LaTeX backslashes.
# Emit non-ASCII characters via JSON Unicode escapes: this avoids native
# grammar backends' differing interpretations of multibyte character ranges.
JSON_TEXT_GRAMMAR = r'''
root ::= ws object ws
object ::= "{" ws (member ("," ws member)*)? "}"
member ::= string ws ":" ws value ws
array ::= "[" ws (value ws ("," ws value ws)*)? "]"
value ::= object | array | string | number | "true" | "false" | "null"
string ::= "\"" character* "\""
character ::= [\x20-\x21\x23-\x5b\x5d-\x7e] | "\\" ["\\/] | lf | crlf | "\\u" safe-hex
lf ::= "\\n" | "\\u000" [aA]
crlf ::= ("\\r" | "\\u000" [dD]) lf
safe-hex ::= [1-9a-fA-F] hex hex hex | "0" [1-9a-fA-F] hex hex | "00" [2-6a-fA-F] hex | "007" [0-9a-eA-E]
hex ::= [0-9a-fA-F]
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws ::= [ \n\r\t]*
'''.strip()


def constrained_extra_body(existing: dict | None = None) -> dict:
    """Keep model chat-template arguments alongside the decoding constraint.

    A thinking model (chat_template_kwargs.enable_thinking) answers a
    constrained correction without thinking: the grammar applies only after
    the reasoning ends, and an unbounded reasoning pass before a short JSON
    object can outlast the request timeout (Qwen3.5-4B as its own optimizer
    timed out on every retry of one analyst correction)."""
    body = {**(existing or {}), "structured_outputs": {"grammar": JSON_TEXT_GRAMMAR}}
    if isinstance(body.get("chat_template_kwargs"), dict) and body["chat_template_kwargs"].get("enable_thinking"):
        body["chat_template_kwargs"] = {**body["chat_template_kwargs"], "enable_thinking": False}
    return body


def native_smoke_check() -> dict:
    """Compile/check the real decoder on CPU, without model or endpoint calls."""
    import json
    try:
        import xgrammar as xgr
    except ImportError as exc:
        raise RuntimeError("Run this check in the vLLM environment, or install .[structured-test].") from exc
    info = xgr.TokenizerInfo([bytes([i]) for i in range(256)] + [b"<eos>"], stop_token_ids=256)
    compiled = xgr.GrammarCompiler(info).compile_grammar(xgr.Grammar.from_ebnf(JSON_TEXT_GRAMMAR))
    for text, expected in [
        (json.dumps({"content": r"Use \boxed{\frac{1}{2}}." + "\nα²\r\nnext"}), True),
        (r'{"content":"Use \boxed{A}."}', False),
        ('{"content":"unclosed\n}', False),
        (r'{"content":"\u0008oxed{A}"}', False),
    ]:
        matcher = xgr.GrammarMatcher(compiled)
        accepted = matcher.accept_string(text) and matcher.accept_token(256)
        if accepted != expected:
            raise RuntimeError("Native decoder failed the JSON text-integrity grammar check")
    return {"grammar_version": GRAMMAR_VERSION, "native_checks_passed": True}


if __name__ == "__main__":
    import json
    print(json.dumps(native_smoke_check()))
