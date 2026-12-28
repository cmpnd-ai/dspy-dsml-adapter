"""Unit tests for DSML parsing and value decoding across V4, V4.1, V3.2, and ASCII dialects."""

from typing import Literal

import pydantic
import pytest
from dspy.adapters.types.reasoning import Reasoning

from dspy_dsml_adapter.parsing import (
    DSML_TOKEN,
    RawDSMLParam,
    decode_field_for_annotation,
    decode_param_for_schema,
    extract_dsml_params,
    has_dsml_call,
    has_dsml_params,
    is_string_like_annotation,
    split_thought_and_calls,
    strip_think,
)


# -------- strip_think --------


def test_strip_think_balanced():
    assert strip_think("<think>internal reasoning</think>\nHello") == "Hello"


def test_strip_think_multiple():
    assert strip_think("<think>a</think>hi<think>b</think>bye") == "hibye"


def test_strip_think_orphan_closer():
    assert strip_think("  </think>\nAnswer") == "Answer"


def test_strip_think_unclosed_tail():
    assert strip_think("Before<think>never closes...") == "Before"


def test_strip_think_passthrough():
    assert strip_think("No think tags here") == "No think tags here"


# -------- split_thought_and_calls across all dialects --------


def test_split_v4_unspaced_single_call():
    text = (
        "Let me check Tokyo.\n\n"
        f"<{DSML_TOKEN}tool_calls>\n"
        f'<{DSML_TOKEN}invoke name="get_weather">\n'
        f'<{DSML_TOKEN}parameter name="city" string="true">Tokyo</{DSML_TOKEN}parameter>\n'
        f'<{DSML_TOKEN}parameter name="days" string="false">3</{DSML_TOKEN}parameter>\n'
        f"</{DSML_TOKEN}invoke>\n"
        f"</{DSML_TOKEN}tool_calls>"
    )
    thought, calls = split_thought_and_calls(text)
    assert thought == "Let me check Tokyo."
    assert len(calls) == 1
    name, params = calls[0]
    assert name == "get_weather"
    assert params == [
        RawDSMLParam("city", "Tokyo", True),
        RawDSMLParam("days", "3", False),
    ]


def test_split_v41_spaced_single_call():
    text = (
        "Checking weather.\n\n"
        f"<{DSML_TOKEN} calls>\n"
        f'<{DSML_TOKEN} invoke name="get_weather">\n'
        f'<{DSML_TOKEN} parameter name="city" string="true">Paris</{DSML_TOKEN} parameter>\n'
        f"</{DSML_TOKEN} invoke>\n"
        f"</{DSML_TOKEN} calls>"
    )
    thought, calls = split_thought_and_calls(text)
    assert thought == "Checking weather."
    assert len(calls) == 1
    assert calls[0] == ("get_weather", [RawDSMLParam("city", "Paris", True)])


def test_split_v32_function_calls():
    text = (
        f"<{DSML_TOKEN}function_calls>\n"
        f'<{DSML_TOKEN}invoke name="search">\n'
        f'<{DSML_TOKEN}parameter name="q" string="true">dspy</{DSML_TOKEN}parameter>\n'
        f"</{DSML_TOKEN}invoke>\n"
        f"</{DSML_TOKEN}function_calls>"
    )
    thought, calls = split_thought_and_calls(text)
    assert thought == ""
    assert calls == [("search", [RawDSMLParam("q", "dspy", True)])]


def test_split_ascii_pipe_fallback():
    text = (
        "Checking.\n"
        "<|DSML| calls>\n"
        '<|DSML| invoke name="calc">\n'
        '<|DSML| parameter name="expr" string="true">2 + 2</|DSML| parameter>\n'
        "</|DSML| invoke>\n"
        "</|DSML| calls>"
    )
    thought, calls = split_thought_and_calls(text)
    assert thought == "Checking."
    assert calls == [("calc", [RawDSMLParam("expr", "2 + 2", True)])]


def test_split_parallel_tool_calls():
    text = (
        "Checking both cities.\n\n"
        f"<{DSML_TOKEN}tool_calls>\n"
        f'<{DSML_TOKEN}invoke name="get_weather">\n'
        f'<{DSML_TOKEN}parameter name="city" string="true">Tokyo</{DSML_TOKEN}parameter>\n'
        f"</{DSML_TOKEN}invoke>\n"
        f'<{DSML_TOKEN}invoke name="get_weather">\n'
        f'<{DSML_TOKEN}parameter name="city" string="true">Paris</{DSML_TOKEN}parameter>\n'
        f"</{DSML_TOKEN}invoke>\n"
        f"</{DSML_TOKEN}tool_calls>"
    )
    thought, calls = split_thought_and_calls(text)
    assert thought == "Checking both cities."
    assert [c[0] for c in calls] == ["get_weather", "get_weather"]
    assert [c[1][0].raw_value for c in calls] == ["Tokyo", "Paris"]


def test_split_zero_arg_tool_and_self_closing():
    text1 = f'<{DSML_TOKEN}invoke name="current_year"></{DSML_TOKEN}invoke>'
    assert split_thought_and_calls(text1) == ("", [("current_year", [])])

    text2 = f'<{DSML_TOKEN}invoke name="current_year" />'
    assert split_thought_and_calls(text2) == ("", [("current_year", [])])


def test_split_no_call():
    assert split_thought_and_calls("Just plain text.") == ("Just plain text.", [])
    assert not has_dsml_call("Just plain text.")


# -------- extract_dsml_params --------


def test_extract_params_preserves_multiline_code_and_html():
    code = 'def f(x):\n    if x < 10:\n        return "<code>[[ ## answer ## ]]</code>"\n    return "ok"'
    text = (
        f'<{DSML_TOKEN}parameter name="plan" string="true">Write helper</{DSML_TOKEN}parameter>\n'
        f'<{DSML_TOKEN}parameter name="code" string="true">\n{code}\n</{DSML_TOKEN}parameter>'
    )
    params = extract_dsml_params(text)
    assert len(params) == 2
    assert params[0] == RawDSMLParam("plan", "Write helper", True)
    assert decode_field_for_annotation(params[1], str) == code
    assert has_dsml_params(text)


def test_extract_params_flexible_attrs_and_field_alias():
    text = (
        f"<{DSML_TOKEN} parameter string='false' name='count'>42</{DSML_TOKEN} parameter>\n"
        f'<{DSML_TOKEN} field name="note">raw</{DSML_TOKEN} field>'
    )
    params = extract_dsml_params(text)
    assert params == [
        RawDSMLParam("count", "42", False),
        RawDSMLParam("note", "raw", None),
    ]


# -------- decode_param_for_schema --------


def test_decode_param_string_true_keeps_numeric_text():
    p = RawDSMLParam("zip", "007", True)
    assert decode_param_for_schema(p, {"type": "string"}) == "007"
    assert decode_param_for_schema(p, None) == "007"


def test_decode_param_string_false_decodes_json():
    assert decode_param_for_schema(RawDSMLParam("n", "42", False), {"type": "integer"}) == 42
    assert decode_param_for_schema(RawDSMLParam("xs", "[1, 2, 3]", False), {"type": "array"}) == [1, 2, 3]
    assert decode_param_for_schema(RawDSMLParam("ok", "true", False), {"type": "boolean"}) is True
    assert decode_param_for_schema(RawDSMLParam("opt", "null", False), {"anyOf": [{"type": "string"}, {"type": "null"}]}) is None


def test_decode_param_coerces_when_model_flips_string_attr():
    # Model set string="true" for an integer arg -> still decodes to int
    assert decode_param_for_schema(RawDSMLParam("limit", "10", True), {"type": "integer"}) == 10
    # Model set string="false" with number for a string arg -> coerces to str
    assert decode_param_for_schema(RawDSMLParam("code", "123", False), {"type": "string"}) == "123"


def test_decode_param_handles_sql_and_quotes_verbatim():
    sql = "SELECT * FROM users WHERE name LIKE '%''%'"
    p = RawDSMLParam("query", sql, True)
    assert decode_param_for_schema(p, {"type": "string"}) == sql


# -------- decode_field_for_annotation --------


class _Item(pydantic.BaseModel):
    name: str
    score: float


def test_decode_field_typed_annotations():
    assert decode_field_for_annotation(RawDSMLParam("a", "hello", True), str) == "hello"
    assert decode_field_for_annotation(RawDSMLParam("r", "step 1", True), Reasoning) == Reasoning(content="step 1")
    assert decode_field_for_annotation(RawDSMLParam("n", "7", False), int) == 7
    assert decode_field_for_annotation(RawDSMLParam("f", "0.75", False), float) == 0.75
    assert decode_field_for_annotation(RawDSMLParam("b", "false", False), bool) is False
    assert decode_field_for_annotation(RawDSMLParam("xs", '["a", "b"]', False), list[str]) == ["a", "b"]
    assert decode_field_for_annotation(RawDSMLParam("d", '{"k": 1}', False), dict[str, int]) == {"k": 1}
    assert decode_field_for_annotation(RawDSMLParam("m", '{"name": "x", "score": 1.5}', False), _Item) == _Item(name="x", score=1.5)
    assert decode_field_for_annotation(RawDSMLParam("opt", "null", False), str | None) is None
    assert decode_field_for_annotation(RawDSMLParam("opt", "null", True), str | None) == "null"
    assert decode_field_for_annotation(RawDSMLParam("lit", "high", True), Literal["low", "high"]) == "high"


def test_extract_params_repairs_fused_close_open_boundary():
    """Regression test from real DeepSeek-V4.1-Flash RLM trace where the model
    fused `</｜DSML｜parameter><｜DSML｜parameter name="code" string="true">`
    into `</｜DSML｜parameter name="code" string="true">`."""
    text = (
        f'<{DSML_TOKEN}parameter name="plan" string="true">'
        "Parse the context into files and functions."
        f'</{DSML_TOKEN}parameter name="code" string="true">\n'
        "import re\nprint(len(context))\n"
        f"</{DSML_TOKEN}parameter>"
    )
    params = extract_dsml_params(text)
    assert len(params) == 2
    assert params[0].name == "plan"
    assert decode_field_for_annotation(params[0], str) == "Parse the context into files and functions."
    assert params[1].name == "code"
    assert decode_field_for_annotation(params[1], str) == "import re\nprint(len(context))"


def test_is_string_like_annotation():
    assert is_string_like_annotation(str) is True
    assert is_string_like_annotation(Reasoning) is True
    assert is_string_like_annotation(str | None) is True
    assert is_string_like_annotation(Literal["a", "b"]) is True
    assert is_string_like_annotation(int) is False
    assert is_string_like_annotation(list[str]) is False
    assert is_string_like_annotation(_Item) is False
