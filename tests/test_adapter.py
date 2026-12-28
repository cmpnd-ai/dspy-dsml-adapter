"""Integration tests for DSMLAdapter with DSPy 3.5.1 Predict, ChainOfThought, ReAct, History, and RLM."""

import asyncio
import dataclasses

import dspy
import pydantic
import pytest
from dspy.adapters.types.reasoning import Reasoning
from dspy.adapters.types.tool import Tool, ToolCallResults, ToolCalls
from dspy.lm15 import Message, Response, TextPart, ThinkingPart, Usage
from dspy.primitives.repl_types import REPLEntry, build_repl_event
from dspy.utils.dummies import DummyLM
from dspy.utils.exceptions import AdapterParseError

from dspy_dsml_adapter import DSMLAdapter
from dspy_dsml_adapter.adapter import _ACTIVE_TOOLS
from dspy_dsml_adapter.parsing import DSML_TOKEN


def get_weather(city: str) -> str:
    """Get weather for a city."""
    return f"Weather in {city}: sunny, 72F."


def _react_signature():
    return dspy.ReAct("question -> answer", tools=[get_weather]).react.signature


def _react_inputs(question="What's the weather in Tokyo?"):
    react = dspy.ReAct("question -> answer", tools=[get_weather])
    return {
        "question": question,
        "history": dspy.History(messages=[]),
        "tools": list(react.tools.values()),
        "turn_budget": "Turn 1 of 20 (19 more after this one).",
    }


def _response(*parts):
    return Response(
        id="r1",
        model="m",
        message=Message(role="assistant", parts=parts),
        finish_reason="stop",
        usage=Usage(),
    )


# -------- construction --------


def test_adapter_defaults():
    a = DSMLAdapter()
    assert a.dialect == "v4"
    assert a.use_native_function_calling is True
    assert a.use_native_reasoning is True
    assert a.use_json_adapter_fallback is False
    assert a.strict_parse is False


def test_adapter_dialect_options():
    assert DSMLAdapter(dialect="v4.1").dialect == "v4.1"
    assert DSMLAdapter(dialect="v3.2").dialect == "v3.2"
    assert DSMLAdapter(dialect="ascii").dialect == "ascii"
    with pytest.raises(ValueError):
        DSMLAdapter(dialect="invalid")  # type: ignore[arg-type]


# -------- Predict & typed structured outputs --------


class _Entity(pydantic.BaseModel):
    name: str
    count: int


class _ExtractSig(dspy.Signature):
    """Extract entities and code."""
    text: str = dspy.InputField()
    plan: str = dspy.OutputField()
    code: str = dspy.OutputField()
    items: list[_Entity] = dspy.OutputField()
    confidence: float = dspy.OutputField()
    note: str | None = dspy.OutputField()


def test_predict_parses_mixed_dsml_types_and_verbatim_code():
    raw_code = 'import re\npat = r"\\d+"\nprint("<code>[[ ## answer ## ]]</code>")'
    completion = (
        "<think>Thinking through the regex.</think>\n"
        f'<{DSML_TOKEN}parameter name="plan" string="true">Extract regex</{DSML_TOKEN}parameter>\n'
        f'<{DSML_TOKEN}parameter name="code" string="true">\n{raw_code}\n</{DSML_TOKEN}parameter>\n'
        f'<{DSML_TOKEN}parameter name="items" string="false">[{{"name": "alpha", "count": 2}}]</{DSML_TOKEN}parameter>\n'
        f'<{DSML_TOKEN}parameter name="confidence" string="false">0.95</{DSML_TOKEN}parameter>\n'
        f'<{DSML_TOKEN}parameter name="note" string="false">null</{DSML_TOKEN}parameter>'
    )
    out = DSMLAdapter().parse(_ExtractSig, completion)
    assert out["plan"] == "Extract regex"
    assert out["code"] == raw_code
    assert out["items"] == [_Entity(name="alpha", count=2)]
    assert out["confidence"] == 0.95
    assert out["note"] is None


def test_predict_missing_field_raises_parse_error():
    class QA(dspy.Signature):
        question: str = dspy.InputField()
        answer: str = dspy.OutputField()

    with pytest.raises(AdapterParseError):
        DSMLAdapter().parse(QA, "Just plain prose without DSML tags.")


def test_predict_end_to_end_with_dummy_lm():
    lm = DummyLM([{"answer": "Tokyo"}])
    with dspy.context(lm=lm, adapter=DSMLAdapter()):
        pred = dspy.Predict("question -> answer")(question="Capital of Japan?")
    assert pred.answer == "Tokyo"


def test_predict_with_demos_and_history():
    class ChatSig(dspy.Signature):
        question: str = dspy.InputField()
        history: dspy.History = dspy.InputField()
        answer: str = dspy.OutputField()

    demo = {"question": "2+2?", "answer": "4"}
    history = dspy.History(messages=[{"question": "Hi", "answer": "Hello!"}])
    prompt = DSMLAdapter().format(ChatSig, [demo], {"question": "3+3?", "history": history})
    assert [m.role for m in prompt.messages] == ["user", "assistant", "user", "assistant", "user"]
    assert f'<{DSML_TOKEN}parameter name="answer" string="true">4</{DSML_TOKEN}parameter>' in prompt.messages[1].parts[0].text
    assert f'<{DSML_TOKEN}parameter name="answer" string="true">Hello!</{DSML_TOKEN}parameter>' in prompt.messages[3].parts[0].text


def test_format_finetune_data():
    class QA(dspy.Signature):
        question: str = dspy.InputField()
        answer: str = dspy.OutputField()

    ft = DSMLAdapter().format_finetune_data(QA, [], {"question": "2+2?"}, {"answer": "4"})
    assert ft["messages"][-1]["role"] == "assistant"
    assert f'<{DSML_TOKEN}parameter name="answer" string="true">4</{DSML_TOKEN}parameter>' in ft["messages"][-1]["content"]


# -------- ReAct & ToolCalls --------


def test_format_tool_signature_and_history_replay():
    calls = ToolCalls.from_dict_list([{"id": "c0", "name": "get_weather", "args": {"city": "Tokyo"}}])
    results = ToolCallResults.from_tool_calls_and_values(calls, ["sunny, 72F"], [False])
    history = dspy.History(messages=[{
        "question": "What's the weather in Tokyo?",
        "turn_budget": "Turn 1 of 20 (19 more after this one).",
        "next_thought": "Checking Tokyo.",
        "tool_calls": calls.model_copy(update={"tool_call_results": results}),
    }])
    inputs = {**_react_inputs(), "history": history, "turn_budget": "Turn 2 of 20 (18 more after this one)."}
    del inputs["question"]

    # Text-native mode replays assistant DSML + merged <tool_result> user turn.
    prompt = DSMLAdapter(use_native_function_calling=False).format(_react_signature(), [], inputs)
    assert [m.role for m in prompt.messages] == ["user", "assistant", "user"]
    assert "<tool_definitions>" in prompt.system

    assistant = prompt.messages[1].parts[0].text
    assert assistant.startswith("Checking Tokyo.\n\n")
    assert f"<{DSML_TOKEN}tool_calls>" in assistant
    assert f'<{DSML_TOKEN}invoke name="get_weather">' in assistant
    assert f'<{DSML_TOKEN}parameter name="city" string="true">Tokyo</{DSML_TOKEN}parameter>' in assistant

    last_user = prompt.messages[2].parts[0].text
    assert "<tool_result>sunny, 72F</tool_result>" in last_user
    assert "Turn 2 of 20" in last_user

    # Native mode replays native ToolCallPart + tool role result message.
    native_prompt = DSMLAdapter(use_native_function_calling=True).format(_react_signature(), [], inputs)
    assert [m.role for m in native_prompt.messages] == ["user", "assistant", "tool", "user"]


def test_react_completes_with_dsml_adapter_and_dummy_lm():
    lm = DummyLM([
        {
            "response": (
                "Checking Tokyo.\n\n"
                f"<{DSML_TOKEN}tool_calls>\n"
                f'<{DSML_TOKEN}invoke name="get_weather">\n'
                f'<{DSML_TOKEN}parameter name="city" string="true">Tokyo</{DSML_TOKEN}parameter>\n'
                f"</{DSML_TOKEN}invoke>\n"
                f"</{DSML_TOKEN}tool_calls>"
            )
        },
        {
            "response": (
                "Done.\n\n"
                f"<{DSML_TOKEN}tool_calls>\n"
                f'<{DSML_TOKEN}invoke name="submit">\n'
                f'<{DSML_TOKEN}parameter name="answer" string="true">72</{DSML_TOKEN}parameter>\n'
                f"</{DSML_TOKEN}invoke>\n"
                f"</{DSML_TOKEN}tool_calls>"
            )
        },
    ])
    # Exercises default native mode + automatic DSML leak recovery when the
    # server (DummyLM here) returns raw DSML in text instead of tool_calls.
    with dspy.context(lm=lm, adapter=DSMLAdapter()):
        pred = dspy.ReAct("question -> answer", tools=[get_weather])(question="Weather in Tokyo?")

    assert pred.termination_reason == "submit"
    assert pred.answer == "72"
    first = pred.history.messages[0]["tool_calls"]
    assert first.tool_calls[0].args == {"city": "Tokyo"}
    assert "sunny" in str(first.tool_call_results)


def test_react_text_native_mode():
    lm = DummyLM([
        {
            "response": (
                "Checking Tokyo.\n\n"
                f"<{DSML_TOKEN}tool_calls>\n"
                f'<{DSML_TOKEN}invoke name="get_weather">\n'
                f'<{DSML_TOKEN}parameter name="city" string="true">Tokyo</{DSML_TOKEN}parameter>\n'
                f"</{DSML_TOKEN}invoke>\n"
                f"</{DSML_TOKEN}tool_calls>"
            )
        },
        {
            "response": (
                "Done.\n\n"
                f"<{DSML_TOKEN}tool_calls>\n"
                f'<{DSML_TOKEN}invoke name="submit">\n'
                f'<{DSML_TOKEN}parameter name="answer" string="true">72</{DSML_TOKEN}parameter>\n'
                f"</{DSML_TOKEN}invoke>\n"
                f"</{DSML_TOKEN}tool_calls>"
            )
        },
    ])
    with dspy.context(lm=lm, adapter=DSMLAdapter(use_native_function_calling=False)):
        pred = dspy.ReAct("question -> answer", tools=[get_weather])(question="Weather in Tokyo?")
    assert pred.termination_reason == "submit"
    assert pred.answer == "72"


def test_postprocess_rescues_leaked_v41_dsml_in_native_mode():
    """Even in native tool-calling mode, leaked `<｜DSML｜ calls>` in content
    is automatically parsed into `dspy.ToolCalls`."""
    sig = _react_signature()
    processed = sig.delete("tool_calls").delete("tools").delete("next_thought")
    resp = _response(
        ThinkingPart("Need weather."),
        TextPart(
            f"<{DSML_TOKEN} calls>\n"
            f'<{DSML_TOKEN} invoke name="get_weather">\n'
            f'<{DSML_TOKEN} parameter name="city" string="true">Tokyo</{DSML_TOKEN} parameter>\n'
            f"</{DSML_TOKEN} invoke>\n"
            f"</{DSML_TOKEN} calls>"
        ),
    )
    vals = DSMLAdapter(use_native_function_calling=True)._call_postprocess(processed, sig, [resp])
    assert vals[0]["tool_calls"].tool_calls[0].name == "get_weather"
    assert vals[0]["tool_calls"].tool_calls[0].args == {"city": "Tokyo"}
    assert vals[0]["next_thought"] == Reasoning(content="Need weather.")


def test_react_accepts_v41_spaced_calls_even_when_prompted_v4():
    lm = DummyLM([
        {
            "response": (
                f"<{DSML_TOKEN} calls>\n"
                f'<{DSML_TOKEN} invoke name="get_weather">\n'
                f'<{DSML_TOKEN} parameter name="city" string="true">Paris</{DSML_TOKEN} parameter>\n'
                f"</{DSML_TOKEN} invoke>\n"
                f"</{DSML_TOKEN} calls>"
            )
        },
        {
            "response": (
                f"<{DSML_TOKEN} calls>\n"
                f'<{DSML_TOKEN} invoke name="submit">\n'
                f'<{DSML_TOKEN} parameter name="answer" string="true">sunny</{DSML_TOKEN} parameter>\n'
                f"</{DSML_TOKEN} invoke>\n"
                f"</{DSML_TOKEN} calls>"
            )
        },
    ])
    with dspy.context(lm=lm, adapter=DSMLAdapter(dialect="v4")):
        pred = dspy.ReAct("question -> answer", tools=[get_weather])(question="Weather in Paris?")
    assert pred.answer == "sunny"


def test_react_forces_submit_with_only_submit_tool():
    lm = DummyLM([
        {"response": "It is sunny."},
        {
            "response": (
                f"<{DSML_TOKEN}tool_calls>\n"
                f'<{DSML_TOKEN}invoke name="submit">\n'
                f'<{DSML_TOKEN}parameter name="answer" string="true">sunny</{DSML_TOKEN}parameter>\n'
                f"</{DSML_TOKEN}invoke>\n"
                f"</{DSML_TOKEN}tool_calls>"
            )
        },
    ])
    with dspy.context(lm=lm, adapter=DSMLAdapter(use_native_function_calling=False)):
        pred = dspy.ReAct("question -> answer", tools=[get_weather])(question="Weather?")

    assert pred.termination_reason == "forced_submit"
    assert pred.answer == "sunny"
    forced_system = lm.history[1]["messages"][0]["content"]
    assert '"name": "submit"' in forced_system
    assert '"name": "get_weather"' not in forced_system
    assert "MUST call `submit`" in forced_system


def test_strict_parse_raises_on_missing_tool_call():
    with pytest.raises(AdapterParseError):
        DSMLAdapter(strict_parse=True).parse(_react_signature(), "No call here.")


def test_react_async_path():
    def add(a: int, b: int) -> int:
        """Add two ints."""
        return a + b

    lm = DummyLM([
        {
            "response": (
                f"<{DSML_TOKEN}tool_calls>\n"
                f'<{DSML_TOKEN}invoke name="add">\n'
                f'<{DSML_TOKEN}parameter name="a" string="false">2</{DSML_TOKEN}parameter>\n'
                f'<{DSML_TOKEN}parameter name="b" string="false">3</{DSML_TOKEN}parameter>\n'
                f"</{DSML_TOKEN}invoke>\n"
                f"</{DSML_TOKEN}tool_calls>"
            )
        },
        {
            "response": (
                f"<{DSML_TOKEN}tool_calls>\n"
                f'<{DSML_TOKEN}invoke name="submit">\n'
                f'<{DSML_TOKEN}parameter name="answer" string="true">5</{DSML_TOKEN}parameter>\n'
                f"</{DSML_TOKEN}invoke>\n"
                f"</{DSML_TOKEN}tool_calls>"
            )
        },
    ])

    async def run():
        with dspy.context(lm=lm, adapter=DSMLAdapter()):
            return await dspy.ReAct("question -> answer", tools=[add]).acall(question="2+3?")

    pred = asyncio.run(run())
    assert pred.answer == "5"
    assert pred.history.messages[0]["tool_calls"].tool_calls[0].args == {"a": 2, "b": 3}


def test_schema_aware_decoding_preserves_string_digits():
    def lookup(code: str, limit: int) -> str:
        """Look up."""
        return ""

    tok = _ACTIVE_TOOLS.set({"lookup": Tool(lookup)})
    try:
        out = DSMLAdapter().parse(
            _react_signature(),
            f"<{DSML_TOKEN}tool_calls>\n"
            f'<{DSML_TOKEN}invoke name="lookup">\n'
            f'<{DSML_TOKEN}parameter name="code" string="true">007</{DSML_TOKEN}parameter>\n'
            f'<{DSML_TOKEN}parameter name="limit" string="false">5</{DSML_TOKEN}parameter>\n'
            f"</{DSML_TOKEN}invoke>\n"
            f"</{DSML_TOKEN}tool_calls>",
        )
    finally:
        _ACTIVE_TOOLS.reset(tok)
    assert out["tool_calls"].tool_calls[0].args == {"code": "007", "limit": 5}


# -------- RLM trajectory replay & execution --------


def test_rlm_repl_history_replays_as_dsml_and_merged_tool_results():
    rlm = dspy.RLM("context, query -> answer", max_iters=5, interpreter_factory=dspy.LocalInterpreter)
    action_sig = rlm.generate_action.signature
    # Simulate _call_preprocess renaming reasoning -> plan (non-native reasoning LM)
    plan_sig = dspy.Signature(
        {("plan" if k == "reasoning" else k): v for k, v in action_sig.fields.items()},
        action_sig.instructions,
    )
    entry = REPLEntry(reasoning="Inspect length", code="print(len(context))", output="42000")
    ev = build_repl_event(
        {"variables_info": "Variable: `context`", "iteration": "1/5"},
        entry,
    )
    history = dspy.History(messages=[ev])
    prompt = DSMLAdapter().format(
        plan_sig,
        [],
        {"history": history, "variables_info": "Variable: `context`", "iteration": "2/5"},
    )
    assert [m.role for m in prompt.messages] == ["user", "assistant", "user"]
    assert f'<{DSML_TOKEN}parameter name="code" string="true">print(len(context))</{DSML_TOKEN}parameter>' in prompt.messages[1].parts[0].text
    assert "<tool_result>\n42000\n</tool_result>" in prompt.messages[2].parts[0].text
    assert "<iteration>\n2/5\n</iteration>" in prompt.messages[2].parts[0].text


def test_rlm_end_to_end_with_local_interpreter_and_dummy_lm():
    lm = DummyLM([
        {
            "plan": "Inspect context",
            "code": (
                "import re\n"
                "m = re.search(r'SECRET=(\\d+)', context)\n"
                "print(m.group(1))"
            ),
        },
        {
            "plan": "Submit the secret",
            "code": "SUBMIT(answer='98765')",
        },
    ])
    with dspy.context(lm=lm, adapter=DSMLAdapter()):
        rlm = dspy.RLM("context, query -> answer", max_iters=4, interpreter_factory=dspy.LocalInterpreter)
        pred = rlm(context="noise " * 500 + "SECRET=98765" + " noise" * 500, query="What is SECRET?")
    assert pred.answer == "98765"


# -------- reasoning rescue --------


class _SimpleSig(dspy.Signature):
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


def test_postprocess_rescues_fields_from_thinking_when_text_empty():
    resp = _response(
        ThinkingPart(
            f'Let me think.\n<{DSML_TOKEN}parameter name="answer" string="true">Paris</{DSML_TOKEN}parameter>'
        )
    )
    vals = DSMLAdapter()._call_postprocess(_SimpleSig, _SimpleSig, [resp])
    assert vals[0]["answer"] == "Paris"


def test_postprocess_rescues_tool_call_from_thinking():
    sig = _react_signature()
    resp = _response(
        ThinkingPart(
            f'<{DSML_TOKEN}tool_calls><{DSML_TOKEN}invoke name="get_weather">'
            f'<{DSML_TOKEN}parameter name="city" string="true">Rome</{DSML_TOKEN}parameter>'
            f"</{DSML_TOKEN}invoke></{DSML_TOKEN}tool_calls>"
        ),
        TextPart("Checking Rome."),
    )
    vals = DSMLAdapter()._call_postprocess(sig, sig, [resp])
    assert vals[0]["tool_calls"].tool_calls[0].args == {"city": "Rome"}


def test_postprocess_does_not_rescue_incomplete_deliberation():
    resp = _response(ThinkingPart("Wait, I should probably output answer soon..."))
    with pytest.raises(AdapterParseError):
        DSMLAdapter()._call_postprocess(_SimpleSig, _SimpleSig, [resp])


def test_native_reasoning_strips_reasoning_field_and_reads_thinking():
    """With use_native_reasoning=True (default), ChainOfThought drops the
    textual `reasoning` field even when lm.supports_reasoning is False, and
    populates it from ThinkingPart."""
    cot_sig = dspy.ChainOfThought("question -> answer").predict.signature
    lm = DummyLM([{"answer": "42"}])
    adapter = DSMLAdapter(use_native_reasoning=True)
    processed = adapter._call_preprocess(lm, {}, cot_sig, {"question": "6*7?"})
    assert "reasoning" not in processed.output_fields
    assert "answer" in processed.output_fields

    # Respects explicit opt-out via thinking={"type": "disabled"} or use_native_reasoning=False
    # (DSPy renames surviving default Reasoning fields to their fallback wire name `plan`).
    processed_disabled = adapter._call_preprocess(
        lm, {"extra_body": {"thinking": {"type": "disabled"}}}, cot_sig, {"question": "6*7?"}
    )
    assert "plan" in processed_disabled.output_fields

    processed_off = DSMLAdapter(use_native_reasoning=False)._call_preprocess(lm, {}, cot_sig, {"question": "6*7?"})
    assert "plan" in processed_off.output_fields

    # Postprocess populates Reasoning from ThinkingPart
    resp = _response(
        ThinkingPart("6 times 7 equals 42."),
        TextPart(f'<{DSML_TOKEN}parameter name="answer" string="true">42</{DSML_TOKEN}parameter>'),
    )
    vals = adapter._call_postprocess(processed, cot_sig, [resp])
    assert vals[0]["answer"] == "42"
    assert vals[0]["reasoning"] == Reasoning(content="6 times 7 equals 42.")


def test_native_react_demos_preserved_as_tool_call_parts():
    """ReAct few-shot demos (e.g. from BootstrapFewShot / GEPA) must survive
    format() in native tool-calling mode as native ToolCallPart + tool_result turns."""
    sig = _react_signature()
    lm = DummyLM([{"response": ""}])
    adapter = DSMLAdapter(use_native_function_calling=True)
    inputs = _react_inputs("Weather in Paris?")
    processed = adapter._call_preprocess(lm, {}, sig, inputs)

    demo_calls = ToolCalls.from_dict_list([{"id": "d0", "name": "get_weather", "args": {"city": "Tokyo"}}])
    demo_results = ToolCallResults.from_tool_calls_and_values(demo_calls, ["sunny, 72F"], [False])
    demo = {
        "question": "Weather in Tokyo?",
        "turn_budget": "Turn 1 of 20 (19 more after this one).",
        "next_thought": "Check Tokyo weather.",
        "tool_calls": demo_calls.model_copy(update={"tool_call_results": demo_results}),
    }
    prompt = adapter.format(processed, [demo], inputs)
    assert [m.role for m in prompt.messages] == ["user", "assistant", "tool", "user"]
    assert prompt.messages[1].parts[0].text == "Check Tokyo weather."
    assert prompt.messages[1].parts[1].name == "get_weather"
    assert prompt.messages[1].parts[1].input == {"city": "Tokyo"}
    assert prompt.messages[2].role == "tool"


def test_postprocess_reads_responses_api_reasoning_text():
    resp = dataclasses.replace(
        _response(ThinkingPart("")),
        provider_data={
            "output": [
                {
                    "type": "reasoning",
                    "summary": [],
                    "content": [
                        {
                            "type": "reasoning_text",
                            "text": f'<{DSML_TOKEN}parameter name="answer" string="true">Berlin</{DSML_TOKEN}parameter>',
                        }
                    ],
                }
            ]
        },
    )
    vals = DSMLAdapter()._call_postprocess(_SimpleSig, _SimpleSig, [resp])
    assert vals[0]["answer"] == "Berlin"
