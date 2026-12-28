"""Offline tests verifying DSPy optimizer compatibility (BootstrapFewShot, Evaluate, save/load, threads)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import dspy
from dspy.adapters.types.tool import ToolCalls
from dspy.lm15 import ToolCallPart
from dspy.utils.dummies import DummyLM

from dspy_dsml_adapter import DSMLAdapter
from dspy_dsml_adapter.parsing import DSML_TOKEN


def _weather(city: str) -> str:
    """Return weather for a city."""
    return {"Tokyo": "sunny, 72F", "Paris": "cloudy, 60F"}.get(city, "unknown")


def test_bootstrap_few_shot_predict_and_save_load(tmp_path):
    trainset = [
        dspy.Example(question="2+2?", answer="4").with_inputs("question"),
        dspy.Example(question="3+3?", answer="6").with_inputs("question"),
    ]
    lm = DummyLM([{"answer": "4"}, {"answer": "6"}, {"answer": "10"}])

    def metric(ex, pred, trace=None):
        return pred.answer.strip() == ex.answer.strip()

    with dspy.context(lm=lm, adapter=DSMLAdapter()):
        student = dspy.Predict("question -> answer")
        compiled = dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=2).compile(
            student, trainset=trainset
        )
        assert len(compiled.demos) == 2

        save_path = tmp_path / "compiled.json"
        compiled.save(save_path)
        reloaded = dspy.Predict("question -> answer")
        reloaded.load(save_path)
        assert len(reloaded.demos) == 2

        pred = reloaded(question="5+5?")
        assert pred.answer == "10"
        # Demos should be formatted in DSML inside the prompt messages
        sent = lm.history[-1]["messages"]
        assistant_msgs = [m["content"] for m in sent if m["role"] == "assistant"]
        assert len(assistant_msgs) == 2
        assert all(f'<{DSML_TOKEN}parameter name="answer" string="true">' in m for m in assistant_msgs)


def test_bootstrap_few_shot_chain_of_thought_native_reasoning():
    trainset = [
        dspy.Example(question="Capital of Japan?", answer="Tokyo").with_inputs("question"),
    ]
    lm = DummyLM([{"answer": "Tokyo"}, {"answer": "Paris"}])

    with dspy.context(lm=lm, adapter=DSMLAdapter(use_native_reasoning=True)):
        compiled = dspy.BootstrapFewShot(
            metric=lambda ex, pred, trace=None: ex.answer.lower() in pred.answer.lower(),
            max_bootstrapped_demos=1,
        ).compile(dspy.ChainOfThought("question -> answer"), trainset=trainset)
        assert len(compiled.predict.demos) == 1
        pred = compiled(question="Capital of France?")
        assert pred.answer == "Paris"


def test_bootstrap_few_shot_react_demos_pair_tool_results_and_strip_history():
    """Bootstrapped ReAct demos have `tool_calls` with `tool_call_results=None`
    and a `history` input field. In native mode, every assistant ToolCallPart
    must be followed by a matching tool message and `<history>` must not leak."""
    react = dspy.ReAct("question -> answer", tools=[_weather])
    sig = react.react.signature
    adapter = DSMLAdapter(use_native_function_calling=True)
    lm = DummyLM([{"response": ""}])
    inputs = {
        "question": "Weather in Paris?",
        "history": dspy.History(messages=[]),
        "tools": list(react.tools.values()),
        "turn_budget": "Turn 1 of 10 (9 more after this one).",
    }
    processed = adapter._call_preprocess(lm, {}, sig, inputs)

    # Exact shape recorded by BootstrapFewShot on `react.react`:
    # has `history` (non-empty) and `tool_calls` with `tool_call_results=None`.
    bootstrapped_demo = {
        "question": "Weather in Tokyo?",
        "history": dspy.History(messages=[{"question": "prior"}]),
        "tools": list(react.tools.values()),
        "turn_budget": "Turn 1 of 10 (9 more after this one).",
        "next_thought": "Check Tokyo.",
        "tool_calls": ToolCalls.from_dict_list([{"name": "_weather", "args": {"city": "Tokyo"}}]),
    }

    prompt = adapter.format(processed, [bootstrapped_demo], inputs)
    roles = [m.role for m in prompt.messages]
    assert roles == ["user", "assistant", "tool", "user"]

    # Demo user turn must NOT leak `<history>`
    demo_user = prompt.messages[0].parts[0].text
    assert "<history>" not in demo_user
    assert "Weather in Tokyo?" in demo_user

    # Assistant ToolCallPart ID must match following tool_result call_id
    tc_parts = [p for p in prompt.messages[1].parts if isinstance(p, ToolCallPart)]
    assert len(tc_parts) == 1
    tool_parts = prompt.messages[2].parts
    assert len(tool_parts) == 1
    assert tool_parts[0].id == tc_parts[0].id
    assert tool_parts[0].name == "_weather"


def test_bootstrap_few_shot_react_end_to_end():
    trainset = [dspy.Example(question="Weather in Tokyo?", answer="sunny").with_inputs("question")]
    lm = DummyLM([
        # Bootstrap train run (2 turns)
        {
            "response": (
                f"<{DSML_TOKEN}tool_calls>"
                f'<{DSML_TOKEN}invoke name="_weather">'
                f'<{DSML_TOKEN}parameter name="city" string="true">Tokyo</{DSML_TOKEN}parameter>'
                f"</{DSML_TOKEN}invoke></{DSML_TOKEN}tool_calls>"
            )
        },
        {
            "response": (
                f"<{DSML_TOKEN}tool_calls>"
                f'<{DSML_TOKEN}invoke name="submit">'
                f'<{DSML_TOKEN}parameter name="answer" string="true">sunny, 72F</{DSML_TOKEN}parameter>'
                f"</{DSML_TOKEN}invoke></{DSML_TOKEN}tool_calls>"
            )
        },
        # Eval run with compiled demos (2 turns)
        {
            "response": (
                f"<{DSML_TOKEN}tool_calls>"
                f'<{DSML_TOKEN}invoke name="_weather">'
                f'<{DSML_TOKEN}parameter name="city" string="true">Paris</{DSML_TOKEN}parameter>'
                f"</{DSML_TOKEN}invoke></{DSML_TOKEN}tool_calls>"
            )
        },
        {
            "response": (
                f"<{DSML_TOKEN}tool_calls>"
                f'<{DSML_TOKEN}invoke name="submit">'
                f'<{DSML_TOKEN}parameter name="answer" string="true">cloudy, 60F</{DSML_TOKEN}parameter>'
                f"</{DSML_TOKEN}invoke></{DSML_TOKEN}tool_calls>"
            )
        },
    ])

    with dspy.context(lm=lm, adapter=DSMLAdapter()):
        student = dspy.ReAct("question -> answer", tools=[_weather], max_iters=4)
        compiled = dspy.BootstrapFewShot(
            metric=lambda ex, pred, trace=None: ex.answer in pred.answer.lower(),
            max_bootstrapped_demos=2,
        ).compile(student, trainset=trainset)
        assert len(compiled.react.demos) >= 1
        pred = compiled(question="Weather in Paris?")
        assert "cloudy" in pred.answer.lower()


def test_contextvar_isolation_under_parallel_threads():
    """Parallel evaluation (as in dspy.Evaluate / GEPA / MIPROv2) must keep
    per-call tool schemas isolated across threads."""

    def make_tool(n: int):
        def fn(val: int) -> int:
            return val + n
        fn.__name__ = f"add_{n}"
        return fn

    adapter = DSMLAdapter(use_native_function_calling=False)

    def run_worker(n: int) -> int:
        tool = make_tool(n)
        lm = DummyLM([
            {
                "response": (
                    f"<{DSML_TOKEN}tool_calls>"
                    f'<{DSML_TOKEN}invoke name="add_{n}">'
                    f'<{DSML_TOKEN}parameter name="val" string="false">10</{DSML_TOKEN}parameter>'
                    f"</{DSML_TOKEN}invoke></{DSML_TOKEN}tool_calls>"
                )
            },
            {
                "response": (
                    f"<{DSML_TOKEN}tool_calls>"
                    f'<{DSML_TOKEN}invoke name="submit">'
                    f'<{DSML_TOKEN}parameter name="answer" string="true">{10 + n}</{DSML_TOKEN}parameter>'
                    f"</{DSML_TOKEN}invoke></{DSML_TOKEN}tool_calls>"
                )
            },
        ])
        with dspy.context(lm=lm, adapter=adapter):
            pred = dspy.ReAct("question -> answer", tools=[tool], max_iters=3)(question=f"add {n}")
        return int(pred.answer)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_worker, range(1, 9)))
    assert results == [10 + n for n in range(1, 9)]
