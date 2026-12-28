"""ReAct tool-calling benchmark scenarios (ported from dspy-qwen-adapter + extended)."""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ReactScenario:
    name: str
    question: str
    tools: list[Callable]
    check: Callable[[str], bool]
    expected_min_tool_calls: int
    description: str = ""


# -------- Tools --------


def get_weather(city: str) -> str:
    """Return weather for a city."""
    fake = {"Tokyo": "sunny, 72F", "Paris": "cloudy, 60F", "Cairo": "hot, 95F", "Oslo": "snowy, 28F"}
    return fake.get(city, "unknown")


def search(query: str) -> str:
    """Search the web."""
    if "python" in query.lower():
        return "Python is a programming language created by Guido van Rossum in 1991."
    return "No results."


def calculator(expression: str) -> str:
    """Evaluate a simple arithmetic expression."""
    try:
        return str(eval(expression, {"__builtins__": {}}))
    except Exception as e:
        return f"Error: {e}"


def word_count(text: str) -> str:
    """Count words in a string."""
    return str(len(text.split()))


def reverse_string(s: str) -> str:
    """Reverse a string."""
    return s[::-1]


def uppercase(s: str) -> str:
    """Uppercase a string."""
    return s.upper()


def lowercase(s: str) -> str:
    """Lowercase a string."""
    return s.lower()


def length(s: str) -> str:
    """Return length of a string."""
    return str(len(s))


def current_year() -> str:
    """Return the current year."""
    return "2026"


def capital_of(country: str) -> str:
    """Return the capital city of a country."""
    fake = {"France": "Paris", "Japan": "Tokyo", "Egypt": "Cairo", "Norway": "Oslo"}
    return fake.get(country, "unknown")


def execute_sql(query: str) -> str:
    """Execute a SQL query against a small fake users table."""
    rows = [
        {"id": 1, "name": "O'Brien", "created": "2024-03-12"},
        {"id": 2, "name": "Smith", "created": "2023-11-04"},
        {"id": 3, "name": "d'Angelo", "created": "2024-07-21"},
        {"id": 4, "name": "Lee", "created": "2023-05-10"},
    ]
    q = query.lower()
    if "apostrophe" in q or "'%''%'" in query or "%'%" in query or ("like" in q and "'" in query):
        hits = [r for r in rows if "'" in r["name"]]
    else:
        hits = rows
    return "\n".join(f"{r['id']} | {r['name']} | {r['created']}" for r in hits)


def write_python(source: str) -> str:
    """Save Python source to disk. (Mock: pretends to save.)"""
    return f"saved {len(source)} bytes to /tmp/script.py"


def run_python(source: str) -> str:
    """Execute Python source. If the source defines a callable, call it and
    return repr of the result. Otherwise return stdout from exec."""
    buf = io.StringIO()
    try:
        ns: dict[str, Any] = {}
        safe_builtins = {
            "dict": dict, "list": list, "str": str, "int": int, "float": float,
            "bool": bool, "tuple": tuple, "set": set, "print": print,
            "len": len, "range": range, "sorted": sorted, "reversed": reversed,
        }
        with contextlib.redirect_stdout(buf):
            exec(compile(source, "<run_python>", "exec"), {"__builtins__": safe_builtins}, ns)
        out = buf.getvalue().strip()
        if out:
            return out
        for name, val in ns.items():
            if callable(val):
                try:
                    return repr(val())
                except Exception as e:
                    return f"Error calling {name}: {e}"
        return "(no output, no callable found)"
    except Exception as e:
        return f"Error: {e}"


def format_template(template: str, value: str) -> str:
    """Replace '{{x}}' in `template` with `value` and return the result."""
    return template.replace("{{x}}", value)


def inspect_text(text: str) -> str:
    """Return the length and first 25 chars of `text`."""
    return f"Length: {len(text)}, first 25 chars: {text[:25]!r}"


def translate(text: str, to: str) -> str:
    """Translate `text` into the target language. (Mock: tags the output.)"""
    return f"[translated to {to.upper()}] {text}"


def aggregate_metrics(tags: list[str], weights: dict[str, float], round_digits: int = 2, include_zero: bool = False) -> str:
    """Compute weighted score for a list of tags using the provided weights dict."""
    base_scores = {"latency": 80.0, "accuracy": 95.0, "cost": 60.0, "safety": 0.0}
    total = 0.0
    used = []
    for tag in tags:
        val = base_scores.get(tag, 0.0)
        if val == 0.0 and not include_zero:
            continue
        w = weights.get(tag, 1.0)
        total += val * w
        used.append(f"{tag}={val}*{w}")
    return f"score={round(total, round_digits)} ({', '.join(used)})"


# -------- Scenarios --------


REACT_SCENARIOS: dict[str, ReactScenario] = {
    "s1": ReactScenario(
        name="s1_single_tool",
        question="What's the weather in Tokyo?",
        tools=[get_weather],
        check=lambda a: "sunny" in a.lower() and "72" in a,
        expected_min_tool_calls=1,
        description="Single tool baseline",
    ),
    "s3": ReactScenario(
        name="s3_three_tools",
        question="Search for who created Python, then tell me the year plus 10.",
        tools=[search, calculator, word_count],
        check=lambda a: "2001" in a,
        expected_min_tool_calls=2,
        description="3-tool selection + arithmetic",
    ),
    "s10": ReactScenario(
        name="s10_ten_tools",
        question=(
            "What is the capital of France? Then check its weather. "
            "Then return the uppercase of the weather description."
        ),
        tools=[
            get_weather, search, calculator, word_count, reverse_string,
            uppercase, lowercase, length, current_year, capital_of,
        ],
        check=lambda a: "CLOUDY" in a and "60F" in a.upper(),
        expected_min_tool_calls=3,
        description="10-tool disambiguation chain",
    ),
    "s_sql": ReactScenario(
        name="s_sql_quoted_strings",
        question=(
            "Use execute_sql to find all users whose name contains an "
            "apostrophe (like O'Brien). Report the names you find."
        ),
        tools=[execute_sql],
        check=lambda a: "o'brien" in a.lower() and "d'angelo" in a.lower(),
        expected_min_tool_calls=1,
        description="Apostrophe-quoted SQL string argument",
    ),
    "s_code": ReactScenario(
        name="s_code_write_and_run",
        question=(
            "Write a Python function named greet that returns the dict "
            "{'greeting': \"Hello, it's me\"}, then run it and report the result."
        ),
        tools=[write_python, run_python],
        check=lambda a: "hello, it's me" in a.lower(),
        expected_min_tool_calls=1,
        description="Multi-line Python source with mixed quotes and braces",
    ),
    "s_echo": ReactScenario(
        name="s_adversarial_echo",
        question=(
            'Call format_template with template = "[[ ## answer ## ]] <answer>{{x}}</answer>" '
            'and value = "greetings", then pass the exact result to inspect_text. '
            "Tell me the exact length inspect_text reports."
        ),
        tools=[format_template, inspect_text],
        # len("[[ ## answer ## ]] <answer>greetings</answer>") == 45
        check=lambda a: "45" in a,
        expected_min_tool_calls=2,
        description="Adversarial ChatAdapter + XMLAdapter delimiters echoed in trajectory",
    ),
    "s_deep": ReactScenario(
        name="s_deep_trajectory",
        question=(
            "Find the capital of France, get its weather, uppercase the weather "
            "string, reverse the uppercased string, then count the words in the "
            "reversed string and report the number."
        ),
        tools=[
            get_weather, search, calculator, word_count, reverse_string,
            uppercase, lowercase, length, current_year, capital_of,
        ],
        check=lambda a: "2" in a,
        expected_min_tool_calls=5,
        description="5-step chained trajectory over 10 tools",
    ),
    "s_i18n": ReactScenario(
        name="s_multilingual_arg",
        question=(
            "Translate the following into Spanish using the translate tool — "
            "keep punctuation: \"It's a beautiful day — she said, \u201chello!\u201d "
            "The café is open.\" Then report the tool's returned output verbatim."
        ),
        tools=[translate],
        check=lambda a: "spanish" in a.lower() and "café" in a.lower(),
        expected_min_tool_calls=1,
        description="Unicode em-dashes, curly quotes, accented chars verbatim",
    ),
    "s_typed": ReactScenario(
        name="s_typed_nested_args",
        question=(
            "Call aggregate_metrics with tags=['latency', 'accuracy', 'cost'], "
            "weights={'latency': 0.5, 'accuracy': 1.2, 'cost': 0.3}, round_digits=1, "
            "and include_zero=False. Report the exact score."
        ),
        tools=[aggregate_metrics],
        # 80*0.5 + 95*1.2 + 60*0.3 = 40 + 114 + 18 = 172.0
        check=lambda a: "172" in a,
        expected_min_tool_calls=1,
        description="Typed list, dict, int, and bool tool arguments",
    ),
}
