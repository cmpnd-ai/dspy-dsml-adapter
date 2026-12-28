"""Unit tests for DSML prompt generation across dialects."""

import dspy
import pytest
from dspy.adapters.types.tool import Tool

from dspy_dsml_adapter.parsing import DSML_TOKEN, extract_dsml_params, split_thought_and_calls
from dspy_dsml_adapter.prompts import (
    build_field_output_reminder,
    build_field_structure,
    build_tool_system_prompt,
    get_dialect_tags,
)


def _weather_tool() -> Tool:
    def get_weather(city: str, days: int = 1) -> str:
        """Get weather forecast for a city."""
        return ""

    return Tool(get_weather)


def test_dialect_tags_lookup():
    v4 = get_dialect_tags("v4")
    assert v4.open_calls() == f"<{DSML_TOKEN}tool_calls>"
    assert v4.open_invoke("f") == f'<{DSML_TOKEN}invoke name="f">'

    v41 = get_dialect_tags("v4.1")
    assert v41.open_calls() == f"<{DSML_TOKEN} calls>"
    assert v41.open_invoke("f") == f'<{DSML_TOKEN} invoke name="f">'

    v32 = get_dialect_tags("v3.2")
    assert v32.open_calls() == f"<{DSML_TOKEN}function_calls>"

    ascii_t = get_dialect_tags("ascii")
    assert ascii_t.open_calls() == "<|DSML| calls>"
    assert ascii_t.open_invoke("f") == '<|DSML| invoke name="f">'

    with pytest.raises(ValueError):
        get_dialect_tags("unknown")  # type: ignore[arg-type]


@pytest.mark.parametrize("dialect", ["v4", "v4.1", "v3.2", "ascii"])
def test_tool_system_prompt_exemplar_round_trips(dialect):
    tags = get_dialect_tags(dialect)
    prompt = build_tool_system_prompt("Answer the question.", [_weather_tool()], tags)
    assert "<tool_definitions>" in prompt
    assert "## Tools" not in prompt
    assert '"name": "get_weather"' in prompt
    # The concrete example in the prompt must parse back cleanly.
    _, calls = split_thought_and_calls(prompt)
    # First invoke is the $TOOL_NAME template, second is the concrete get_weather example.
    concrete = [c for c in calls if c[0] == "get_weather"]
    assert len(concrete) == 1
    names = {p.name: (p.raw_value, p.is_string) for p in concrete[0][1]}
    assert names == {"city": ("Tokyo", True), "days": ("3", False)}


def test_tool_prompt_submit_and_required_tool():
    def submit(answer: str) -> str:
        """Submit the final outputs."""
        return answer

    tags = get_dialect_tags("v4")
    without = build_tool_system_prompt("Task", [_weather_tool()], tags)
    with_submit = build_tool_system_prompt("Task", [_weather_tool(), Tool(submit)], tags, required_tool="submit")
    assert "`submit`" not in without
    assert "`submit`" in with_submit
    assert "MUST call `submit`" in with_submit


def test_field_structure_and_reminder_distinguish_string_and_non_string():
    class Sig(dspy.Signature):
        """Extract info."""
        text: str = dspy.InputField()
        summary: str = dspy.OutputField()
        count: int = dspy.OutputField()
        tags: list[str] = dspy.OutputField()

    tags = get_dialect_tags("v4")
    structure = build_field_structure(Sig, tags)
    params = extract_dsml_params(structure)
    by_name = {p.name: p.is_string for p in params}
    assert by_name == {"summary": True, "count": False, "tags": False}

    reminder = build_field_output_reminder(Sig, tags)
    assert 'name="summary" string="true"' in reminder
    assert 'name="count" string="false"' in reminder
    assert 'name="tags" string="false"' in reminder
