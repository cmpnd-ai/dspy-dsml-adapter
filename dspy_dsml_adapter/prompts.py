"""Prompt formatting helpers for DeepSeek Markup Language (DSML)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Literal

from dspy.adapters.types.tool import Tool
from dspy.adapters.utils import (
    get_annotation_name,
    get_field_description_string,
    serialize_for_json,
    translate_field_type,
)
from dspy.signatures.signature import Signature

from dspy_dsml_adapter.parsing import DSML_TOKEN, is_string_like_annotation

DSMLDialect = Literal["v4", "v4.1", "v3.2", "ascii"]
ASCII_DSML_TOKEN = "|DSML|"


@dataclass(frozen=True)
class DialectTags:
    """Tag names and delimiter token for one DeepSeek DSML dialect."""

    calls_block: str
    invoke_tag: str
    param_tag: str
    token: str = DSML_TOKEN

    def open_calls(self) -> str:
        return f"<{self.token}{self.calls_block}>"

    def close_calls(self) -> str:
        return f"</{self.token}{self.calls_block}>"

    def open_invoke(self, name: str) -> str:
        return f'<{self.token}{self.invoke_tag} name="{name}">'

    def close_invoke(self) -> str:
        return f"</{self.token}{self.invoke_tag}>"

    def render_param(self, name: str, value: str, is_string: bool, multiline: bool = False) -> str:
        flag = "true" if is_string else "false"
        if multiline:
            return (
                f'<{self.token}{self.param_tag} name="{name}" string="{flag}">\n'
                f"{value}\n"
                f"</{self.token}{self.param_tag}>"
            )
        return (
            f'<{self.token}{self.param_tag} name="{name}" string="{flag}">'
            f"{value}"
            f"</{self.token}{self.param_tag}>"
        )


DIALECT_TAGS: dict[DSMLDialect, DialectTags] = {
    # DeepSeek-V4 unspaced DSML (default: passes cleanly through V4.1 gateways
    # whose server-side `dsml_v41` parser intercepts spaced `<｜DSML｜ calls>`).
    "v4": DialectTags(calls_block="tool_calls", invoke_tag="invoke", param_tag="parameter"),
    # DeepSeek-V4.1 spaced DSML (for raw / unparsed endpoints).
    "v4.1": DialectTags(calls_block=" calls", invoke_tag=" invoke", param_tag=" parameter"),
    # DeepSeek-V3.2 DSML.
    "v3.2": DialectTags(calls_block="function_calls", invoke_tag="invoke", param_tag="parameter"),
    # ASCII-pipe DSML (immune to both V4 and V4.1 server-side full-width DSML parsers).
    "ascii": DialectTags(calls_block=" calls", invoke_tag=" invoke", param_tag=" parameter", token=ASCII_DSML_TOKEN),
}


def get_dialect_tags(dialect: DSMLDialect) -> DialectTags:
    if dialect not in DIALECT_TAGS:
        raise ValueError(f"Unknown DSML dialect {dialect!r}; expected one of {list(DIALECT_TAGS)}")
    return DIALECT_TAGS[dialect]


def _to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(serialize_for_json(value), ensure_ascii=False, default=str)


def tool_to_deepseek_schema(tool: Tool) -> dict[str, Any]:
    """Convert a `dspy.Tool` into DeepSeek's native JSON tool schema object."""
    fn = tool.as_function_tool()
    return {
        "name": fn.name,
        "description": fn.description or "",
        "parameters": fn.parameters,
    }


def render_dsml_tool_call(name: str, args: dict[str, Any], tags: DialectTags) -> str:
    """Render one tool invocation in DSML."""
    param_lines: list[str] = []
    for key, val in args.items():
        if isinstance(val, str):
            param_lines.append(tags.render_param(key, val, is_string=True))
        else:
            param_lines.append(tags.render_param(key, _to_json(val), is_string=False))
    if param_lines:
        body = "\n".join(param_lines)
        return f"{tags.open_invoke(name)}\n{body}\n{tags.close_invoke()}"
    return f"{tags.open_invoke(name)}\n{tags.close_invoke()}"


def render_dsml_tool_calls_block(calls: list[tuple[str, dict[str, Any]]], tags: DialectTags) -> str:
    """Render one or more tool invocations inside a DSML calls container."""
    rendered = "\n".join(render_dsml_tool_call(name, args, tags) for name, args in calls)
    return f"{tags.open_calls()}\n{rendered}\n{tags.close_calls()}"


def build_tool_system_prompt(
    task_description: str,
    tools: Iterable[Tool],
    tags: DialectTags,
    required_tool: str | None = None,
) -> str:
    """Build a text-native DSML system prompt for tool-calling signatures
    (used when `use_native_function_calling=False`).

    Avoids DeepSeek-V4.1's exact native chat-template headings (`## Tools` /
    `### Available Tool Schemas`) so V4.1 models do not reflexively emit spaced
    `<｜DSML｜ calls>` tokens that gateway parsers intercept and discard when
    `tools` is not sent in the API payload.
    """
    tool_list = list(tools)
    sections: list[str] = []

    if task_description:
        sections.append(task_description.strip())

    has_submit = any(t.name == "submit" for t in tool_list)

    example_call = render_dsml_tool_calls_block(
        [("get_weather", {"city": "Tokyo", "days": 3})],
        tags,
    )
    protocol = (
        "Tool Calling Protocol:\n"
        "You have access to a set of tools to help complete the task. "
        f'On each turn, write brief plain-text reasoning if helpful, then invoke tools using this exact "{tags.open_calls()}" block format (match the exact delimiters and spacing shown):\n\n'
        f"{tags.open_calls()}\n"
        f'{tags.open_invoke("$TOOL_NAME")}\n'
        f'<{tags.token}{tags.param_tag} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{tags.token}{tags.param_tag}>\n'
        f"{tags.close_invoke()}\n"
        f"{tags.close_calls()}\n\n"
        'String parameters MUST be specified verbatim (no JSON or XML escaping) with `string="true"`. '
        'For all other types (numbers, booleans, null, arrays, objects), pass valid JSON with `string="false"`.\n'
        f"Emit nothing after {tags.close_calls()}. Tool results come back inside `<tool_result>...</tool_result>` blocks.\n\n"
        "Example:\n"
        "I should check the forecast for Tokyo.\n\n"
        f"{example_call}"
    )
    sections.append(protocol)

    if has_submit:
        sections.append(
            "When you have enough information to answer, call the `submit` tool with every required "
            f"output field as its own `<{tags.token}{tags.param_tag} ...>` element. "
            "Do not answer only in plain text; the task finishes when you call `submit`."
        )

    if required_tool:
        sections.append(
            f"This turn you MUST call `{required_tool}`. No other tool is available."
        )

    if tool_list:
        schemas = "\n".join(_to_json(tool_to_deepseek_schema(t)) for t in tool_list)
        sections.append(
            "<tool_definitions>\n"
            f"{schemas}\n"
            "</tool_definitions>\n\n"
            "You MUST strictly follow the above tool names, parameter schemas, and exact call delimiters."
        )

    return "\n\n".join(sections)


def build_field_structure(signature: type[Signature], tags: DialectTags) -> str:
    """Describe DSML output field formatting for non-tool signatures
    (`dspy.Predict`, `dspy.ChainOfThought`, `dspy.RLM`)."""
    if not signature.output_fields:
        return ""

    lines: list[str] = [
        "All outputs MUST be formatted as DeepSeek Markup Language (DSML) parameter tags, one per output field:"
    ]
    examples: list[str] = []
    for name, field in signature.output_fields.items():
        is_str = is_string_like_annotation(field.annotation)
        placeholder = translate_field_type(name, field)
        examples.append(tags.render_param(name, placeholder, is_string=is_str, multiline=is_str))

    lines.append("\n".join(examples))
    lines.append(
        'Rules:\n'
        '- For string fields (`string="true"`), write the text verbatim with NO JSON or XML escaping '
        "(code, quotes, backslashes, HTML/XML tags, and newlines can be written directly).\n"
        '- For non-string fields (`string="false"`), write valid JSON (numbers, booleans, `null`, arrays, or objects).\n'
        '- For an optional/nullable field whose value is null, use `string="false"` with body `null`.'
    )
    return "\n\n".join(lines)


def build_field_output_reminder(signature: type[Signature], tags: DialectTags) -> str:
    """Concise end-of-user-message reminder of required DSML output fields."""
    if not signature.output_fields:
        return ""

    parts: list[str] = []
    for name, field in signature.output_fields.items():
        is_str = is_string_like_annotation(field.annotation)
        flag = "true" if is_str else "false"
        type_hint = "" if is_str else f" (valid JSON for `{get_annotation_name(field.annotation)}`)"
        parts.append(
            f'`<{tags.token}{tags.param_tag} name="{name}" string="{flag}">...</{tags.token}{tags.param_tag}>`{type_hint}'
        )

    return (
        "Respond with the output fields using DSML parameter tags in this order: "
        + ", then ".join(parts)
        + '. Write `string="true"` values verbatim without escaping.'
    )


def build_field_descriptions(signature: type[Signature]) -> str:
    """Format input and output field descriptions for the system prompt."""
    sections: list[str] = []
    if signature.input_fields:
        sections.append(f"Your input fields are:\n{get_field_description_string(signature.input_fields)}")
    if signature.output_fields:
        sections.append(f"Your output fields are:\n{get_field_description_string(signature.output_fields)}")
    return "\n".join(sections)
