"""DSML (DeepSeek Markup Language) parsing and value decoding utilities.

Supports all DeepSeek DSML dialects:
- DeepSeek-V4 (unspaced):   <｜DSML｜tool_calls>, <｜DSML｜invoke>, <｜DSML｜parameter>
- DeepSeek-V4.1 (spaced):   <｜DSML｜ calls>, <｜DSML｜ invoke>, <｜DSML｜ parameter>
- DeepSeek-V3.2:            <｜DSML｜function_calls>, <｜DSML｜invoke>, <｜DSML｜parameter>
- ASCII pipe fallback:      <|DSML|...>
"""

from __future__ import annotations

import json
import re
import types
from dataclasses import dataclass
from typing import Any, Literal, Union, get_args, get_origin

import json_repair
from dspy.adapters.types.code import Code
from dspy.adapters.types.reasoning import Reasoning
from dspy.adapters.utils import annotation_allows_none, parse_value

# Canonical full-width DSML token from DeepSeek-V4 / V4.1 official encoding.py
# U+FF5C FULLWIDTH VERTICAL LINE
DSML_TOKEN = "\uff5cDSML\uff5c"

# Match either full-width ｜DSML｜ or ASCII |DSML| in model completions.
_TOKEN_RE = r"(?:\uff5cDSML\uff5c|\|DSML\|)"

_THINK_BLOCK = re.compile(r"<think>[\s\S]*?</think>")
_ORPHAN_CLOSER = re.compile(r"^\s*</think>\s*")
_UNCLOSED_THINK = re.compile(r"<think>[\s\S]*$")

# Match container openers (tool_calls / calls / function_calls) to cut thought cleanly.
_CALLS_OPENER = re.compile(rf"<{_TOKEN_RE}\s*(?:tool_calls|function_calls|calls)\s*>")

# Match a DSML invoke block (paired or self-closing).
_INVOKE_BLOCK = re.compile(
    rf"<{_TOKEN_RE}\s*invoke\s+name=([\"'])(?P<name>.*?)\1\s*"
    rf"(?:/>|>(?P<body>[\s\S]*?)</{_TOKEN_RE}\s*invoke\s*>)"
)

# Match a fused close+open parameter boundary that DeepSeek-V4.1 occasionally
# emits when transitioning directly between two fields, e.g.:
#   </｜DSML｜parameter name="code" string="true">
# Normalizes to:
#   </｜DSML｜parameter>\n<｜DSML｜parameter name="code" string="true">
_FUSED_PARAM_BOUNDARY = re.compile(
    rf"</(?P<prefix>{_TOKEN_RE}\s*(?:parameter|field))\s+(?=[^>]*\bname\s*=)"
)

# Match a DSML parameter/field tag (accepting either `parameter` or `field`,
# optional `string="true|false"` attribute in either attribute order, and
# single or double quotes).
_PARAM_BLOCK = re.compile(
    rf"<{_TOKEN_RE}\s*(?P<tag>parameter|field)\s+"
    rf"(?P<attrs>[^>]*?)"
    rf">(?P<value>[\s\S]*?)</{_TOKEN_RE}\s*(?P=tag)\s*>"
)

_ATTR_RE = re.compile(r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")


@dataclass(frozen=True)
class RawDSMLParam:
    """One parsed DSML `<｜DSML｜parameter ...>value</｜DSML｜parameter>` tag."""

    name: str
    raw_value: str
    is_string: bool | None  # True for string="true", False for string="false", None if omitted


def strip_think(text: str) -> str:
    """Remove `<think>...</think>` blocks, orphan `</think>` openers, and
    unclosed `<think>` tails. Trims surrounding whitespace."""
    text = _ORPHAN_CLOSER.sub("", text)
    text = _THINK_BLOCK.sub("", text)
    text = _UNCLOSED_THINK.sub("", text)
    return text.strip()


def _parse_attrs(attr_text: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for m in _ATTR_RE.finditer(attr_text):
        attrs[m.group(1).lower()] = m.group(2) if m.group(2) is not None else m.group(3)
    return attrs


def _normalize_fused_params(text: str) -> str:
    """Repair fused close+open DSML parameter tags emitted in long generations."""
    return _FUSED_PARAM_BOUNDARY.sub(lambda m: f"</{m.group('prefix')}>\n<{m.group('prefix')} ", text)


def extract_dsml_params(text: str) -> list[RawDSMLParam]:
    """Extract all DSML parameter/field tags in document order."""
    text = _normalize_fused_params(text)
    params: list[RawDSMLParam] = []
    for m in _PARAM_BLOCK.finditer(text):
        attrs = _parse_attrs(m.group("attrs"))
        name = attrs.get("name")
        if not name:
            continue
        str_attr = attrs.get("string")
        if str_attr is not None:
            lowered = str_attr.strip().lower()
            is_string: bool | None = True if lowered == "true" else (False if lowered == "false" else None)
        else:
            is_string = None
        params.append(RawDSMLParam(name=name, raw_value=m.group("value"), is_string=is_string))
    return params


def split_thought_and_calls(
    text: str,
) -> tuple[str, list[tuple[str, list[RawDSMLParam]]]]:
    """Split a tool-calling completion into `(thought, calls)`.

    `thought` is any prose before the first DSML tool-calls wrapper or invoke tag.
    Each item in `calls` is `(tool_name, list[RawDSMLParam])` so the caller can
    decode arguments with both the `string="true|false"` attribute and the tool's
    JSON schema.
    """
    invoke_matches = list(_INVOKE_BLOCK.finditer(text))
    if not invoke_matches:
        return text.strip(), []

    first = invoke_matches[0].start()
    # Cut before an immediately preceding <｜DSML｜tool_calls> / <｜DSML｜ calls> / <｜DSML｜function_calls> opener.
    cut = first
    prefix = text[:first]
    for opener in _CALLS_OPENER.finditer(prefix):
        if prefix[opener.end() :].strip() == "":
            cut = opener.start()
            break

    calls: list[tuple[str, list[RawDSMLParam]]] = []
    for m in invoke_matches:
        name = m.group("name").strip()
        body = m.group("body") or ""
        params = extract_dsml_params(body)
        calls.append((name, params))

    return text[:cut].strip(), calls


def has_dsml_call(text: str) -> bool:
    """True when `text` contains at least one complete DSML invoke block."""
    return _INVOKE_BLOCK.search(text) is not None


def has_dsml_params(text: str) -> bool:
    """True when `text` contains at least one complete DSML parameter/field tag."""
    return _PARAM_BLOCK.search(_normalize_fused_params(text)) is not None


def _strip_framing_newlines(raw: str) -> str:
    """Remove at most one leading and one trailing newline placed immediately
    inside opening/closing DSML parameter tags, preserving internal indentation
    and blank lines (critical for Python code in RLM)."""
    if raw.startswith("\r\n"):
        raw = raw[2:]
    elif raw.startswith("\n"):
        raw = raw[1:]
    if raw.endswith("\r\n"):
        raw = raw[:-2]
    elif raw.endswith("\n"):
        raw = raw[:-1]
    return raw


def _decode_json_loose(raw: str) -> Any:
    """Decode a JSON-formatted DSML value (`string="false"`), falling back to
    `json_repair` for minor syntax issues."""
    stripped = raw.strip()
    if stripped == "":
        return ""
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    repaired = json_repair.loads(stripped)
    if repaired == "" and stripped not in ('""', "''"):
        return stripped
    return repaired


def decode_param_for_schema(param: RawDSMLParam, schema: dict[str, Any] | None) -> Any:
    """Decode one DSML tool parameter using both its `string` attribute and the
    tool argument's JSON schema."""
    types_set: set[str] = set()
    if schema:
        if "type" in schema and isinstance(schema["type"], str):
            types_set.add(schema["type"])
        for branch in schema.get("anyOf", []) + schema.get("oneOf", []):
            if isinstance(branch, dict) and isinstance(branch.get("type"), str):
                types_set.add(branch["type"])

    expects_string = "string" in types_set and types_set <= {"string", "null"}
    allows_null = "null" in types_set

    if param.is_string is True:
        val = _strip_framing_newlines(param.raw_value)
        if expects_string or not types_set:
            return val
        # Model set string="true" on a non-string typed arg (e.g. int/bool/list):
        # attempt JSON decoding so strict tool validation succeeds.
        decoded = _decode_json_loose(val)
        return decoded

    if param.is_string is False:
        stripped = param.raw_value.strip()
        if stripped == "null" and (allows_null or not expects_string):
            return None
        decoded = _decode_json_loose(stripped)
        if expects_string and not isinstance(decoded, str):
            if decoded is None and allows_null:
                return None
            return str(decoded)
        return decoded

    # `string` attribute omitted: lean on schema, else loose JSON.
    if expects_string:
        val = _strip_framing_newlines(param.raw_value)
        if allows_null and val.strip() == "null":
            return None
        return val
    return _decode_json_loose(param.raw_value)


def is_string_like_annotation(annotation: Any) -> bool:
    """True when a DSPy output field should be rendered with `string="true"`
    (raw verbatim text rather than JSON)."""
    if annotation in (str, Reasoning):
        return True
    try:
        if isinstance(annotation, type) and issubclass(annotation, Code):
            return True
    except TypeError:
        pass
    origin = get_origin(annotation)
    if origin is Literal:
        args = get_args(annotation)
        return bool(args) and all(isinstance(a, str) for a in args)
    if origin in (Union, types.UnionType):
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        return len(non_none) == 1 and is_string_like_annotation(non_none[0])
    return False


def decode_field_for_annotation(param: RawDSMLParam, annotation: Any) -> Any:
    """Decode one DSML output-field parameter into a typed Python value matching
    a DSPy Signature field annotation."""
    allows_none = annotation_allows_none(annotation)
    string_like = is_string_like_annotation(annotation)

    if param.is_string is False:
        stripped = param.raw_value.strip()
        if stripped == "null" and allows_none:
            return None
        decoded = _decode_json_loose(stripped)
        if decoded is None and allows_none:
            return None
        if annotation is str:
            return decoded if isinstance(decoded, str) else stripped
        return parse_value(decoded, annotation)

    # string="true" or omitted
    raw = _strip_framing_newlines(param.raw_value)
    if annotation is str:
        return raw
    if annotation is Reasoning:
        return Reasoning(content=raw)
    if allows_none and raw.strip() == "null" and param.is_string is None:
        return None
    if string_like:
        # Handle Code, Literal[str, ...], Optional[str], Optional[Reasoning], etc.
        origin = get_origin(annotation)
        if origin in (Union, types.UnionType):
            non_none = [a for a in get_args(annotation) if a is not type(None)]
            if non_none == [str]:
                return raw
            if non_none == [Reasoning]:
                return Reasoning(content=raw)
        return parse_value(raw, annotation)

    # Non-string annotation (int, float, bool, list, dict, BaseModel, Enum):
    # parse as JSON first, then delegate to DSPy's `parse_value`.
    return parse_value(raw.strip(), annotation)
