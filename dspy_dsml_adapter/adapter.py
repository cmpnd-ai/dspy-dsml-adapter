"""DSPy 3.5+ adapter using DeepSeek Markup Language (DSML)."""

from __future__ import annotations

import dataclasses
import json
import logging
from contextvars import ContextVar
from typing import Any, get_origin

from dspy._vendor.lm15.types import tool_result
from dspy.adapters.base import Adapter as _BaseAdapter
from dspy.adapters.base import Prompt, _tool_result_content, user_message
from dspy.adapters.chat_adapter import ChatAdapter, FieldInfoWithName
from dspy.adapters.types.reasoning import Reasoning
from dspy.adapters.types.tool import Tool, ToolCallResults, ToolCalls
from dspy.adapters.utils import apply_output_field_defaults, format_field_value, serialize_for_json
from dspy.lm15 import Message, TextPart, ThinkingPart, ToolCallPart
from dspy.signatures.signature import Signature
from dspy.utils.callback import BaseCallback
from dspy.utils.exceptions import AdapterParseError

from dspy_dsml_adapter.parsing import (
    decode_field_for_annotation,
    decode_param_for_schema,
    extract_dsml_params,
    has_dsml_call,
    has_dsml_params,
    is_string_like_annotation,
    split_thought_and_calls,
    strip_think,
)
from dspy_dsml_adapter.prompts import (
    DSMLDialect,
    DialectTags,
    build_field_descriptions,
    build_field_output_reminder,
    build_field_structure,
    build_tool_system_prompt,
    get_dialect_tags,
    render_dsml_tool_calls_block,
)

logger = logging.getLogger(__name__)

# Base Adapter.format is unwrapped (Adapter is not an __init_subclass__).
_ADAPTER_FORMAT = _BaseAdapter.format

# Per-call ContextVars populated in `_call_preprocess` (safe under async/threads).
_ACTIVE_TOOLS: ContextVar[dict[str, Tool]] = ContextVar("dsml_adapter_active_tools", default={})
_FORCED_TOOL: ContextVar[str | None] = ContextVar("dsml_adapter_forced_tool", default=None)
_ORIGINAL_SIGNATURE: ContextVar[type[Signature] | None] = ContextVar("dsml_adapter_original_sig", default=None)


def _forced_tool_name(tool_choice: Any) -> str | None:
    """Return the tool name required by an OpenAI-style `tool_choice`, if any."""
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        if isinstance(function, dict) and function.get("name"):
            return function["name"]
        return tool_choice.get("name")
    return None


def _tool_calls_field(signature: type[Signature]) -> str | None:
    for name, field in signature.output_fields.items():
        if field.annotation == ToolCalls:
            return name
    return None


def _tools_field(signature: type[Signature]) -> str | None:
    for name, field in signature.input_fields.items():
        if field.annotation == Tool:
            return name
        if get_origin(field.annotation) is list and field.annotation.__args__[0] == Tool:
            return name
    return None


def _is_tool_signature(signature: type[Signature]) -> bool:
    return _tool_calls_field(signature) is not None


def _thought_field(signature: type[Signature]) -> str | None:
    tc_field = _tool_calls_field(signature)
    for name in signature.output_fields:
        if name != tc_field:
            return name
    return None


def _as_tool_list(value: Any) -> list[Tool]:
    if not value:
        return []
    return list(value) if isinstance(value, list) else [value]


def _reasoning_explicitly_disabled(lm: Any, lm_kwargs: dict[str, Any]) -> bool:
    """True when the caller explicitly turned off native reasoning/thinking."""
    extra_body = lm_kwargs.get("extra_body") or getattr(lm, "kwargs", {}).get("extra_body") or {}
    for container in (lm_kwargs, getattr(lm, "kwargs", {}), extra_body):
        if not isinstance(container, dict):
            continue
        thinking = container.get("thinking")
        if isinstance(thinking, dict) and thinking.get("type") == "disabled":
            return True
        reasoning = container.get("reasoning")
        if isinstance(reasoning, dict) and (
            reasoning.get("enabled") is False or reasoning.get("effort") in ("none", "off")
        ):
            return True
        if "reasoning_effort" in container and container["reasoning_effort"] in ("none", "off"):
            return True
    return False


def _render_tool_results(results: ToolCallResults) -> str:
    """Render tool results in DeepSeek-V4 / V4.1's native `<tool_result>` format."""
    blocks: list[str] = []
    for result in results.tool_call_results:
        value = result.value
        if not isinstance(value, str):
            try:
                value = json.dumps(serialize_for_json(value), ensure_ascii=False, default=str)
            except TypeError:
                value = str(value)
        blocks.append(f"<tool_result>{value}</tool_result>")
    return "\n\n".join(blocks)


def _merge_user_turns(messages: tuple[Message, ...]) -> tuple[Message, ...]:
    """Merge adjacent text-only user messages into a single user turn.

    Both `dspy.ReAct` (tool results + next turn budget) and `dspy.RLM` (REPL
    output + next turn metadata) emit back-to-back user messages; DeepSeek's
    `merge_tool_messages()` expects a single merged user turn so user/assistant
    roles strictly alternate.
    """
    merged: list[Message] = []
    for msg in messages:
        prev = merged[-1] if merged else None
        if (
            prev is not None
            and prev.role == "user"
            and msg.role == "user"
            and all(isinstance(p, TextPart) for p in prev.parts + msg.parts)
        ):
            text = "\n\n".join(p.text for p in prev.parts + msg.parts)
            merged[-1] = Message.user(text)
        else:
            merged.append(msg)
    return tuple(merged)


def _thinking_text(response: Any) -> str:
    """Extract reasoning text from `ThinkingPart` or raw Responses API output."""
    thinking = "".join(p.text for p in response.message.parts if isinstance(p, ThinkingPart))
    if thinking:
        return thinking
    output = (response.provider_data or {}).get("output")
    if not isinstance(output, list):
        return ""
    return "".join(
        block.get("text", "")
        for item in output
        if isinstance(item, dict) and item.get("type") == "reasoning"
        for block in item.get("content") or []
        if isinstance(block, dict) and block.get("type") == "reasoning_text"
    )


def _holds_answer(thinking: str, signature: type[Signature]) -> bool:
    """True when reasoning text holds a usable DSML answer rather than
    truncated mid-thought deliberation."""
    if _is_tool_signature(signature):
        return has_dsml_call(thinking)
    if not signature.output_fields:
        return False
    params = extract_dsml_params(thinking)
    found = {p.name for p in params}
    required = {
        name
        for name, field in signature.output_fields.items()
        if field.is_required()
    }
    return bool(found) and required.issubset(found)


def _rescue_leaked_dsml_calls(response: Any, original_signature: type[Signature]) -> Any:
    """Recover raw DSML tool calls that leaked into visible text or thinking.

    Some DeepSeek-V4 / V4.1 gateways omit or misconfigure their server-side DSML
    parser (`deepseek_v4` vs `dsml_v41`), causing `<｜DSML｜ calls>` /
    `<｜DSML｜tool_calls>` blocks to bleed into `message.content` while
    `tool_calls` stays empty. When native tool calling is active, parse any
    leaked DSML calls into `ToolCallPart`s so DSPy handles them seamlessly.
    """
    if not _is_tool_signature(original_signature) or response.tool_calls:
        return response

    parts = response.message.parts
    text = "".join(p.text for p in parts if isinstance(p, TextPart))
    cleaned = strip_think(text)
    thought, calls = split_thought_and_calls(cleaned)

    if not calls:
        thinking = _thinking_text(response)
        if thinking and has_dsml_call(thinking):
            thought_t, calls = split_thought_and_calls(strip_think(thinking))
            if not thought:
                thought = thought_t

    if not calls:
        return response

    tools = _ACTIVE_TOOLS.get()
    tc_parts: list[ToolCallPart] = []
    for idx, (name, raw_params) in enumerate(calls):
        tool = tools.get(name)
        schemas = (tool.args or {}) if tool else {}
        args = {p.name: decode_param_for_schema(p, schemas.get(p.name)) for p in raw_params}
        tc_parts.append(ToolCallPart(id=f"dsml_rescue_{idx}", name=name, input=args))

    logger.debug("DSMLAdapter: rescued %d leaked DSML tool call(s) from response text.", len(tc_parts))
    kept = tuple(p for p in parts if not isinstance(p, TextPart))
    new_parts = kept + ((TextPart(thought),) if thought else ()) + tuple(tc_parts)
    return dataclasses.replace(response, message=Message(role="assistant", parts=new_parts))


def _rescue_reasoning(response: Any, signature: type[Signature]) -> Any:
    """Recover answers or tool calls routed into the reasoning channel when
    visible text is empty or omits the call."""
    if response.tool_calls:
        return response
    parts = response.message.parts
    text = "".join(p.text for p in parts if isinstance(p, TextPart))
    thinking = _thinking_text(response)
    if not thinking or not _holds_answer(thinking, signature):
        return response

    tool_signature = _is_tool_signature(signature)
    if not text.strip():
        new_text = thinking
        logger.debug("DSMLAdapter: empty visible text; promoted %d chars of thinking.", len(thinking))
    elif tool_signature and not has_dsml_call(text) and has_dsml_call(thinking):
        new_text = text + "\n\n" + thinking
        logger.debug("DSMLAdapter: DSML tool call found only in thinking; appended %d chars.", len(thinking))
    elif not tool_signature and not has_dsml_params(text) and has_dsml_params(thinking):
        new_text = text + "\n\n" + thinking
        logger.debug("DSMLAdapter: DSML fields found only in thinking; appended %d chars.", len(thinking))
    else:
        return response

    kept = tuple(p for p in parts if not isinstance(p, TextPart))
    message = Message(role="assistant", parts=kept + (TextPart(new_text),))
    return dataclasses.replace(response, message=message)


class DSMLAdapter(ChatAdapter):
    """DSPy 3.5+ adapter using DeepSeek Markup Language (DSML) across
    `dspy.Predict`, `dspy.ChainOfThought`, `dspy.ReAct`, and `dspy.RLM`.

    Why DSML?
    - **Structured & RLM signatures (`Predict`, `ChainOfThought`, `RLM`)**:
      Uses DeepSeek's native full-width `｜DSML｜` delimiter token (`U+FF5C`)
      and `string="true|false"` parameter tags: string fields (including
      multi-line Python code in `dspy.RLM`) pass verbatim without JSON or XML
      escaping and never collide with HTML/XML tags or `[[ ## ... ## ]]`
      markers, while typed non-string values use JSON. REPL observations replay
      as `<tool_result>` blocks inside merged user turns for KV prefix caching.
    - **Native reasoning (`use_native_reasoning=True`, default)**:
      Drops `dspy.Reasoning` text fields (such as RLM's `plan` or
      ChainOfThought's `reasoning`) from the text output schema even when
      DSPy's static capability table marks custom DeepSeek-V4.1 endpoints as
      `supports_reasoning=False`, avoiding double-reasoning and populating
      `dspy.Reasoning` directly from `ThinkingPart` / `reasoning_content`.
    - **Tool-calling signatures (`ReAct`, `ToolCalls`)**:
      By default (`use_native_function_calling=True`), sends tool schemas
      natively even for endpoints whose model IDs are absent from DSPy's static
      capability table (such as `openai/deepseek-4.1-flash` on LunaRoute or
      self-hosted vLLM/SGLang), activating the server's native DeepSeek-V4 /
      V4.1 DSML template AND automatically rescuing any raw DSML tool calls
      that leak into `message.content` or reasoning blocks. Set
      `use_native_function_calling=False` for pure text-native DSML prompting
      on servers without tool-calling support (use `dialect="ascii"` on V4.1
      gateways whose server-side parser intercepts full-width DSML).
    - **Reasoning resilience**: Strips leaked `<think>` blocks, repairs fused
      `</｜DSML｜parameter name="...">` boundaries, and rescues answers or tool
      calls routed into the reasoning channel.

    Args:
        callbacks: Optional list of DSPy callbacks.
        dialect: DSML dialect to emit in prompts and replayed turns:
            - `"v4"` (default): `<｜DSML｜tool_calls>`, `<｜DSML｜invoke>`,
              `<｜DSML｜parameter>`. Safe on DeepSeek-V4.1 gateways whose
              server-side `dsml_v41` parser intercepts spaced `<｜DSML｜ calls>`
              or `<｜DSML｜ parameter>` tags.
            - `"v4.1"`: `<｜DSML｜ calls>`, `<｜DSML｜ invoke>`,
              `<｜DSML｜ parameter>` (for raw or unparsed V4.1 endpoints).
            - `"v3.2"`: `<｜DSML｜function_calls>`, `<｜DSML｜invoke>`,
              `<｜DSML｜parameter>`.
            - `"ascii"`: `<|DSML| calls>`, `<|DSML| invoke>`, `<|DSML| parameter>`
              (immune to both V4 and V4.1 server-side full-width DSML parsers).
            The parser always accepts all four dialects unconditionally.
        use_native_function_calling: Whether to send tool definitions natively
            (default `True`, activating the server's native DSML template with
            automatic DSML leak recovery). Set to `False` for text-native DSML
            tool prompting.
        use_native_reasoning: Whether to treat `dspy.Reasoning` fields (such as
            `RLM`'s `plan` and `ChainOfThought`'s `reasoning`) as native
            thinking-channel outputs even when DSPy's static metadata reports
            `lm.supports_reasoning=False` (default `True`). Automatically
            yields to explicit disabling (`reasoning_effort="none"` or
            `thinking={"type": "disabled"}`). Set to `False` for non-reasoning
            models that do not emit `ThinkingPart` / `reasoning_content`.
        parallel_tool_calls: Optional provider flag when native tool calling is
            active.
        native_response_types: Output field types handled natively by the LM.
        strict_parse: For tool-calling turns with no call found, if `True`,
            raise `AdapterParseError`; if `False` (default), return empty
            `ToolCalls` so `dspy.ReAct` triggers its forced `submit` turn.
        use_json_adapter_fallback: Whether to retry with `JSONAdapter` on
            `AdapterParseError`. Defaults to `False`.
    """

    def __init__(
        self,
        callbacks: list[BaseCallback] | None = None,
        dialect: DSMLDialect = "v4",
        use_native_function_calling: bool = True,
        use_native_reasoning: bool = True,
        parallel_tool_calls: bool | None = None,
        native_response_types: list[type] | None = None,
        strict_parse: bool = False,
        use_json_adapter_fallback: bool = False,
    ):
        super().__init__(
            callbacks=callbacks,
            use_native_function_calling=use_native_function_calling,
            parallel_tool_calls=parallel_tool_calls,
            native_response_types=native_response_types,
            use_json_adapter_fallback=use_json_adapter_fallback,
        )
        self.dialect: DSMLDialect = dialect
        self._tags: DialectTags = get_dialect_tags(dialect)
        self.use_native_reasoning = use_native_reasoning
        self.strict_parse = strict_parse

    # -------- call pipeline --------

    def _call_preprocess(self, lm, lm_kwargs, signature, inputs):
        _ORIGINAL_SIGNATURE.set(signature)
        tools_field = _tools_field(signature)
        tc_field = _tool_calls_field(signature)
        tools = _as_tool_list(inputs.get(tools_field)) if tools_field else []
        _ACTIVE_TOOLS.set({t.name: t for t in tools})
        _FORCED_TOOL.set(_forced_tool_name(lm_kwargs.get("tool_choice")))

        if self.use_native_function_calling and tc_field is not None:
            if tools_field is None:
                raise ValueError(
                    f"Output field {tc_field!r} expects tool calls, but no `list[dspy.Tool]` "
                    "or `dspy.Tool` input field was provided."
                )
            # Send tools natively even when DSPy's static model metadata does not
            # recognize custom DeepSeek-V4 / V4.1 model IDs (e.g. LunaRoute/vLLM).
            lm_kwargs["tools"] = [tool.as_function_tool() for tool in tools]
            if self.parallel_tool_calls is not None and lm_kwargs.get("parallel_tool_calls") is None:
                lm_kwargs["parallel_tool_calls"] = self.parallel_tool_calls
            if lm_kwargs.get("parallel_tool_calls") is not None:
                lm_kwargs.setdefault("tool_choice", "auto")

            signature = signature.delete(tc_field)
            signature = signature.delete(tools_field)
            for name, field in list(signature.output_fields.items()):
                if field.annotation is Reasoning:
                    signature = signature.delete(name)
        elif (
            self.use_native_reasoning
            and Reasoning in self.native_response_types
            and not _reasoning_explicitly_disabled(lm, lm_kwargs)
        ):
            # DeepSeek-V4 / V4.1 models reason natively in `ThinkingPart` even
            # when DSPy's static snapshot reports `lm.supports_reasoning=False`.
            # Strip `dspy.Reasoning` fields when at least one non-reasoning
            # output field remains so the model does not reason twice.
            reasoning_fields = [
                name for name, field in signature.output_fields.items() if field.annotation is Reasoning
            ]
            if reasoning_fields and len(reasoning_fields) < len(signature.output_fields):
                for name in reasoning_fields:
                    signature = signature.delete(name)

        return super()._call_preprocess(lm, lm_kwargs, signature, inputs)

    def _call_postprocess(self, processed_signature, original_signature, responses):
        if self.use_native_function_calling and _is_tool_signature(original_signature):
            responses = [_rescue_leaked_dsml_calls(r, original_signature) for r in responses]
        responses = [_rescue_reasoning(r, processed_signature) for r in responses]
        values = super()._call_postprocess(processed_signature, original_signature, responses)

        # Also backfill any native `dspy.Reasoning` field from Responses API
        # `reasoning_text` blocks when `ThinkingPart` was empty.
        for response, value in zip(responses, values):
            for name, field in original_signature.output_fields.items():
                if field.annotation is Reasoning and value.get(name) is None:
                    thinking = _thinking_text(response)
                    if thinking:
                        value[name] = Reasoning(content=thinking)
        return values

    # -------- format --------

    def format_system_message(self, signature: type[Signature]) -> str:
        # Place task instructions before DSML field structure so optimizer-mutated
        # instructions (e.g. GEPA / MIPROv2) cannot override the wire format.
        sections = [
            self.format_field_description(signature),
            self.format_task_description(signature),
            self.format_field_structure(signature),
        ]
        return "\n\n".join(s for s in sections if s and s.strip())

    def format(
        self,
        signature: type[Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> Prompt:
        prompt = _ADAPTER_FORMAT(self, signature, demos, inputs)
        merged = _merge_user_turns(prompt.messages)

        if not _is_tool_signature(signature):
            return Prompt(system=prompt.system, messages=merged)

        tools_field = _tools_field(signature)
        tools = _as_tool_list(inputs.get(tools_field)) if tools_field else []
        forced = _FORCED_TOOL.get()
        if forced and any(t.name == forced for t in tools):
            tools = [t for t in tools if t.name == forced]
        system = build_tool_system_prompt(
            task_description=signature.instructions or "",
            tools=tools,
            tags=self._tags,
            required_tool=forced if tools and tools[0].name == forced else None,
        )
        return Prompt(system=system, messages=merged)

    def format_demos(self, signature: type[Signature], demos: list[dict[str, Any]]) -> list[Message]:
        """Format few-shot demos, including native `ToolCallPart` demos for
        `dspy.ReAct` when `use_native_function_calling=True`."""
        # Strip `dspy.History` input fields from demo formatting so bootstrapped
        # traces (e.g. from `BootstrapFewShot` on `ReAct` or `RLM`) do not dump
        # raw serialized history blobs into demo user turns.
        demo_sig = signature
        history_field = self._get_history_field_name(demo_sig)
        if history_field:
            demo_sig = demo_sig.delete(history_field)

        orig_sig = _ORIGINAL_SIGNATURE.get()
        if (
            self.use_native_function_calling
            and demos
            and orig_sig is not None
            and _is_tool_signature(orig_sig)
            and not _is_tool_signature(demo_sig)
        ):
            tc_field = _tool_calls_field(orig_sig)
            thought_field = _thought_field(orig_sig)
            assert tc_field is not None
            messages: list[Message] = []
            for demo_idx, demo in enumerate(demos):
                raw_calls = demo.get(tc_field)
                if raw_calls is None:
                    continue
                calls = ToolCalls.model_validate(raw_calls)
                if not calls.tool_calls:
                    continue
                user_text = self.format_user_message_content(demo_sig, demo)
                if user_text:
                    messages.append(user_message(user_text))

                thought = demo.get(thought_field) if thought_field else None
                parts: list[Any] = []
                if thought:
                    thought_str = thought.content if isinstance(thought, Reasoning) else str(thought)
                    if thought_str.strip():
                        parts.append(TextPart(thought_str.strip()))
                ensured_ids: list[str] = []
                for call_idx, call in enumerate(calls.tool_calls):
                    cid = call.id or f"demo_call_{demo_idx}_{call_idx}"
                    ensured_ids.append(cid)
                    parts.append(ToolCallPart(id=cid, name=call.name, input=serialize_for_json(call.args or {})))
                messages.append(Message.assistant(parts))

                # OpenAI-compatible gateways require every assistant ToolCallPart
                # to be followed by a matching `role="tool"` message. Bootstrapped
                # ReAct demos record `tool_calls` before tool execution, so supply
                # a compact placeholder result when `tool_call_results` is absent.
                if calls.tool_call_results is not None:
                    results = ToolCallResults.model_validate(calls.tool_call_results)
                    if len(results.tool_call_results) == len(ensured_ids):
                        messages.append(
                            Message.tool(
                                [
                                    tool_result(
                                        cid,
                                        _tool_result_content(res.value),
                                        name=res.name,
                                        is_error=res.is_error,
                                    )
                                    for cid, res in zip(ensured_ids, results.tool_call_results)
                                ]
                            )
                        )
                        continue
                messages.append(
                    Message.tool(
                        [
                            tool_result(cid, "(example tool executed)", name=call.name)
                            for cid, call in zip(ensured_ids, calls.tool_calls)
                        ]
                    )
                )
            return messages

        return super().format_demos(demo_sig, demos)

    def format_field_description(self, signature: type[Signature]) -> str:
        return build_field_descriptions(signature)

    def format_field_structure(self, signature: type[Signature]) -> str:
        return build_field_structure(signature, self._tags)

    def user_message_output_requirements(self, signature: type[Signature]) -> str:
        return build_field_output_reminder(signature, self._tags)

    def format_field_with_value(self, fields_with_values: dict[FieldInfoWithName, Any]) -> str:
        blocks: list[str] = []
        for field, value in fields_with_values.items():
            is_output = (field.info.json_schema_extra or {}).get("__dspy_field_type") == "output"
            if is_output:
                blocks.append(self._format_output_field(field, value))
            else:
                formatted = format_field_value(field_info=field.info, value=value)
                blocks.append(f"<{field.name}>\n{formatted}\n</{field.name}>")
        return "\n\n".join(blocks).strip()

    def _format_output_field(self, field: FieldInfoWithName, value: Any) -> str:
        annotation = field.info.annotation
        if value is None:
            return self._tags.render_param(field.name, "null", is_string=False)

        if is_string_like_annotation(annotation) or (annotation in (None, Any) and isinstance(value, str)):
            text = value.content if isinstance(value, Reasoning) else format_field_value(field_info=field.info, value=value)
            multiline = "\n" in text
            return self._tags.render_param(field.name, text, is_string=True, multiline=multiline)

        serialized = serialize_for_json(value)
        json_text = json.dumps(serialized, ensure_ascii=False)
        return self._tags.render_param(field.name, json_text, is_string=False)

    def format_user_message_content(
        self,
        signature: type[Signature],
        inputs: dict[str, Any],
        prefix: str = "",
        suffix: str = "",
        main_request: bool = False,
    ) -> str:
        # Tool call results from `dspy.History` replay in `dspy.ReAct`.
        results = inputs.get("tool_call_results")
        if list(signature.input_fields) == ["tool_call_results"] and results is not None:
            rendered = _render_tool_results(ToolCallResults.model_validate(results))
            return "\n\n".join(p for p in (prefix, rendered, suffix) if p).strip()

        # REPL execution output from `format_repl_event` in `dspy.RLM`.
        if list(signature.input_fields) == ["repl_output"] and "repl_output" in inputs:
            rendered = f"<tool_result>\n{inputs['repl_output']}\n</tool_result>"
            return "\n\n".join(p for p in (prefix, rendered, suffix) if p).strip()

        if _is_tool_signature(signature):
            for name in list(signature.input_fields):
                if name == _tools_field(signature) or name == "history":
                    signature = signature.delete(name)
            inputs = {k: v for k, v in inputs.items() if k in signature.input_fields}
            if not inputs:
                return ""
            main_request = False

        fields = {
            FieldInfoWithName(name=k, info=v): inputs[k]
            for k, v in signature.input_fields.items()
            if k in inputs
        }
        parts = [prefix, self.format_field_with_value(fields)]
        if main_request:
            reminder = self.user_message_output_requirements(signature)
            if reminder:
                parts.append(reminder)
        parts.append(suffix)
        return "\n\n".join(p for p in parts if p).strip()

    def format_assistant_message_content(
        self,
        signature: type[Signature],
        outputs: dict[str, Any],
        missing_field_message: str | None = None,
    ) -> str:
        if _is_tool_signature(signature):
            thought_field = _thought_field(signature)
            thought = outputs.get(thought_field) if thought_field else None
            raw_calls = outputs.get(_tool_calls_field(signature))
            calls = ToolCalls.model_validate(raw_calls).tool_calls if raw_calls else []
            pieces: list[str] = []
            if thought:
                thought_str = thought.content if isinstance(thought, Reasoning) else str(thought)
                if thought_str.strip():
                    pieces.append(thought_str.strip())
            if calls:
                pieces.append(
                    render_dsml_tool_calls_block(
                        [(c.name, c.args or {}) for c in calls],
                        self._tags,
                    )
                )
            return "\n\n".join(pieces)

        lines: list[str] = []
        for k, v in signature.output_fields.items():
            val = outputs.get(k, missing_field_message)
            lines.append(self._format_output_field(FieldInfoWithName(name=k, info=v), val))
        return "\n".join(lines)

    # -------- parse --------

    def parse(self, signature: type[Signature], completion: str) -> dict[str, Any]:
        cleaned = strip_think(completion)

        if _is_tool_signature(signature):
            return self._parse_tool_calls(signature, cleaned, raw_completion=completion)

        if not signature.output_fields:
            if self.strict_parse:
                raise AdapterParseError(
                    adapter_name="DSMLAdapter",
                    signature=signature,
                    lm_response=completion,
                    message="No tool call produced.",
                )
            return {}

        return self._parse_fields(signature, cleaned, raw_completion=completion)

    def _parse_tool_calls(
        self,
        signature: type[Signature],
        cleaned: str,
        raw_completion: str,
    ) -> dict[str, Any]:
        thought, calls = split_thought_and_calls(cleaned)
        if not calls and self.strict_parse:
            raise AdapterParseError(
                adapter_name="DSMLAdapter",
                signature=signature,
                lm_response=raw_completion,
                message="No DSML tool call found.",
            )

        tools = _ACTIVE_TOOLS.get()
        decoded: list[dict[str, Any]] = []
        for name, raw_params in calls:
            tool = tools.get(name)
            schemas = (tool.args or {}) if tool else {}
            args = {p.name: decode_param_for_schema(p, schemas.get(p.name)) for p in raw_params}
            decoded.append({"name": name, "args": args})

        tc_field = _tool_calls_field(signature)
        assert tc_field is not None
        result: dict[str, Any] = {tc_field: ToolCalls.from_dict_list(decoded)}
        if thought_field := _thought_field(signature):
            ann = signature.output_fields[thought_field].annotation
            result[thought_field] = Reasoning(content=thought) if ann is Reasoning else thought
        return result

    def _parse_fields(
        self,
        signature: type[Signature],
        cleaned: str,
        raw_completion: str,
    ) -> dict[str, Any]:
        params = extract_dsml_params(cleaned)
        fields: dict[str, Any] = {}
        for param in params:
            if param.name in signature.output_fields and param.name not in fields:
                field_info = signature.output_fields[param.name]
                try:
                    fields[param.name] = decode_field_for_annotation(param, field_info.annotation)
                except (ValueError, TypeError) as exc:
                    raise AdapterParseError(
                        adapter_name="DSMLAdapter",
                        signature=signature,
                        lm_response=raw_completion,
                        message=f"Failed to parse DSML field '{param.name}': {exc}",
                        parsed_result=fields,
                    ) from exc

        fields = apply_output_field_defaults(signature, fields)
        if fields.keys() != signature.output_fields.keys():
            raise AdapterParseError(
                adapter_name="DSMLAdapter",
                signature=signature,
                lm_response=raw_completion,
                parsed_result=fields,
            )
        return fields
