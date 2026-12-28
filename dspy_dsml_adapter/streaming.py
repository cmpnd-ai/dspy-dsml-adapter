"""Incremental streaming listener for `DSMLAdapter` with `dspy.streamify`."""

from __future__ import annotations

import inspect
import re
from typing import Any

from dspy.adapters.types import Type
from dspy.adapters.types.reasoning import Reasoning
from dspy.streaming.messages import StreamResponse
from dspy.streaming.streaming_listener import StreamListener

from dspy_dsml_adapter.parsing import _TOKEN_RE

# Max length of a potential closing DSML tag prefix we hold back while streaming
# (e.g. `</｜DSML｜parameter>` is 20 chars; 32 gives margin for spacing/fused tags).
_CLOSE_HOLD_CHARS = 32

# Matches a complete closing DSML parameter/field tag OR a fused close+open boundary.
_CLOSE_TAG_RE = re.compile(
    rf"</{_TOKEN_RE}\s*(?:parameter|field)(?:\s*>|\s+[^>]*\bname\s*=)"
)


def _open_tag_re(field_name: str) -> re.Pattern[str]:
    escaped = re.escape(field_name)
    # Match opening `<｜DSML｜parameter ...>` OR fused `</｜DSML｜parameter ...>`
    # whose `name` attribute equals `field_name`.
    return re.compile(
        rf"</?{_TOKEN_RE}\s*(?:parameter|field)\s+"
        rf"(?=[^>]*\bname\s*=\s*([\"']){escaped}\1)"
        rf"[^>]*>"
    )


class DSMLStreamListener(StreamListener):
    """`dspy.streaming.StreamListener` subclass for `DSMLAdapter`.

    Streams tokens incrementally from a `<｜DSML｜parameter name="FIELD" ...>`
    block (supporting V4, V4.1, V3.2, ASCII `|DSML|`, and fused close+open
    boundaries) and supports native `dspy.Reasoning` streaming when
    `use_native_reasoning=True`.

    Example:
        ```python
        import dspy
        from dspy_dsml_adapter import DSMLAdapter, DSMLStreamListener

        dspy.configure(lm=lm, adapter=DSMLAdapter())
        predict = dspy.Predict("question -> answer")
        stream_predict = dspy.streamify(
            predict,
            stream_listeners=[DSMLStreamListener(signature_field_name="answer")],
        )
        ```
    """

    def __init__(
        self,
        signature_field_name: str,
        predict: Any = None,
        predict_name: str | None = None,
        allow_reuse: bool = False,
    ):
        super().__init__(
            signature_field_name=signature_field_name,
            predict=predict,
            predict_name=predict_name,
            allow_reuse=allow_reuse,
        )

    def _reset(self) -> None:
        super()._reset()
        self._dsml_buf: str = ""
        self._dsml_open_re: re.Pattern[str] = _open_tag_re(self._wire_field_name)
        self._dsml_started_value: bool = False
        self._dsml_response_complete: bool = False

    def _set_signature(self, signature: Any) -> None:
        super()._set_signature(signature)
        self._dsml_open_re = _open_tag_re(self._wire_field_name)

    def receive(self, chunk: Any) -> StreamResponse | None:
        if self.stream_end:
            if self.allow_reuse:
                finish = getattr(chunk.choices[0], "finish_reason", None) if getattr(chunk, "choices", None) else None
                if not self._dsml_response_complete:
                    self._dsml_response_complete = finish is not None
                    return None
                self._reset()
            else:
                return None

        # Native streamable types (e.g. `dspy.Reasoning` via ThinkingPart / reasoning_content)
        if (
            self._output_type
            and inspect.isclass(self._output_type)
            and issubclass(self._output_type, Type)
            and self._output_type.is_streamable()
            and (self._output_type is not Reasoning or self._use_native_reasoning)
        ):
            if parsed_chunk := self._output_type.parse_stream_chunk(chunk):
                return StreamResponse(
                    self.predict_name,
                    self.signature_field_name,
                    parsed_chunk,
                    is_last_chunk=False,
                )

        try:
            choice = chunk.choices[0]
            delta_text = choice.delta.content
            finish_reason = choice.finish_reason
        except Exception:
            return None

        if finish_reason is not None:
            self._dsml_response_complete = True

        if not delta_text:
            return self.finalize() if finish_reason is not None else None

        self._dsml_buf += delta_text

        if not self.stream_start:
            match = self._dsml_open_re.search(self._dsml_buf)
            if not match:
                # Keep only a tail that could contain a partial opening DSML tag.
                lt = self._dsml_buf.rfind("<")
                if lt >= 0:
                    self._dsml_buf = self._dsml_buf[lt:]
                elif len(self._dsml_buf) > 128:
                    self._dsml_buf = ""
                return None
            self.stream_start = True
            self._dsml_buf = self._dsml_buf[match.end() :]

        return self._drain(final=finish_reason is not None)

    def _strip_leading_framing_newline(self) -> bool:
        """Drop a single framing newline immediately after the opening tag.

        Returns False if we need one more char (buffer is just `\\r`) before
        deciding.
        """
        if self._dsml_started_value or not self._dsml_buf:
            return True
        if self._dsml_buf == "\r":
            return False
        if self._dsml_buf.startswith("\r\n"):
            self._dsml_buf = self._dsml_buf[2:]
        elif self._dsml_buf.startswith("\n"):
            self._dsml_buf = self._dsml_buf[1:]
        self._dsml_started_value = True
        return True

    def _drain(self, final: bool = False) -> StreamResponse | None:
        if not self._strip_leading_framing_newline() and not final:
            return None

        close_match = _CLOSE_TAG_RE.search(self._dsml_buf)
        if close_match:
            token = self._dsml_buf[: close_match.start()]
            # Drop single trailing framing newline before closing tag.
            if token.endswith("\r\n"):
                token = token[:-2]
            elif token.endswith("\n"):
                token = token[:-1]
            self._dsml_buf = ""
            self.stream_end = True
            return StreamResponse(
                self.predict_name,
                self.signature_field_name,
                token,
                is_last_chunk=True,
            )

        if final:
            token = self._dsml_buf
            self._dsml_buf = ""
            self.stream_end = True
            if token:
                return StreamResponse(
                    self.predict_name,
                    self.signature_field_name,
                    token,
                    is_last_chunk=True,
                )
            return None

        # Emit everything safely ahead of any potential closing `</｜DSML｜...` tag.
        # Any `<` earlier than `len - _CLOSE_HOLD_CHARS` already failed `_CLOSE_TAG_RE`,
        # so only hold back from the first `<` inside the trailing window.
        tail_start = max(0, len(self._dsml_buf) - _CLOSE_HOLD_CHARS)
        lt = self._dsml_buf.find("<", tail_start)
        safe_cut = lt if lt >= 0 else len(self._dsml_buf)
        # Also hold a trailing `\r` or `\n` at the cut boundary in case it's the
        # framing newline immediately before `</｜DSML｜parameter>`.
        if safe_cut > 0 and self._dsml_buf[safe_cut - 1] in ("\r", "\n"):
            safe_cut -= 1
            if safe_cut > 0 and self._dsml_buf[safe_cut - 1] == "\r":
                safe_cut -= 1

        if safe_cut <= 0:
            return None

        token = self._dsml_buf[:safe_cut]
        self._dsml_buf = self._dsml_buf[safe_cut:]
        return StreamResponse(
            self.predict_name,
            self.signature_field_name,
            token,
            is_last_chunk=False,
        )

    def finalize(self) -> StreamResponse | None:
        self._dsml_response_complete = True
        if self.stream_end or not self.stream_start:
            return None
        return self._drain(final=True)
