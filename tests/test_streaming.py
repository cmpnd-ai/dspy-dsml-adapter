"""Unit tests for DSMLStreamListener incremental streaming."""

from types import SimpleNamespace

import dspy

from dspy_dsml_adapter import DSMLStreamListener
from dspy_dsml_adapter.parsing import DSML_TOKEN


def _chunk(content: str | None = None, finish_reason: str | None = None, reasoning: str | None = None):
    delta = SimpleNamespace(content=content, reasoning_content=reasoning)
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice])


def _feed_text(listener: DSMLStreamListener, text: str, step: int = 3) -> str:
    out: list[str] = []
    for i in range(0, len(text), step):
        resp = listener.receive(_chunk(text[i : i + step]))
        if resp is not None:
            out.append(resp.chunk)
    fin = listener.receive(_chunk(None, finish_reason="stop"))
    if fin is not None:
        out.append(fin.chunk)
    return "".join(out)


def test_stream_listener_streams_single_field_incrementally():
    listener = DSMLStreamListener(signature_field_name="answer")
    payload = f'<{DSML_TOKEN}parameter name="answer" string="true">Tokyo is sunny and 72F.</{DSML_TOKEN}parameter>'
    received = []
    for i in range(0, len(payload), 4):
        resp = listener.receive(_chunk(payload[i : i + 4]))
        if resp is not None:
            received.append(resp)
    assert len(received) > 2
    assert "".join(r.chunk for r in received) == "Tokyo is sunny and 72F."
    assert received[-1].is_last_chunk is True


def test_stream_listener_strips_framing_newlines_and_preserves_html_and_indentation():
    listener = DSMLStreamListener(signature_field_name="code")
    code = 'def f():\n    return "<code>hi</code>"'
    payload = (
        f'<{DSML_TOKEN}parameter name="plan" string="true">Write f</{DSML_TOKEN}parameter>\n'
        f'<{DSML_TOKEN}parameter name="code" string="true">\n{code}\n</{DSML_TOKEN}parameter>'
    )
    assert _feed_text(listener, payload, step=5) == code


def test_stream_listener_handles_v41_ascii_and_fused_boundaries():
    # V4.1 spaced
    l1 = DSMLStreamListener(signature_field_name="answer")
    p1 = f'<{DSML_TOKEN} parameter name="answer" string="true">Paris</{DSML_TOKEN} parameter>'
    assert _feed_text(l1, p1, step=2) == "Paris"

    # ASCII pipe
    l2 = DSMLStreamListener(signature_field_name="answer")
    p2 = '<|DSML| parameter name="answer" string="true">Berlin</|DSML| parameter>'
    assert _feed_text(l2, p2, step=3) == "Berlin"

    # Fused close+open boundary
    l3 = DSMLStreamListener(signature_field_name="code")
    p3 = (
        f'<{DSML_TOKEN}parameter name="plan" string="true">plan text'
        f'</{DSML_TOKEN}parameter name="code" string="true">\nprint(42)\n</{DSML_TOKEN}parameter>'
    )
    assert _feed_text(l3, p3, step=4) == "print(42)"


def test_stream_listener_allow_reuse():
    listener = DSMLStreamListener(signature_field_name="answer", allow_reuse=True)
    p1 = f'<{DSML_TOKEN}parameter name="answer" string="true">first</{DSML_TOKEN}parameter>'
    p2 = f'<{DSML_TOKEN}parameter name="answer" string="true">second</{DSML_TOKEN}parameter>'
    assert _feed_text(listener, p1, step=4) == "first"
    assert _feed_text(listener, p2, step=4) == "second"


def test_stream_listener_streams_native_reasoning():
    predict = dspy.ChainOfThought("question -> answer").predict
    listener = DSMLStreamListener(signature_field_name="reasoning", predict=predict, predict_name="predict")
    resp = listener.receive(_chunk(content=None, reasoning="Step 1: "))
    assert resp is not None
    assert resp.chunk == "Step 1: "
    assert resp.signature_field_name == "reasoning"
