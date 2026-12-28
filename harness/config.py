"""Shared LunaRoute LM and adapter configuration for benchmarks."""

from __future__ import annotations

import os
from pathlib import Path

import dspy
from dspy.adapters.xml_adapter import XMLAdapter

from dspy_dsml_adapter import DSMLAdapter

DEFAULT_MODEL = "openai/deepseek-4.1-flash"
DEFAULT_API_BASE = "https://gw.lunaroute.com/v1"


def resolve_api_key(explicit_key: str | None = None, env_file: str | None = None) -> str:
    """Resolve `LUNAROUTE_API_KEY` from CLI flag, environment, or `.env` file."""
    if explicit_key:
        return explicit_key
    if key := os.environ.get("LUNAROUTE_API_KEY"):
        return key
    candidates: list[Path] = []
    if env_file:
        candidates.append(Path(env_file))
    candidates.append(Path.cwd() / ".env")
    for path in candidates:
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("LUNAROUTE_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError(
        "LUNAROUTE_API_KEY not found. Set LUNAROUTE_API_KEY in the environment "
        "or pass --api-key / --env-file."
    )


def make_lunaroute_lm(
    model: str = DEFAULT_MODEL,
    api_base: str = DEFAULT_API_BASE,
    api_key: str | None = None,
    model_type: str = "chat",
    temperature: float = 0.0,
    max_tokens: int = 4096,
    timeout: int = 180,
) -> dspy.LM:
    """Build a `dspy.LM` targeting LunaRoute's OpenAI-compatible gateway."""
    return dspy.LM(
        model,
        api_base=api_base,
        api_key=resolve_api_key(api_key),
        model_type=model_type,
        temperature=temperature,
        max_tokens=max_tokens,
        cache=False,
        num_retries=2,
        timeout=timeout,
    )


def build_adapter(name: str):
    """Instantiate a fresh adapter by short name using each adapter's stock defaults."""
    if name == "chat":
        return dspy.ChatAdapter()
    if name == "json":
        return dspy.JSONAdapter()
    if name == "xml":
        return XMLAdapter()
    if name == "dsml":
        return DSMLAdapter()
    if name == "dsml_text":
        return DSMLAdapter(use_native_function_calling=False, dialect="ascii")
    raise ValueError(f"Unknown adapter: {name!r}")
