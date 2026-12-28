"""Unified benchmark runner for DSMLAdapter vs ChatAdapter, JSONAdapter, XMLAdapter.

Runs ReAct, Long-Context RLM, and Structured Extraction suites against
`deepseek-4.1-flash` on LunaRoute (or any OpenAI-compatible endpoint).

Example:
    python -m harness.run_bench --suite all --adapters chat,json,xml,dsml --runs 3 --workers 4
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import dspy
from dspy.clients.call_result import response_text
from dspy.utils.callback import BaseCallback

from harness.config import DEFAULT_API_BASE, DEFAULT_MODEL, build_adapter, make_lunaroute_lm
from harness.scenarios_react import REACT_SCENARIOS, ReactScenario
from harness.scenarios_rlm import RLM_SCENARIOS, RLMScenario
from harness.scenarios_structured import STRUCTURED_SCENARIOS, StructuredScenario

RESULTS_DIR = Path(__file__).parent / "results"
TRACES_DIR = Path(__file__).parent / "traces"

CSV_FIELDS = [
    "model",
    "suite",
    "scenario",
    "adapter",
    "run_idx",
    "succeeded",
    "parse_failures",
    "exec_failures",
    "turns",
    "latency_s",
    "prompt_tokens",
    "completion_tokens",
    "termination_reason",
    "error",
]


class MetricsCallback(BaseCallback):
    """Collect parse failures, LM call counts, and optional raw trace dumps."""

    def __init__(self, trace_prefix: str | None = None, trace_dir: Path | None = None):
        self.parse_failures = 0
        self.lm_calls = 0
        self.trace_prefix = trace_prefix
        self.trace_dir = trace_dir

    def on_adapter_parse_end(self, call_id, outputs, exception=None):
        if exception is not None:
            self.parse_failures += 1

    def on_lm_end(self, call_id, outputs, exception=None):
        idx = self.lm_calls
        self.lm_calls += 1
        if not self.trace_prefix or not self.trace_dir or outputs is None:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        try:
            items = outputs if isinstance(outputs, list) else [outputs]
            pieces = []
            for item in items:
                if hasattr(item, "message"):
                    thinking = "".join(
                        getattr(p, "text", "")
                        for p in item.message.parts
                        if getattr(p, "type", "") == "thinking"
                    )
                    text = response_text(item) or ""
                    pieces.append(f"<think>{thinking}</think>\n{text}" if thinking else text)
                else:
                    pieces.append(str(item))
            content = "\n---\n".join(pieces)
        except Exception:
            content = repr(outputs)
        (self.trace_dir / f"{self.trace_prefix}-t{idx}.txt").write_text(content, encoding="utf-8")


def _sum_usage(pred: Any) -> tuple[int, int]:
    if not hasattr(pred, "get_lm_usage"):
        return 0, 0
    usage = pred.get_lm_usage() or {}
    prompt_t = sum(int(v.get("prompt_tokens", 0) or 0) for v in usage.values() if isinstance(v, dict))
    comp_t = sum(int(v.get("completion_tokens", 0) or 0) for v in usage.values() if isinstance(v, dict))
    return prompt_t, comp_t


def _run_react_once(
    scenario: ReactScenario,
    adapter_name: str,
    run_idx: int,
    lm: dspy.LM,
    capture_traces: bool,
) -> dict[str, Any]:
    cb = MetricsCallback(
        trace_prefix=f"react-{scenario.name}-{adapter_name}-r{run_idx}" if capture_traces else None,
        trace_dir=TRACES_DIR,
    )
    adapter = build_adapter(adapter_name)
    t0 = time.perf_counter()
    row: dict[str, Any] = {
        "model": lm.model,
        "suite": "react",
        "scenario": scenario.name,
        "adapter": adapter_name,
        "run_idx": run_idx,
        "succeeded": False,
        "parse_failures": 0,
        "exec_failures": 0,
        "turns": 0,
        "latency_s": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "termination_reason": "",
        "error": "",
    }
    try:
        with dspy.context(lm=lm, adapter=adapter, callbacks=[cb], track_usage=True):
            sig = dspy.Signature("question -> answer", "Answer the question using the supplied tools.")
            react = dspy.ReAct(sig, tools=list(scenario.tools), max_iters=10)
            pred = react(question=scenario.question)
        history = getattr(pred, "history", None)
        events = history.messages if history is not None else []
        calls_list = [ev["tool_calls"] for ev in events if ev.get("tool_calls") is not None]
        row["turns"] = len(calls_list)
        row["exec_failures"] = sum(
            sum(1 for r in tc.tool_call_results.tool_call_results if r.is_error)
            for tc in calls_list
            if tc.tool_call_results is not None
        )
        row["termination_reason"] = getattr(pred, "termination_reason", "")
        answer = str(getattr(pred, "answer", "") or "")
        row["succeeded"] = bool(scenario.check(answer))
        row["prompt_tokens"], row["completion_tokens"] = _sum_usage(pred)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    row["parse_failures"] = cb.parse_failures
    row["latency_s"] = round(time.perf_counter() - t0, 2)
    return row


def _run_rlm_once(
    scenario: RLMScenario,
    adapter_name: str,
    run_idx: int,
    lm: dspy.LM,
    capture_traces: bool,
) -> dict[str, Any]:
    cb = MetricsCallback(
        trace_prefix=f"rlm-{scenario.name}-{adapter_name}-r{run_idx}" if capture_traces else None,
        trace_dir=TRACES_DIR,
    )
    adapter = build_adapter(adapter_name)
    t0 = time.perf_counter()
    row: dict[str, Any] = {
        "model": lm.model,
        "suite": "rlm",
        "scenario": scenario.name,
        "adapter": adapter_name,
        "run_idx": run_idx,
        "succeeded": False,
        "parse_failures": 0,
        "exec_failures": 0,
        "turns": 0,
        "latency_s": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "termination_reason": "",
        "error": "",
    }
    try:
        with dspy.context(lm=lm, adapter=adapter, callbacks=[cb], track_usage=True):
            rlm = dspy.RLM(
                scenario.signature,
                max_iters=scenario.max_iters,
                max_llm_calls=15,
                interpreter_factory=dspy.LocalInterpreter,
            )
            pred = rlm(context=scenario.context, query=scenario.query)
        traj = getattr(pred, "trajectory", []) or []
        row["turns"] = len(traj)
        # Count REPL steps whose output reported a Python error / traceback
        row["exec_failures"] = sum(
            1
            for step in traj
            if isinstance(step, dict)
            and any(
                marker in str(step.get("output", ""))
                for marker in ("Error:", "Traceback", "SyntaxError", "Exception:")
            )
        )
        row["termination_reason"] = "submit" if len(traj) <= scenario.max_iters else "extract_fallback"
        row["succeeded"] = bool(scenario.check(pred))
        row["prompt_tokens"], row["completion_tokens"] = _sum_usage(pred)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    row["parse_failures"] = cb.parse_failures
    row["latency_s"] = round(time.perf_counter() - t0, 2)
    return row


def _run_structured_once(
    scenario: StructuredScenario,
    adapter_name: str,
    run_idx: int,
    lm: dspy.LM,
    capture_traces: bool,
) -> dict[str, Any]:
    cb = MetricsCallback(
        trace_prefix=f"struct-{scenario.name}-{adapter_name}-r{run_idx}" if capture_traces else None,
        trace_dir=TRACES_DIR,
    )
    adapter = build_adapter(adapter_name)
    t0 = time.perf_counter()
    row: dict[str, Any] = {
        "model": lm.model,
        "suite": "structured",
        "scenario": scenario.name,
        "adapter": adapter_name,
        "run_idx": run_idx,
        "succeeded": False,
        "parse_failures": 0,
        "exec_failures": 0,
        "turns": 1,
        "latency_s": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "termination_reason": "predict",
        "error": "",
    }
    try:
        with dspy.context(lm=lm, adapter=adapter, callbacks=[cb], track_usage=True):
            pred = dspy.Predict(scenario.signature)(**scenario.inputs)
        row["succeeded"] = bool(scenario.check(pred))
        row["prompt_tokens"], row["completion_tokens"] = _sum_usage(pred)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    row["parse_failures"] = cb.parse_failures
    row["latency_s"] = round(time.perf_counter() - t0, 2)
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark DSMLAdapter against stock DSPy adapters.")
    p.add_argument("--suite", default="all", choices=["react", "rlm", "structured", "all"])
    p.add_argument("--adapters", default="chat,json,xml,dsml", help="Comma-separated adapters.")
    p.add_argument("--scenarios", default=None, help="Optional comma-separated scenario keys.")
    p.add_argument("--runs", type=int, default=3, help="Runs per (scenario, adapter) cell.")
    p.add_argument("--workers", type=int, default=4, help="Concurrent benchmark workers.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--api-base", default=DEFAULT_API_BASE)
    p.add_argument("--api-key", default=None)
    p.add_argument("--env-file", default=None)
    p.add_argument("--model-type", default="chat", choices=["chat", "responses"])
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--capture-traces", action="store_true")
    p.add_argument("--output", default=None, help="CSV output path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    adapters = [a.strip() for a in args.adapters.split(",") if a.strip()]
    wanted = {s.strip() for s in args.scenarios.split(",") if s.strip()} if args.scenarios else None

    from harness.config import resolve_api_key
    api_key = resolve_api_key(args.api_key, args.env_file)

    lm = make_lunaroute_lm(
        model=args.model,
        api_base=args.api_base,
        api_key=api_key,
        model_type=args.model_type,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    # Build jobs interleaved round-robin across adapters so remote provider
    # queue/batch latency variance is spread evenly across all adapters.
    suite_scenarios: list[tuple[str, Any]] = []
    if args.suite in ("react", "all"):
        for key, sc in REACT_SCENARIOS.items():
            if wanted is None or key in wanted or sc.name in wanted:
                suite_scenarios.append(("react", sc))
    if args.suite in ("rlm", "all"):
        for key, sc in RLM_SCENARIOS.items():
            if wanted is None or key in wanted or sc.name in wanted:
                suite_scenarios.append(("rlm", sc))
    if args.suite in ("structured", "all"):
        for key, sc in STRUCTURED_SCENARIOS.items():
            if wanted is None or key in wanted or sc.name in wanted:
                suite_scenarios.append(("structured", sc))

    jobs: list[tuple[str, Any, str, int]] = []
    for r in range(args.runs):
        for suite_name, sc in suite_scenarios:
            for ad in adapters:
                jobs.append((suite_name, sc, ad, r))

    if not jobs:
        print("No jobs matched filters.", file=sys.stderr)
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    csv_path = Path(args.output) if args.output else RESULTS_DIR / f"{ts}-{args.suite}.csv"

    print(
        f"[bench] suite={args.suite} jobs={len(jobs)} adapters={adapters} "
        f"model={args.model} model_type={args.model_type} workers={args.workers}"
    )
    print(f"[bench] output -> {csv_path}")

    def _run_job(job: tuple[str, Any, str, int]) -> dict[str, Any]:
        suite, sc, ad, r = job
        if suite == "react":
            return _run_react_once(sc, ad, r, lm, args.capture_traces)
        if suite == "rlm":
            return _run_rlm_once(sc, ad, r, lm, args.capture_traces)
        return _run_structured_once(sc, ad, r, lm, args.capture_traces)

    rows: list[dict[str, Any]] = []
    done = 0
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run_job, job): job for job in jobs}
            for fut in as_completed(futures):
                done += 1
                try:
                    row = fut.result()
                except Exception as exc:
                    suite, sc, ad, r = futures[fut]
                    traceback.print_exc(file=sys.stderr)
                    row = {
                        "model": lm.model,
                        "suite": suite,
                        "scenario": sc.name,
                        "adapter": ad,
                        "run_idx": r,
                        "succeeded": False,
                        "parse_failures": 0,
                        "exec_failures": 0,
                        "turns": 0,
                        "latency_s": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "termination_reason": "",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                rows.append(row)
                writer.writerow(row)
                f.flush()
                print(
                    f"[{done:3d}/{len(jobs)}] {row['suite']:10s} {row['scenario']:28s} "
                    f"{row['adapter']:4s} r{row['run_idx']} ok={str(row['succeeded']):5s} "
                    f"pf={row['parse_failures']} ef={row['exec_failures']} "
                    f"turns={row['turns']} t={row['latency_s']:.1f}s"
                    + (f" err={row['error']}" if row["error"] else ""),
                    flush=True,
                )

    print(f"[bench] finished {len(rows)} runs -> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
