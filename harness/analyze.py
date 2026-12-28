"""Summarize benchmark CSVs into Markdown tables comparing adapters across suites."""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
ADAPTER_ORDER = ["chat", "json", "xml", "dsml"]


def load_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for p in paths:
        with p.open(encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    return rows


def summarize(rows: list[dict[str, str]]) -> str:
    by_suite: dict[str, dict[tuple[str, str], list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_suite[r["suite"]][(r["scenario"], r["adapter"])].append(r)

    out: list[str] = []
    adapters = [a for a in ADAPTER_ORDER if any(r["adapter"] == a for r in rows)]
    for extra in sorted({r["adapter"] for r in rows} - set(adapters)):
        adapters.append(extra)

    # Overall summary across all suites
    out.append("## Overall Summary\n")
    out.append("| adapter | runs | success | parse_fail / run | exec_fail / run | avg turns | avg latency (s) | avg tokens |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for ad in adapters:
        ad_rows = [r for r in rows if r["adapter"] == ad]
        n = len(ad_rows)
        ok = sum(r["succeeded"] == "True" for r in ad_rows) / n
        pf = sum(int(r["parse_failures"]) for r in ad_rows) / n
        ef = sum(int(r["exec_failures"]) for r in ad_rows) / n
        turns = sum(int(r["turns"]) for r in ad_rows) / n
        lat = sum(float(r["latency_s"]) for r in ad_rows) / n
        toks = sum(int(r["prompt_tokens"]) + int(r["completion_tokens"]) for r in ad_rows) / n
        out.append(f"| **{ad}** | {n} | {ok:.0%} | {pf:.2f} | {ef:.2f} | {turns:.2f} | {lat:.1f} | {toks:,.0f} |")
    out.append("")

    for suite in ["rlm", "react", "structured"]:
        cells = by_suite.get(suite)
        if not cells:
            continue
        scenarios = sorted({sc for sc, _ in cells})
        out.append(f"## Suite: {suite}\n")

        # Success matrix
        out.append("### Task Success\n")
        out.append("| scenario | " + " | ".join(adapters) + " |")
        out.append("|---|" + "|".join("---:" for _ in adapters) + "|")
        for sc in scenarios:
            vals = []
            for ad in adapters:
                rs = cells.get((sc, ad), [])
                if not rs:
                    vals.append("—")
                else:
                    ok = sum(r["succeeded"] == "True" for r in rs)
                    pf = sum(int(r["parse_failures"]) for r in rs)
                    mark = " ⚠" if pf > 0 else ""
                    vals.append(f"{ok}/{len(rs)} ({ok/len(rs):.0%}){mark}")
            out.append(f"| {sc} | " + " | ".join(vals) + " |")
        out.append("")

        # Detailed table
        out.append("### Detailed Metrics\n")
        out.append("| scenario | adapter | runs | success | parse_fail/run | exec_fail/run | avg turns | avg latency (s) | errors |")
        out.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for sc in scenarios:
            for ad in adapters:
                rs = cells.get((sc, ad), [])
                if not rs:
                    continue
                n = len(rs)
                ok = sum(r["succeeded"] == "True" for r in rs) / n
                pf = sum(int(r["parse_failures"]) for r in rs) / n
                ef = sum(int(r["exec_failures"]) for r in rs) / n
                turns = sum(int(r["turns"]) for r in rs) / n
                lat = sum(float(r["latency_s"]) for r in rs) / n
                errs = sorted({r["error"].split(":")[0] for r in rs if r["error"]})
                err_str = ", ".join(errs) if errs else ""
                out.append(f"| {sc} | {ad} | {n} | {ok:.0%} | {pf:.2f} | {ef:.2f} | {turns:.2f} | {lat:.1f} | {err_str} |")
        out.append("")

    return "\n".join(out)


def main() -> int:
    if len(sys.argv) > 1:
        paths = [Path(arg) for arg in sys.argv[1:]]
    else:
        paths = sorted(RESULTS_DIR.glob("*.csv"))
    if not paths:
        print("No CSV files found.", file=sys.stderr)
        return 1
    print(summarize(load_rows(paths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
