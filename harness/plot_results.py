"""Generate publication-quality benchmark figures from harness/results/*.csv.

Outputs PNG figures into docs/figures/:
  - benchmark_overview.png   (Task success by suite + total parse failures)
  - rlm_scenarios.png        (Long-context RLM task success by scenario)
  - react_efficiency.png     (ReAct parse failures + average token efficiency)
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"
FIGURES_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"

ADAPTERS = ["chat", "json", "xml", "dsml"]
LABELS = {
    "chat": "ChatAdapter",
    "json": "JSONAdapter",
    "xml": "XMLAdapter",
    "dsml": "DSMLAdapter",
}
COLORS = {
    "chat": "#94A3B8",   # muted slate
    "json": "#F59E0B",   # warm amber
    "xml": "#14B8A6",    # teal
    "dsml": "#2563EB",   # vibrant cobalt blue (hero)
}


def load_all() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for name in ("rlm.csv", "react.csv", "structured.csv"):
        with (RESULTS_DIR / name).open(encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    return rows


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=10)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)


def plot_overview(rows: list[dict[str, str]]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.0), gridspec_kw={"width_ratios": [1.85, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Task success by suite
    suites = [
        ("rlm", "Long-Context RLM\n(40K–192K chars)"),
        ("react", "ReAct\n(9 scenarios)"),
        ("structured", "Structured\n(2 scenarios)"),
        ("all", "Overall\n(57 runs / adapter)"),
    ]
    x = np.arange(len(suites))
    width = 0.20

    for i, ad in enumerate(ADAPTERS):
        vals = []
        for s_key, _ in suites:
            subset = [r for r in rows if r["adapter"] == ad and (s_key == "all" or r["suite"] == s_key)]
            rate = 100.0 * sum(r["succeeded"] == "True" for r in subset) / len(subset)
            vals.append(rate)
        offset = (i - 1.5) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width * 0.88,
            label=LABELS[ad],
            color=COLORS[ad],
            edgecolor="#1E3A8A" if ad == "dsml" else "none",
            linewidth=1.1 if ad == "dsml" else 0,
        )
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 2.0,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if ad == "dsml" else "normal",
                color="#1E3A8A" if ad == "dsml" else "#334155",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([label for _, label in suites], fontsize=9.5, color="#1E293B")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Task Success (%)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax1.set_title("Task Success by Suite (deepseek-4.1-flash on LunaRoute)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    _style_axes(ax1)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=9.5)

    # Panel B: Total parse failures across all 57 runs
    order = ["json", "chat", "xml", "dsml"]
    pf_totals = [sum(int(r["parse_failures"]) for r in rows if r["adapter"] == ad) for ad in order]
    y = np.arange(len(order))
    bars2 = ax2.barh(
        y,
        pf_totals,
        height=0.55,
        color=[COLORS[ad] for ad in order],
        edgecolor=["#1E3A8A" if ad == "dsml" else "none" for ad in order],
        linewidth=1.1,
    )
    for bar, pf, ad in zip(bars2, pf_totals, order):
        note = ""
        if ad == "xml":
            note = " (masked by JSON fallback)"
        elif ad == "dsml":
            note = " (0.00 / run)"
        ax2.text(
            pf + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{pf}{note}",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold" if ad == "dsml" else "normal",
            color="#1E3A8A" if ad == "dsml" else "#334155",
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([LABELS[ad] for ad in order], fontsize=10, color="#1E293B")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 52)
    ax2.set_xlabel("Total AdapterParseErrors (57 runs)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax2.set_title("Parse Failures Across All 57 Runs", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#CBD5E1")
    ax2.spines["bottom"].set_color("#CBD5E1")
    ax2.xaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.tick_params(colors="#334155", labelsize=10)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.20, wspace=0.30)
    fig.savefig(FIGURES_DIR / "benchmark_overview.png", dpi=220, facecolor="white")
    plt.close(fig)


def plot_rlm_scenarios(rows: list[dict[str, str]]) -> None:
    rlm_rows = [r for r in rows if r["suite"] == "rlm"]
    scenarios = [
        ("rlm_code_audit", "Code Audit\n(~40K chars)"),
        ("rlm_html_audit", "HTML Catalog Audit\n(~71K chars)"),
        ("rlm_multihop_docs", "4-Hop Memo Chain\n(~109K chars)"),
        ("rlm_log_forensics", "Log Forensics\n(~192K chars)"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    fig.patch.set_facecolor("white")

    x = np.arange(len(scenarios))
    width = 0.19

    for i, ad in enumerate(ADAPTERS):
        vals = []
        pfs = []
        for sc, _ in scenarios:
            cell = [r for r in rlm_rows if r["scenario"] == sc and r["adapter"] == ad]
            vals.append(100.0 * sum(r["succeeded"] == "True" for r in cell) / len(cell))
            pfs.append(sum(int(r["parse_failures"]) for r in cell))
        offset = (i - 1.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width * 0.92,
            label=LABELS[ad],
            color=COLORS[ad],
            edgecolor="#1E3A8A" if ad == "dsml" else "none",
            linewidth=1.1 if ad == "dsml" else 0,
        )
        for bar, v, pf in zip(bars, vals, pfs):
            suffix = "*" if (pf > 0 and v == 100.0) else ""
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 2.0,
                f"{v:.0f}%{suffix}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold" if ad == "dsml" else "normal",
                color="#1E3A8A" if ad == "dsml" else "#334155",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in scenarios], fontsize=10, color="#1E293B")
    ax.set_ylim(0, 118)
    ax.set_ylabel("Task Success (% of 5 runs)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_title("Long-Context RLM Suite (dspy.RLM + LocalInterpreter on deepseek-4.1-flash)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    _style_axes(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=9.8)
    fig.text(
        0.5,
        0.015,
        "*XMLAdapter incurred 1 parse failure on rlm_code_audit, recovered via hidden JSONAdapter fallback. DSMLAdapter had 0 parse failures across all 20 runs.",
        ha="center",
        fontsize=8.5,
        color="#64748B",
        style="italic",
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.23)
    fig.savefig(FIGURES_DIR / "rlm_scenarios.png", dpi=220, facecolor="white")
    plt.close(fig)


def plot_react_efficiency(rows: list[dict[str, str]]) -> None:
    react_rows = [r for r in rows if r["suite"] == "react"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    fig.patch.set_facecolor("white")

    # Left: ReAct parse failures (27 runs per adapter)
    order = ["json", "xml", "chat", "dsml"]
    pf_counts = [sum(int(r["parse_failures"]) for r in react_rows if r["adapter"] == ad) for ad in order]
    x = np.arange(len(order))
    bars1 = ax1.bar(
        x,
        pf_counts,
        width=0.55,
        color=[COLORS[ad] for ad in order],
        edgecolor=["#1E3A8A" if ad == "dsml" else "none" for ad in order],
        linewidth=1.1,
    )
    for bar, pf, ad in zip(bars1, pf_counts, order):
        note = " (70% pass)" if ad == "json" else (" (JSON fallback)" if ad == "xml" else "")
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            pf + 0.6,
            f"{pf}{note}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold" if ad == "dsml" else "normal",
            color="#1E3A8A" if ad == "dsml" else "#334155",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([LABELS[ad] for ad in order], fontsize=9.8, color="#1E293B")
    ax1.set_ylim(0, 28)
    ax1.set_ylabel("Total Parse Failures (27 runs)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax1.set_title("ReAct Parse Failures (9 Scenarios × 3 Runs)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    _style_axes(ax1)

    # Right: Average total tokens per ReAct run (100%-passing adapters highlighted)
    tok_order = ["xml", "chat", "dsml", "json"]
    avg_toks = [
        sum(int(r["prompt_tokens"]) + int(r["completion_tokens"]) for r in react_rows if r["adapter"] == ad) / 27
        for ad in tok_order
    ]
    x2 = np.arange(len(tok_order))
    bars2 = ax2.bar(
        x2,
        avg_toks,
        width=0.55,
        color=[COLORS[ad] for ad in tok_order],
        edgecolor=["#1E3A8A" if ad == "dsml" else "none" for ad in tok_order],
        linewidth=1.1,
        hatch=["//" if ad == "json" else "" for ad in tok_order],
    )
    for bar, tok, ad in zip(bars2, avg_toks, tok_order):
        extra = "\n(-28% vs XML)" if ad == "dsml" else ("\n(70% pass)" if ad == "json" else "")
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            tok + 120,
            f"{tok:,.0f}{extra}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold" if ad == "dsml" else "normal",
            color="#1E3A8A" if ad == "dsml" else "#334155",
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([LABELS[ad] for ad in tok_order], fontsize=9.8, color="#1E293B")
    ax2.set_ylim(0, 5800)
    ax2.set_ylabel("Avg Total Tokens / Run", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax2.set_title("ReAct Token Footprint (Lower Is Cheaper)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    _style_axes(ax2)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "react_efficiency.png", dpi=220, facecolor="white")
    plt.close(fig)


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_all()
    plot_overview(rows)
    plot_rlm_scenarios(rows)
    plot_react_efficiency(rows)
    print("Generated figures in", FIGURES_DIR)
    for p in sorted(FIGURES_DIR.glob("*.png")):
        print(" -", p.name, f"({p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
