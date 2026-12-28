"""Generate publication-quality benchmark figures from harness/results/*.csv.

Supports single-model or multi-model CSV sets and outputs PNG figures into
docs/figures/:
  - benchmark_overview.png   (Task success by suite + total parse failures)
  - rlm_scenarios.png        (6 long-context RLM scenarios + latency/token savings)
  - react_efficiency.png     (ReAct parse failures + token footprint)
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
    for path in sorted(RESULTS_DIR.glob("*.csv")):
        with path.open(encoding="utf-8") as f:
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
    n_per_adapter = len([r for r in rows if r["adapter"] == "dsml"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.0), gridspec_kw={"width_ratios": [1.85, 1.0]})
    fig.patch.set_facecolor("white")

    suites = [
        ("rlm", "Long-Context RLM\n(6 tasks, 40K–192K)"),
        ("react", "ReAct\n(9 scenarios)"),
        ("structured", "Structured\n(2 scenarios)"),
        ("all", f"Overall\n({n_per_adapter} runs / adapter)"),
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
    ax1.set_title(
        "Task Success Across deepseek-4.1-flash & 4.1-flash-1214 (408 Runs)",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    _style_axes(ax1)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=9.5)

    # Panel B: Total parse failures
    order = ["json", "chat", "xml", "dsml"]
    pf_totals = [sum(int(r["parse_failures"]) for r in rows if r["adapter"] == ad) for ad in order]
    max_pf = max(pf_totals) if pf_totals else 10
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
            pf + max_pf * 0.02,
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
    ax2.set_xlim(0, max_pf * 1.25)
    ax2.set_xlabel(f"Total AdapterParseErrors ({n_per_adapter} runs)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax2.set_title(f"Parse Failures Across All {n_per_adapter} Runs", fontsize=11.3, fontweight="bold", color="#0F172A", pad=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#CBD5E1")
    ax2.spines["bottom"].set_color("#CBD5E1")
    ax2.xaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.tick_params(colors="#334155", labelsize=10)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.20, wspace=0.28)
    fig.savefig(FIGURES_DIR / "benchmark_overview.png", dpi=220, facecolor="white")
    plt.close(fig)


def plot_rlm_scenarios(rows: list[dict[str, str]]) -> None:
    rlm_rows = [r for r in rows if r["suite"] == "rlm"]
    scenarios = [
        ("rlm_code_audit", "Code Audit\n(40K)"),
        ("rlm_html_audit", "HTML Audit\n(71K)"),
        ("rlm_multihop_docs", "4-Hop Memos\n(109K)"),
        ("rlm_policy_synthesis", "Policy Synth*\n(145K, sub-LM)"),
        ("rlm_semantic_triage", "Semantic Triage*\n(175K, sub-LM)"),
        ("rlm_log_forensics", "Log Forensics\n(192K)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.1), gridspec_kw={"width_ratios": [2.35, 1.0]})
    fig.patch.set_facecolor("white")

    x = np.arange(len(scenarios))
    width = 0.20

    for i, ad in enumerate(ADAPTERS):
        vals = []
        pfs = []
        for sc, _ in scenarios:
            cell = [r for r in rlm_rows if r["scenario"] == sc and r["adapter"] == ad]
            vals.append(100.0 * sum(r["succeeded"] == "True" for r in cell) / len(cell))
            pfs.append(sum(int(r["parse_failures"]) for r in cell))
        offset = (i - 1.5) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width * 0.84,
            label=LABELS[ad],
            color=COLORS[ad],
            edgecolor="#1E3A8A" if ad == "dsml" else "none",
            linewidth=1.1 if ad == "dsml" else 0,
        )
        for bar, v, pf in zip(bars, vals, pfs):
            suffix = "†" if (pf > 0 and v == 100.0) else ""
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 2.0,
                f"{v:.0f}%{suffix}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold" if ad == "dsml" else "normal",
                color="#1E3A8A" if ad == "dsml" else "#334155",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([label for _, label in scenarios], fontsize=8.8, color="#1E293B")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Task Success (% of 6 runs)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax1.set_title("Long-Context RLM Suite (Both Models Combined, 144 Runs)", fontsize=11.3, fontweight="bold", color="#0F172A", pad=12)
    _style_axes(ax1)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=4, fontsize=9.5)

    # Panel B: Latency comparison for the two 100%-passing adapters (XML vs DSML) by model
    models = [
        ("openai/deepseek-4.1-flash", "4.1-flash"),
        ("openai/deepseek-4.1-flash-1214", "4.1-flash-1214"),
    ]
    x2 = np.arange(len(models))
    w2 = 0.30
    for idx, ad in enumerate(["xml", "dsml"]):
        lats = []
        for m_id, _ in models:
            sub = [r for r in rlm_rows if r["adapter"] == ad and r["model"] == m_id]
            lats.append(sum(float(r["latency_s"]) for r in sub) / len(sub))
        bars = ax2.bar(
            x2 + (idx - 0.5) * w2,
            lats,
            w2 * 0.9,
            label=LABELS[ad],
            color=COLORS[ad],
            edgecolor="#1E3A8A" if ad == "dsml" else "none",
            linewidth=1.1 if ad == "dsml" else 0,
        )
        for bar, val in zip(bars, lats):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.4,
                f"{val:.1f}s",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold" if ad == "dsml" else "normal",
                color="#1E3A8A" if ad == "dsml" else "#334155",
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in models], fontsize=9.8, color="#1E293B")
    ax2.set_ylim(0, 22)
    ax2.set_ylabel("Avg RLM Latency (s)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax2.set_title("RLM Latency: XML vs DSML (100% Pass)", fontsize=11.3, fontweight="bold", color="#0F172A", pad=12)
    _style_axes(ax2)
    ax2.legend(frameon=False, loc="upper left", fontsize=9.0)

    fig.text(
        0.5,
        0.015,
        "*Sub-LLM tasks require llm_query / llm_query_batched.  †XMLAdapter had 3 RLM parse failures recovered via hidden JSON fallback; DSMLAdapter had 0.",
        ha="center",
        fontsize=8.3,
        color="#64748B",
        style="italic",
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.23, wspace=0.24)
    fig.savefig(FIGURES_DIR / "rlm_scenarios.png", dpi=220, facecolor="white")
    plt.close(fig)


def plot_react_efficiency(rows: list[dict[str, str]]) -> None:
    react_rows = [r for r in rows if r["suite"] == "react"]
    n_per_ad = len([r for r in react_rows if r["adapter"] == "dsml"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))
    fig.patch.set_facecolor("white")

    # Left: ReAct parse failures
    order = ["json", "xml", "chat", "dsml"]
    pf_counts = [sum(int(r["parse_failures"]) for r in react_rows if r["adapter"] == ad) for ad in order]
    max_pf = max(pf_counts) if pf_counts else 10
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
        note = " (63% pass)" if ad == "json" else (" (JSON fallback)" if ad == "xml" else "")
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            pf + max_pf * 0.025,
            f"{pf}{note}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold" if ad == "dsml" else "normal",
            color="#1E3A8A" if ad == "dsml" else "#334155",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([LABELS[ad] for ad in order], fontsize=9.8, color="#1E293B")
    ax1.set_ylim(0, max_pf * 1.22)
    ax1.set_ylabel(f"Total Parse Failures ({n_per_ad} runs)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax1.set_title(f"ReAct Parse Failures (9 Scenarios × 2 Models)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    _style_axes(ax1)

    # Right: Average total tokens per ReAct run
    tok_order = ["xml", "chat", "dsml", "json"]
    avg_toks = [
        sum(int(r["prompt_tokens"]) + int(r["completion_tokens"]) for r in react_rows if r["adapter"] == ad) / n_per_ad
        for ad in tok_order
    ]
    xml_tok = avg_toks[0]
    dsml_tok = avg_toks[2]
    pct_less = round(100.0 * (1.0 - dsml_tok / xml_tok))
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
        extra = f"\n(-{pct_less}% vs XML)" if ad == "dsml" else ("\n(63% pass)" if ad == "json" else "")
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
    ax2.set_ylim(0, max(avg_toks) * 1.25)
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
