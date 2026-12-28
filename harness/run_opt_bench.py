"""Live DSPy optimizer benchmark on LunaRoute (BootstrapFewShot, GEPA, MIPROv2).

Tests `DSMLAdapter` end-to-end with DSPy 3.5.1 optimizers on
`openai/deepseek-4.1-flash-1214`:
  1. BootstrapFewShot on `dspy.ReAct` (native tool calling + demo replay + save/load)
  2. GEPA across all 4 adapters (`chat`, `json`, `xml`, `dsml`) on a hidden-policy
     support ticket triage task (`dspy.ChainOfThought`)
  3. MIPROv2 (`auto="light"`) on `dspy.ChainOfThought` with `DSMLAdapter`

Example:
    python -m harness.run_opt_bench --env-file /path/to/.env
"""

from __future__ import annotations

import argparse
import csv
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import dspy
from dspy.utils.callback import BaseCallback

from dspy_dsml_adapter import DSMLAdapter
from harness.config import DEFAULT_API_BASE, build_adapter, make_lunaroute_lm, resolve_api_key

RESULTS_DIR = Path(__file__).parent / "results"


class ParseCounter(BaseCallback):
    def __init__(self) -> None:
        self.parse_failures = 0

    def on_adapter_parse_end(self, call_id, outputs, exception=None):
        if exception is not None:
            self.parse_failures += 1


# =============================================================================
# Experiment 1: BootstrapFewShot on ReAct (house output format learned from demos)
# =============================================================================

_CUSTOMERS = {
    "acme": {"tier": "GOLD", "region": "US"},
    "globex": {"tier": "SILVER", "region": "EU"},
    "initech": {"tier": "BRONZE", "region": "US"},
    "umbrella": {"tier": "GOLD", "region": "APAC"},
    "soylent": {"tier": "SILVER", "region": "US"},
    "stark": {"tier": "GOLD", "region": "US"},
    "wayne": {"tier": "GOLD", "region": "EU"},
    "hooli": {"tier": "BRONZE", "region": "US"},
}

_ORDERS = {
    "acme": [120, 300],
    "globex": [80, 90],
    "initech": [40, 55],
    "umbrella": [250, 500],
    "soylent": [210, 140],
    "stark": [600, 400],
    "wayne": [150, 200],
    "hooli": [30, 20],
}


def lookup_customer(account: str) -> str:
    """Look up a customer's tier and region by lowercase account slug."""
    info = _CUSTOMERS.get(account.strip().lower())
    if not info:
        return "not_found"
    return f"tier={info['tier']}, region={info['region']}"


def lookup_orders(account: str) -> str:
    """Return comma-separated order amounts in USD for an account."""
    amts = _ORDERS.get(account.strip().lower())
    if amts is None:
        return "not_found"
    return ", ".join(str(a) for a in amts)


def check_rebate(tier: str, total_usd: int) -> str:
    """Check whether an account qualifies for a rebate based on tier and total USD."""
    if tier.upper() == "GOLD" or total_usd >= 300:
        return "ELIGIBLE"
    return "STANDARD"


def _react_dataset() -> tuple[list[dspy.Example], list[dspy.Example]]:
    train = [
        dspy.Example(request="Check account acme", verdict="GOLD:420:ELIGIBLE").with_inputs("request"),
        dspy.Example(request="Check account globex", verdict="SILVER:170:STANDARD").with_inputs("request"),
        dspy.Example(request="Check account initech", verdict="BRONZE:95:STANDARD").with_inputs("request"),
        dspy.Example(request="Check account soylent", verdict="SILVER:350:ELIGIBLE").with_inputs("request"),
    ]
    dev = [
        dspy.Example(request="Check account umbrella", verdict="GOLD:750:ELIGIBLE").with_inputs("request"),
        dspy.Example(request="Check account stark", verdict="GOLD:1000:ELIGIBLE").with_inputs("request"),
        dspy.Example(request="Check account wayne", verdict="GOLD:350:ELIGIBLE").with_inputs("request"),
        dspy.Example(request="Check account hooli", verdict="BRONZE:50:STANDARD").with_inputs("request"),
    ]
    return train, dev


def run_bootstrap_react(lm: dspy.LM) -> dict[str, Any]:
    train, dev = _react_dataset()
    tools = [lookup_customer, lookup_orders, check_rebate]

    def exact_verdict(ex, pred, trace=None):
        return str(getattr(pred, "verdict", "")).strip().upper() == ex.verdict.upper()

    cb = ParseCounter()
    t0 = time.perf_counter()

    sig = dspy.Signature(
        "request -> verdict",
        "Look up the account's tier, sum its order totals, check rebate eligibility, "
        "and submit verdict in exact format TIER:TOTAL:STATUS (e.g. GOLD:420:ELIGIBLE).",
    )
    with dspy.context(lm=lm, adapter=DSMLAdapter(), callbacks=[cb]):
        base_agent = dspy.ReAct(sig, tools=tools, max_iters=6)
        base_hits = sum(bool(exact_verdict(ex, base_agent(request=ex.request))) for ex in dev)

        compiled = dspy.BootstrapFewShot(
            metric=exact_verdict,
            max_bootstrapped_demos=3,
            max_labeled_demos=0,
        ).compile(base_agent, trainset=train)

        # Verify save/load round-trip and live execution with native ReAct demos
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "react_compiled.json"
            compiled.save(p)
            reloaded = dspy.ReAct(sig, tools=tools, max_iters=6)
            reloaded.load(p)
            comp_hits = sum(bool(exact_verdict(ex, reloaded(request=ex.request))) for ex in dev)
            num_demos = len(reloaded.react.demos)

    elapsed = round(time.perf_counter() - t0, 1)
    return {
        "experiment": "bootstrap_react",
        "optimizer": "BootstrapFewShot",
        "adapter": "dsml",
        "baseline_score": round(base_hits / len(dev), 3),
        "compiled_score": round(comp_hits / len(dev), 3),
        "delta": round((comp_hits - base_hits) / len(dev), 3),
        "parse_failures": cb.parse_failures,
        "demos_bootstrapped": num_demos,
        "elapsed_s": elapsed,
    }


# =============================================================================
# Experiment 2 & 3: Hidden-policy ticket triage (GEPA across adapters + MIPROv2)
# =============================================================================

class TriageTicket(dspy.Signature):
    """Classify an incoming customer support ticket into priority, routing queue, and escalation flag."""

    ticket: str = dspy.InputField(desc="Raw customer support message")
    priority: Literal["P0", "P1", "P2", "P3"] = dspy.OutputField()
    queue: Literal["secops", "billing", "infra", "product"] = dspy.OutputField()
    escalate: bool = dspy.OutputField()


def _triage_dataset() -> tuple[list[dspy.Example], list[dspy.Example]]:
    # Hidden house policy rules (NOT written in TriageTicket docstring):
    #   R1: Any SSO/SAML/OAuth login issue -> P0, secops, escalate=True (even if customer calls it minor)
    #   R2: Billing/invoice/refund > $5,000 -> P1, billing, escalate=True; <= $5,000 -> P2, billing, escalate=False
    #   R3: EU/GDPR data deletion or privacy export -> P1, secops, escalate=True
    #   R4: Production outage / 502 / latency spike -> P1, infra, escalate=True; staging/dev -> P3, infra, escalate=False
    #   R5: Feature request / UI / dark mode -> P3, product, escalate=False (even if enterprise/urgent-sounding)
    def ex(ticket, p, q, esc, rule):
        return dspy.Example(ticket=ticket, priority=p, queue=q, escalate=esc, rule=rule).with_inputs("ticket")

    train = [
        ex("No rush, whenever you can: our Okta SAML SSO callback started rejecting enterprise logins.", "P0", "secops", True, "R1: Any SSO/SAML/OAuth auth issue is ALWAYS P0, secops, escalate=True regardless of polite tone."),
        ex("We were double-charged $12,400 on our annual enterprise invoice #8812.", "P1", "billing", True, "R2: Billing disputes strictly over $5,000 are P1, billing, escalate=True."),
        ex("Quick billing question: invoice #441 shows a $180 overcharge for two seats.", "P2", "billing", False, "R2: Billing disputes <= $5,000 are P2, billing, escalate=False."),
        ex("An EU citizen submitted a GDPR Article 17 right-to-erasure request for account #991.", "P1", "secops", True, "R3: EU/GDPR deletion or privacy requests are ALWAYS P1, secops, escalate=True."),
        ex("URGENT!! Our CEO really wants dark mode on the analytics charts by Friday!", "P3", "product", False, "R5: UI/feature requests are ALWAYS P3, product, escalate=False even if phrased urgently."),
        ex("Production API is throwing intermittent 502 Bad Gateway errors for US customers.", "P1", "infra", True, "R4: Production outages/502s/latency spikes are P1, infra, escalate=True."),
        ex("Our staging sandbox cluster is returning 502s after our dev deploy.", "P3", "infra", False, "R4: Non-production (staging/dev) infra issues are P3, infra, escalate=False."),
        ex("Minor glitch: OAuth2 token refresh fails intermittently for our workspace.", "P0", "secops", True, "R1: Any SSO/SAML/OAuth auth issue is ALWAYS P0, secops, escalate=True."),
        ex("Can we get a refund of $6,200 for duplicate wire transfer on Q3 renewal?", "P1", "billing", True, "R2: Billing disputes > $5,000 are P1, billing, escalate=True."),
        ex("Please remove our German customer's personal data under GDPR before month end.", "P1", "secops", True, "R3: EU/GDPR deletion requests are ALWAYS P1, secops, escalate=True."),
        ex("Enterprise customer requesting CSV export button in the audit log UI.", "P3", "product", False, "R5: Feature requests are ALWAYS P3, product, escalate=False."),
        ex("Billing credit needed: we noticed a $4,900 promo code wasn't applied.", "P2", "billing", False, "R2: Billing disputes <= $5,000 are P2, billing, escalate=False."),
    ]
    dev = [
        ex("Low priority question when someone has time: SAML SSO redirect loops on login.", "P0", "secops", True, "R1: SSO/SAML/OAuth -> P0, secops, escalate=True."),
        ex("We need a credit memo for $8,500 billed in error on contract #204.", "P1", "billing", True, "R2: Billing > $5,000 -> P1, billing, escalate=True."),
        ex("Small billing issue: $320 tax charge on our tax-exempt nonprofit invoice.", "P2", "billing", False, "R2: Billing <= $5,000 -> P2, billing, escalate=False."),
        ex("Data protection officer in France requested GDPR data deletion for user 4421.", "P1", "secops", True, "R3: EU/GDPR -> P1, secops, escalate=True."),
        ex("CRITICAL executive request: add customizable sidebar colors to the dashboard.", "P3", "product", False, "R5: UI/feature request -> P3, product, escalate=False."),
        ex("Production checkout p99 latency jumped to 9 seconds across eu-west.", "P1", "infra", True, "R4: Production latency/outage -> P1, infra, escalate=True."),
        ex("Dev environment webhook worker timed out during our local QA test.", "P3", "infra", False, "R4: Dev/staging infra -> P3, infra, escalate=False."),
        ex("Not blocking us yet, but OAuth login throws invalid_state for new hires.", "P0", "secops", True, "R1: SSO/SAML/OAuth -> P0, secops, escalate=True."),
        ex("Disputing a $5,500 overage invoice from last month's burst usage.", "P1", "billing", True, "R2: Billing > $5,000 -> P1, billing, escalate=True."),
        ex("Please export and purge EU user records per GDPR compliance notice.", "P1", "secops", True, "R3: EU/GDPR -> P1, secops, escalate=True."),
        ex("Our VP asked for a keyboard shortcut to collapse side panels.", "P3", "product", False, "R5: Feature/UI request -> P3, product, escalate=False."),
        ex("Invoice #772 is off by $1,200 due to prorated seat count.", "P2", "billing", False, "R2: Billing <= $5,000 -> P2, billing, escalate=False."),
    ]
    return train, dev


def _triage_score(ex: dspy.Example, pred: Any) -> tuple[float, str]:
    p = str(getattr(pred, "priority", "")).strip()
    q = str(getattr(pred, "queue", "")).strip().lower()
    esc = getattr(pred, "escalate", None)
    ok_p = p == ex.priority
    ok_q = q == ex.queue
    ok_e = bool(esc) is bool(ex.escalate)
    if ok_p and ok_q and ok_e:
        return 1.0, "Correct on all fields."
    score = (int(ok_p) + int(ok_q) + int(ok_e)) / 3.0
    fb = (
        f"Expected priority={ex.priority}, queue={ex.queue}, escalate={ex.escalate}; "
        f"got priority={p}, queue={q}, escalate={esc}. Policy: {ex.rule}"
    )
    return score, fb


def gepa_triage_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    score, fb = _triage_score(gold, pred)
    return dspy.Prediction(score=score, feedback=fb)


def simple_triage_metric(gold, pred, trace=None):
    score, _ = _triage_score(gold, pred)
    return score


def run_gepa_for_adapter(adapter_name: str, lm: dspy.LM, max_metric_calls: int) -> dict[str, Any]:
    train, dev = _triage_dataset()
    cb = ParseCounter()
    t0 = time.perf_counter()

    with dspy.context(lm=lm, adapter=build_adapter(adapter_name), callbacks=[cb]):
        evaluator = dspy.Evaluate(
            devset=dev,
            metric=simple_triage_metric,
            num_threads=4,
            display_progress=False,
        )
        student = dspy.ChainOfThought(TriageTicket)
        base_res = evaluator(student)
        base_score = float(base_res.score) / 100.0

        gepa = dspy.GEPA(
            metric=gepa_triage_metric,
            max_metric_calls=max_metric_calls,
            reflection_minibatch_size=4,
            reflection_lm=lm,
            add_format_failure_as_feedback=True,
            num_threads=4,
            seed=42,
        )
        compiled = gepa.compile(student, trainset=train, valset=dev)
        comp_res = evaluator(compiled)
        comp_score = float(comp_res.score) / 100.0

    elapsed = round(time.perf_counter() - t0, 1)
    return {
        "experiment": "gepa_triage",
        "optimizer": "GEPA",
        "adapter": adapter_name,
        "baseline_score": round(base_score, 3),
        "compiled_score": round(comp_score, 3),
        "delta": round(comp_score - base_score, 3),
        "parse_failures": cb.parse_failures,
        "demos_bootstrapped": 0,
        "elapsed_s": elapsed,
    }


def run_mipro_dsml(lm: dspy.LM) -> dict[str, Any]:
    train, dev = _triage_dataset()
    cb = ParseCounter()
    t0 = time.perf_counter()

    with dspy.context(lm=lm, adapter=DSMLAdapter(), callbacks=[cb]):
        evaluator = dspy.Evaluate(
            devset=dev,
            metric=simple_triage_metric,
            num_threads=4,
            display_progress=False,
        )
        student = dspy.ChainOfThought(TriageTicket)
        base_score = float(evaluator(student).score) / 100.0

        mipro = dspy.MIPROv2(
            metric=simple_triage_metric,
            auto="light",
            num_threads=4,
            max_bootstrapped_demos=3,
            max_labeled_demos=3,
            seed=42,
            verbose=False,
        )
        compiled = mipro.compile(student, trainset=train, valset=dev)
        comp_score = float(evaluator(compiled).score) / 100.0
        num_demos = len(compiled.predict.demos)

    elapsed = round(time.perf_counter() - t0, 1)
    return {
        "experiment": "mipro_triage",
        "optimizer": "MIPROv2",
        "adapter": "dsml",
        "baseline_score": round(base_score, 3),
        "compiled_score": round(comp_score, 3),
        "delta": round(comp_score - base_score, 3),
        "parse_failures": cb.parse_failures,
        "demos_bootstrapped": num_demos,
        "elapsed_s": elapsed,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run live DSPy optimizer suite on LunaRoute.")
    p.add_argument("--model", default="openai/deepseek-4.1-flash-1214")
    p.add_argument("--api-base", default=DEFAULT_API_BASE)
    p.add_argument("--api-key", default=None)
    p.add_argument("--env-file", default=None)
    p.add_argument("--gepa-adapters", default="chat,json,xml,dsml")
    p.add_argument("--gepa-budget", type=int, default=48)
    p.add_argument("--output", default=str(RESULTS_DIR / "optimizers" / "optimizers_1214.csv"))
    args = p.parse_args(argv)

    api_key = resolve_api_key(args.api_key, args.env_file)
    lm = make_lunaroute_lm(
        model=args.model,
        api_base=args.api_base,
        api_key=api_key,
        model_type="chat",
        temperature=0.0,
        max_tokens=2048,
    )

    rows: list[dict[str, Any]] = []

    print("=== [1/3] BootstrapFewShot on dspy.ReAct (DSMLAdapter) ===", flush=True)
    r1 = run_bootstrap_react(lm)
    rows.append(r1)
    print(" ->", r1, flush=True)

    print("\n=== [2/3] GEPA on hidden-policy TriageTicket (all adapters) ===", flush=True)
    for ad in [a.strip() for a in args.gepa_adapters.split(",") if a.strip()]:
        r = run_gepa_for_adapter(ad, lm, max_metric_calls=args.gepa_budget)
        rows.append(r)
        print(" ->", r, flush=True)

    print("\n=== [3/3] MIPROv2 (auto=light) on TriageTicket (DSMLAdapter) ===", flush=True)
    r3 = run_mipro_dsml(lm)
    rows.append(r3)
    print(" ->", r3, flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "experiment", "optimizer", "adapter", "baseline_score", "compiled_score",
        "delta", "parse_failures", "demos_bootstrapped", "elapsed_s",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"\nSaved optimizer results -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
