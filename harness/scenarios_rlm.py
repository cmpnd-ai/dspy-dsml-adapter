"""Long-context RLM benchmark scenarios (60K-120K chars) with deterministic grading."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class RLMScenario:
    name: str
    signature: str
    context: str
    query: str
    check: Callable[[Any], bool]
    max_iters: int = 8
    description: str = ""


def _build_log_forensics() -> RLMScenario:
    """~85K chars of noisy mixed JSON + XML server logs.

    Task: Find the unique request_id of the 3rd event in a sequence of 3
    consecutive TIMEOUT errors for the same service in region `eu-west-2`
    occurring within 60 seconds, and report `request_id` and `total_latency_ms`
    (the sum of latencies of those 3 consecutive TIMEOUT events).
    """
    rng = random.Random(20260401)
    services = ["auth-gw", "billing-api", "search-idx", "media-cdn", "order-svc", "notify-hub"]
    regions = ["us-east-1", "us-west-2", "eu-west-2", "ap-south-1"]
    statuses = ["OK", "OK", "OK", "OK", "WARN", "TIMEOUT", "ERR_502"]

    lines: list[str] = []
    ts = 1770000000
    target_pos = 731

    # Planted ground truth: order-svc in eu-west-2 has 3 consecutive TIMEOUTs
    # within 45 seconds: latencies 4120 + 4890 + 5310 = 14320, 3rd req_id = req-eu2-77419
    planted = [
        ("req-eu2-77417", 4120, 0),
        ("req-eu2-77418", 4890, 18),
        ("req-eu2-77419", 5310, 41),
    ]

    for i in range(1150):
        ts += rng.randint(5, 45)
        if i == target_pos:
            base_t = ts
            for req_id, lat, offset in planted:
                lines.append(
                    json.dumps({
                        "ts": base_t + offset,
                        "service": "order-svc",
                        "region": "eu-west-2",
                        "status": "TIMEOUT",
                        "request_id": req_id,
                        "latency_ms": lat,
                        "detail": "<error><code>504</code><plan>retry</plan>upstream timeout</error>",
                    })
                )
            ts = base_t + 65
            continue

        svc = rng.choice(services)
        reg = rng.choice(regions)
        # Ensure noise never accidentally produces 3 consecutive TIMEOUTs in eu-west-2
        st = rng.choice(statuses)
        if reg == "eu-west-2" and st == "TIMEOUT" and (i % 2 == 0):
            st = "OK"
        lat = rng.randint(12, 950) if st != "TIMEOUT" else rng.randint(3000, 6000)
        req_id = f"req-{reg[:3]}-{10000 + i}"
        if i % 7 == 0:
            # Noisy XML / marker trap line
            lines.append(
                f"RAW_TRACE ts={ts} service={svc} region={reg} status={st} "
                f"payload=<trace><answer>FAKE-{i}</answer><code>[[ ## code ## ]]</code></trace>"
            )
        else:
            lines.append(
                json.dumps({
                    "ts": ts,
                    "service": svc,
                    "region": reg,
                    "status": st,
                    "request_id": req_id,
                    "latency_ms": lat,
                    "msg": f"handled {svc} op={rng.choice(['get','put','sync'])}",
                })
            )

    context = "\n".join(lines)
    return RLMScenario(
        name="rlm_log_forensics",
        signature="context, query -> request_id: str, total_latency_ms: int",
        context=context,
        query=(
            "The context contains server logs (mostly one JSON object per line, plus occasional "
            "RAW_TRACE lines). Find the ONLY service in region 'eu-west-2' that has 3 consecutive "
            "JSON log entries (for that service+region, ignoring other services/regions) with "
            "status == 'TIMEOUT' where the time span from the 1st to the 3rd event is <= 60 seconds. "
            "Return the `request_id` of the 3rd event in that burst and `total_latency_ms` "
            "(the integer sum of `latency_ms` across those 3 events)."
        ),
        check=lambda pred: (
            str(getattr(pred, "request_id", "")).strip() == "req-eu2-77419"
            and int(getattr(pred, "total_latency_ms", -1)) == 14320
        ),
        max_iters=8,
        description=f"~{len(context)//1000}K char noisy JSON/XML log forensics",
    )


def _build_html_audit() -> RLMScenario:
    """~95K chars of HTML product cards with embedded XML/marker traps.

    Stresses writing Python HTML/XML/regex parsing code containing `<code>`,
    `</answer>`, quotes, and backslashes.
    """
    rng = random.Random(20260402)
    categories = ["optics", "audio", "camping", "cycling", "kitchen"]
    adjectives = ["compact", "durable", "lightweight", "rugged", "ergonomic", "precision"]
    nouns = ["monocular", "lens", "tripod", "lantern", "beacon", "scope", "sensor", "module"]

    # Planted exact top-3 matching items in optics, in_stock=true, rating>=4.7, "waterproof" in desc:
    # Prices: 149.50, 219.00, 284.25 -> sum = 652.75
    planted_idx = {
        41: ("OPT-4401", "optics", 284.25, 4.8, True, "Precision waterproof field monocular with nitrogen purge."),
        118: ("OPT-1192", "optics", 149.50, 4.9, True, "Compact WATERPROOF pocket binoculars for wet trails."),
        173: ("OPT-8820", "optics", 219.00, 4.7, True, "Rugged waterproof spotting lens with anti-fog coat."),
        # Decoys:
        62: ("OPT-5500", "optics", 99.00, 4.6, True, "Budget waterproof lens (rating too low: 4.6)."),
        95: ("OPT-6600", "optics", 120.00, 4.9, False, "Out-of-stock waterproof scope."),
        151: ("OPT-7700", "optics", 310.00, 4.9, True, "Expensive waterproof observatory scope (4th cheapest)."),
    }

    cards: list[str] = []
    for i in range(220):
        if i in planted_idx:
            sku, cat, price, rating, in_stock, desc = planted_idx[i]
        else:
            cat = rng.choice(categories)
            sku = f"{cat[:3].upper()}-{2000 + i}"
            price = round(rng.uniform(25.0, 490.0), 2)
            rating = round(rng.uniform(3.2, 4.9), 1)
            in_stock = rng.random() > 0.25
            # Never accidentally match all 4 criteria in optics
            if cat == "optics":
                desc = f"{rng.choice(adjectives).title()} {rng.choice(nouns)} for studio use, weather-resistant shell."
            else:
                wp = "waterproof " if rng.random() > 0.5 else ""
                desc = f"{rng.choice(adjectives).title()} {wp}{rng.choice(nouns)} built for daily reliability."

        stock_str = "true" if in_stock else "false"
        card = (
            f'<div class="product-card" data-category="{cat}" data-in-stock="{stock_str}">\n'
            f"  <!-- [[ ## answer ## ]] <plan>decoy</plan> -->\n"
            f"  <h3><code>{sku}</code> — {cat.title()} Item #{i}</h3>\n"
            f'  <span class="price">${price:.2f}</span>\n'
            f'  <span class="rating">{rating:.1f}</span>\n'
            f'  <p class="desc">{desc}</p>\n'
            f"</div>"
        )
        cards.append(card)

    context = "\n".join(cards)
    expected_skus = ["OPT-1192", "OPT-8820", "OPT-4401"]

    def _check(pred: Any) -> bool:
        skus = getattr(pred, "top_skus", None)
        total = getattr(pred, "total_price", None)
        if not isinstance(skus, list):
            return False
        norm = [str(s).strip() for s in skus]
        try:
            total_f = round(float(total), 2)
        except (TypeError, ValueError):
            return False
        return norm == expected_skus and abs(total_f - 652.75) < 0.01

    return RLMScenario(
        name="rlm_html_audit",
        signature="context, query -> top_skus: list[str], total_price: float",
        context=context,
        query=(
            "Parse all `<div class=\"product-card\">` entries in `context`. Filter for items where "
            "`data-category=\"optics\"`, `data-in-stock=\"true\"`, numeric rating >= 4.7, and the "
            "`<p class=\"desc\">` text contains the word `waterproof` (case-insensitive). "
            "Sort matching items by price ascending, take the 3 cheapest, and return their SKUs "
            "(from `<code>...</code>`) in ascending price order as `top_skus`, plus the sum of "
            "those 3 prices rounded to 2 decimal places as `total_price`."
        ),
        check=_check,
        max_iters=8,
        description=f"~{len(context)//1000}K char HTML catalog with XML/marker traps",
    )


def _build_multihop_docs() -> RLMScenario:
    """~110K chars across 80 interlinked corporate memos & incident reports.

    4-hop chain hidden across non-adjacent documents:
      INC-4821 -> Project CODENAME 'ALBATROSS-9' (doc 14)
      ALBATROSS-9 -> Lead Engineer 'Nadia Kovacs' (doc 53)
      Nadia Kovacs -> Cost Center 'CC-88412' (doc 29)
      CC-88412 -> Approved Remediation Budget $487,500 signed by VP 'Marcus Thorne' (doc 71)
    """
    rng = random.Random(20260403)
    filler_sentences = [
        "Quarterly infrastructure reviews indicate steady throughput across regional clusters.",
        "Teams should update runbooks prior to the upcoming maintenance window on Friday.",
        "Procurement reminded engineering leads to archive vendor invoices before quarter close.",
        "Telemetry retention policies remain unchanged at ninety days for non-production nodes.",
        "Cross-functional standups moved to Tuesday mornings to accommodate European offices.",
        "Security audits confirmed all staging certificates rotated cleanly without downtime.",
        "Capacity planning forecasts moderate growth in archival object storage next half.",
        "Regional failover drills completed within target recovery time objectives.",
    ]
    codenames = ["FALCON-3", "ORION-7", "BOREAL-2", "ZEPHYR-5", "KESTREL-4", "TITAN-8"]
    engineers = ["Devon Park", "Priya Nair", "Tomasz Zielinski", "Hannah Brooks", "Kenji Sato"]
    vps = ["Elena Rostova", "Garrett Vance", "Sonia Patel", "Arthur Pendelton"]

    docs: list[str] = []
    for i in range(80):
        body = " ".join(rng.choices(filler_sentences, k=14))
        extra = (
            f" Reference note: incident INC-{4000 + i * 11} was linked to {rng.choice(codenames)} "
            f"(lead {rng.choice(engineers)}, cost center CC-{50000 + i * 37}, "
            f"estimate ${rng.randint(50, 900) * 1000:,}, reviewer {rng.choice(vps)})."
        )
        if i == 14:
            special = (
                " [CRITICAL INCIDENT RECORD] Incident ID INC-4821 triggered an emergency review "
                "and was formally assigned to remediation initiative codename ALBATROSS-9."
            )
        elif i == 53:
            special = (
                " [STAFFING UPDATE] Effective immediately, Project ALBATROSS-9 is led by "
                "Principal Engineer Nadia Kovacs, taking over all engineering sign-offs."
            )
        elif i == 29:
            special = (
                " [FINANCE ALLOCATION] All remediation expenses authorized by Nadia Kovacs "
                "must be billed exclusively under Cost Center CC-88412."
            )
        elif i == 71:
            special = (
                " [EXECUTIVE SIGN-OFF] Cost Center CC-88412 received final approved remediation "
                "budget of $487,500 USD, countersigned by VP Marcus Thorne."
            )
        else:
            special = ""

        doc = f"=== DOCUMENT {i + 1:02d} (MEMO-2026-{i + 100}) ===\n{body}{extra}{special}\n"
        docs.append(doc)

    context = "\n".join(docs)

    def _check(pred: Any) -> bool:
        vp = str(getattr(pred, "signing_vp", "")).strip().lower()
        try:
            budget = int(getattr(pred, "approved_budget_usd", -1))
        except (TypeError, ValueError):
            return False
        return "marcus thorne" in vp and budget == 487500

    return RLMScenario(
        name="rlm_multihop_docs",
        signature="context, query -> approved_budget_usd: int, signing_vp: str",
        context=context,
        query=(
            "Trace the 4-hop reference chain starting from Incident ID `INC-4821` across the "
            "80 memos in `context`: INC-4821 -> project codename -> lead engineer -> cost center -> "
            "final approved remediation budget and signing VP. Return `approved_budget_usd` as an "
            "integer (e.g. 123456) and `signing_vp` as the VP's full name."
        ),
        check=_check,
        max_iters=8,
        description=f"~{len(context)//1000}K char 4-hop needle chain across 80 memos",
    )


def _build_code_audit() -> RLMScenario:
    """~65K chars of synthetic multi-file Python repository dump.

    Task: Find the exact filename and function name containing an unparameterized
    SQL f-string interpolating `user_input` (amid safe parameterized queries
    and decoy comments/docstrings).
    """
    rng = random.Random(20260404)
    modules = [
        "app/auth/tokens.py", "app/auth/sessions.py", "app/auth/rbac.py",
        "app/billing/invoices.py", "app/billing/stripe_hook.py", "app/billing/ledger.py",
        "app/catalog/products.py", "app/catalog/pricing.py", "app/catalog/search.py",
        "app/orders/checkout.py", "app/orders/refunds.py", "app/orders/fulfillment.py",
        "app/reports/export.py", "app/reports/daily.py", "app/reports/audit_query.py",
        "app/users/profiles.py", "app/users/settings.py", "app/users/invites.py",
        "app/webhooks/dispatch.py", "app/webhooks/verify.py",
    ]

    files: list[str] = []
    for idx, path in enumerate(modules):
        funcs: list[str] = [f"# === FILE: {path} ===", "import re", "import sqlite3", ""]
        for f_i in range(6):
            fname = f"handle_{path.split('/')[-1][:-3]}_{f_i}"
            # Safe parameterized SQL + regexes + quotes + XML strings
            funcs.append(
                f"def {fname}(conn, user_input: str) -> list:\n"
                f'    """Safe query helper; note: never do f"SELECT ... {{user_input}}"!"""\n'
                f'    cleaned = re.sub(r"[^\\w\\-@.]", "", user_input)\n'
                f'    tag = f"<code>{{cleaned}}</code>"\n'
                f'    cur = conn.execute("SELECT id, name FROM records WHERE key = ?", (cleaned,))\n'
                f"    return cur.fetchall()\n"
            )
            if path == "app/reports/audit_query.py" and f_i == 3:
                # Planted real vulnerability (actual executable f-string SQL with user_input)
                funcs.append(
                    "def fetch_legacy_audit_rows(conn, user_input: str) -> list:\n"
                    '    """Legacy report loader."""\n'
                    '    sql = f"SELECT id, payload FROM audit_log WHERE actor = \'{user_input}\' ORDER BY id DESC"\n'
                    "    cur = conn.execute(sql)\n"
                    "    return cur.fetchall()\n"
                )
        files.append("\n".join(funcs))

    context = "\n\n".join(files)

    def _check(pred: Any) -> bool:
        fp = str(getattr(pred, "file_path", "")).strip()
        fn = str(getattr(pred, "function_name", "")).strip()
        return fp.endswith("app/reports/audit_query.py") and fn == "fetch_legacy_audit_rows"

    return RLMScenario(
        name="rlm_code_audit",
        signature="context, query -> file_path: str, function_name: str",
        context=context,
        query=(
            "The context is a concatenated Python codebase with `# === FILE: <path> ===` headers. "
            "Many functions have docstrings warning against SQL f-strings, and use safe `?` "
            "parameterized queries. Exactly ONE function actually executes an unparameterized SQL "
            "query built with a Python f-string interpolating `user_input` in real code (not in a "
            "comment or docstring). Find and return its exact `file_path` and `function_name`."
        ),
        check=_check,
        max_iters=8,
        description=f"~{len(context)//1000}K char multi-file Python AST/SQL vulnerability audit",
    )


def _build_semantic_triage() -> RLMScenario:
    """~175K chars of 90 customer incident reports requiring semantic sub-LLM
    classification (`llm_query` / `llm_query_batched`).

    Exactly 4 reports describe a *silent data-integrity / data-loss* defect
    where an API returned HTTP 200 / success while quietly dropping, truncating,
    or overwriting customer records — phrased completely differently without
    using the literal keywords "silent", "corrupt", or "data loss".
    """
    rng = random.Random(20260405)
    normal_templates = [
        "Customers in {region} saw elevated p99 latency ({ms}ms) on the dashboard endpoint after the afternoon deploy. Requests eventually returned accurate totals with no missing records.",
        "The SSO login button failed to render on Safari 18 due to a CSS flexbox regression. Users received a clear error banner and could sign in on Chrome.",
        "Monthly PDF invoices showed the old company logo in the header. All line-item amounts, taxes, and customer addresses matched the ledger.",
        "Webhook delivery to {region} endpoints timed out after 30s and returned HTTP 504; our retry queue re-delivered every event once connectivity recovered.",
        "Search autocomplete returned 429 rate-limit errors during the marketing campaign spike. Clients retried with backoff and received complete responses.",
        "Export CSV download took 45 seconds instead of 5 seconds for accounts with over 50k rows, though the exported file checksum matched the database.",
        "Dark mode contrast on the billing settings page failed WCAG AA checks; design opened a follow-up ticket to darken the border tokens.",
        "Audit log pagination returned HTTP 400 when page_size exceeded 500; documented cap is 250 and the error response explained the limit.",
    ]
    regions = ["us-east", "eu-central", "ap-northeast", "sa-east", "ca-central"]

    # 4 planted semantic silent-data-integrity incidents (no keyword giveaway!)
    planted = {
        11: (
            "INC-7012",
            "After upgrading the profile importer, batch uploads returned 200 OK and marked jobs green, "
            "yet every phone number past the first 10 digits was quietly cut off before hitting Postgres. "
            "No exception or warning appeared in client logs.",
        ),
        37: (
            "INC-7038",
            "The overnight ledger reconciliation job reported status=SUCCESS with zero errors, "
            "but when two currencies shared a timestamp it overwrote the euro entry with the yen figure "
            "and discarded the original row.",
        ),
        58: (
            "INC-7059",
            "Bulk tag updates responded with HTTP 200 and an updated=true payload, however any item "
            "beyond index 100 in the request array was dropped on the floor without failing the call.",
        ),
        79: (
            "INC-7080",
            "Saving a draft contract displayed the green 'All changes saved' toast, yet attachments "
            "larger than 2MB were replaced with zero-byte placeholders in object storage.",
        ),
    }

    filler_tail = (
        " Engineering triage notes: on-call acknowledged pager within 4 minutes, verified cluster CPU "
        "and memory graphs stayed below 65%, checked recent feature-flag flips across staging and prod, "
        "and posted an update in #ops-triage with links to Grafana panels and deployment commit hashes."
    )

    reports: list[str] = []
    for i in range(90):
        if i in planted:
            inc_id, summary = planted[i]
        else:
            inc_id = f"INC-{7001 + i}"
            tpl = rng.choice(normal_templates)
            summary = tpl.format(region=rng.choice(regions), ms=rng.randint(850, 4200))
        extra = " ".join(
            f"Check #{k}: service={rng.choice(['api','web','worker','edge'])} region={rng.choice(regions)} status=reviewed."
            for k in range(18)
        )
        reports.append(
            f"--- REPORT {inc_id} (2026-11-{(i % 28) + 1:02d}) ---\n"
            f"Summary: {summary}\n"
            f"Details:{filler_tail} {extra}\n"
        )

    context = "\n".join(reports)
    expected = ["INC-7012", "INC-7038", "INC-7059", "INC-7080"]

    def _check(pred: Any) -> bool:
        ids = getattr(pred, "incident_ids", None)
        if not isinstance(ids, list):
            return False
        norm = sorted(str(x).strip().upper() for x in ids)
        return norm == expected

    return RLMScenario(
        name="rlm_semantic_triage",
        signature="context, query -> incident_ids: list[str]",
        context=context,
        query=(
            "The context contains 90 customer incident reports (`INC-7001` through `INC-7090`). "
            "Find ALL reports describing a silent data-integrity or silent data-loss bug — meaning "
            "the system reported success (e.g. HTTP 200, green toast, status=SUCCESS) while quietly "
            "truncating, dropping, zeroing out, or overwriting user data without raising an error. "
            "Note that these reports do NOT use the words 'silent' or 'corruption', so you should "
            "chunk the reports and use `llm_query_batched` for semantic triage. "
            "Return the sorted list of matching incident IDs as `incident_ids`."
        ),
        check=_check,
        max_iters=8,
        description=f"~{len(context)//1000}K char semantic incident triage requiring llm_query_batched",
    )


def _build_policy_synthesis() -> RLMScenario:
    """~150K chars of 60 regional compliance memos with natural-language
    superseding amendments affecting APAC telemetry retention."""
    rng = random.Random(20260406)
    filler_topics = [
        "Vendor onboarding questionnaires must be renewed every 24 months by Legal Operations.",
        "Physical badge access logs for EMEA headquarters are archived under standard building guidelines.",
        "Developer laptops must enable full-disk encryption and automatic screen lock after 5 minutes.",
        "North America customer support recordings follow the standard 90-day quality assurance window.",
        "Quarterly penetration testing summaries are distributed to the security steering committee.",
        "Staging environments may never mount production object-storage buckets under any circumstance.",
        "Third-party subprocessor lists are published thirty days prior to contract activation.",
    ]

    # Planted chain of natural-language APAC telemetry retention rules:
    # Memo 08 (2025-02-10): baseline APAC telemetry retention = 180 days
    # Memo 27 (2025-09-18): lowers APAC telemetry retention to 90 days
    # Memo 49 (2026-06-03): supersedes all prior APAC telemetry rules -> 45 days (POL-2026-049)
    # Decoy Memo 54 (2026-08-12): mentions APAC *billing* (not telemetry!) retention = 365 days
    special_memos = {
        8: (
            "POL-2025-008",
            "2025-02-10",
            "APAC Telemetry Retention Baseline: All telemetry logs originating from Asia-Pacific "
            "(APAC) clusters shall be retained for one hundred eighty (180) days from ingestion.",
        ),
        27: (
            "POL-2025-027",
            "2025-09-18",
            "APAC Telemetry Amendment: Effective immediately, this directive replaces the February "
            "2025 baseline and reduces Asia-Pacific (APAC) telemetry log retention to ninety (90) days.",
        ),
        49: (
            "POL-2026-049",
            "2026-06-03",
            "Superseding APAC Telemetry Order: Notwithstanding any earlier retention schedules "
            "issued in 2025, all APAC telemetry event logs must be purged after exactly forty-five "
            "(45) days. All prior APAC telemetry retention policies are hereby superseded.",
        ),
        54: (
            "POL-2026-054",
            "2026-08-12",
            "APAC Statutory Billing Archive: Financial invoices and tax receipts for APAC customers "
            "must be preserved for 365 days. This rule applies strictly to billing records and does "
            "not alter engineering telemetry retention schedules.",
        ),
    }

    memos: list[str] = []
    for i in range(60):
        body = " ".join(rng.choices(filler_topics, k=26))
        if i in special_memos:
            mid, date_str, clause = special_memos[i]
        else:
            mid = f"POL-2025-{100 + i}"
            date_str = f"2025-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}"
            clause = f"General Governance Note ({mid}): Regional teams should confirm annual policy attestations."
        memos.append(f"=== POLICY {mid} (Effective {date_str}) ===\n{body}\n{clause}\n")

    context = "\n".join(memos)

    def _check(pred: Any) -> bool:
        try:
            days = int(getattr(pred, "retention_days", -1))
        except (TypeError, ValueError):
            return False
        memo_id = str(getattr(pred, "superseding_memo_id", "")).strip().upper()
        return days == 45 and memo_id == "POL-2026-049"

    return RLMScenario(
        name="rlm_policy_synthesis",
        signature="context, query -> retention_days: int, superseding_memo_id: str",
        context=context,
        query=(
            "The context contains 60 governance policy memos. Determine the CURRENT effective "
            "retention period (in integer days) for APAC engineering telemetry logs after accounting "
            "for all superseding amendments (ignore non-telemetry rules such as billing/invoices). "
            "Use Python + `llm_query` to interpret the relevant memos accurately. "
            "Return `retention_days` (int) and `superseding_memo_id` (e.g. 'POL-2026-XXX')."
        ),
        check=_check,
        max_iters=8,
        description=f"~{len(context)//1000}K char policy amendment synthesis using llm_query",
    )


RLM_SCENARIOS: dict[str, RLMScenario] = {
    "rlm_logs": _build_log_forensics(),
    "rlm_html": _build_html_audit(),
    "rlm_multihop": _build_multihop_docs(),
    "rlm_code": _build_code_audit(),
    "rlm_semantic": _build_semantic_triage(),
    "rlm_policy": _build_policy_synthesis(),
}
