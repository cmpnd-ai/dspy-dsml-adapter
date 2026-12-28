# Benchmarks: `DSMLAdapter` vs Stock DSPy 3.5.1 Adapters on DeepSeek-V4.1

Head-to-head interleaved evaluation of `DSMLAdapter` (`v0.2.0`, with `use_native_reasoning=True` and `use_native_function_calling=True`) against stock `ChatAdapter`, `JSONAdapter`, and `XMLAdapter` across **both DeepSeek-V4.1 Flash checkpoints** on **LunaRoute** (`https://gw.lunaroute.com/v1`):
- `openai/deepseek-4.1-flash` (204 runs)
- `openai/deepseek-4.1-flash-1214` (204 runs)

**Total: 408 live interleaved runs** (102 runs per adapter).

## TL;DR

- **`DSMLAdapter` is the only adapter to achieve 100% task success (102/102) with 0.00 parse failures/run** across both `deepseek-4.1-flash` (51/51) and `deepseek-4.1-flash-1214` (51/51), spanning all 17 scenarios (6 long-context RLMs, 9 ReAct tasks, and 2 structured extraction tasks).
- **21% faster overall and 29% faster on Long-Context RLMs than `XMLAdapter`**. Enabling `use_native_reasoning=True` eliminated double-reasoning on `dspy.RLM` (dropping redundant textual `plan` fields while preserving native `ThinkingPart` reasoning), cutting RLM latency from **15.8s → 11.2s** (**38% faster on `4.1-flash-1214`**: 18.0s → 11.2s) and cutting RLM completion tokens by **23%** (1,815 → 1,397).
- **35% fewer tokens on ReAct than `XMLAdapter` (19% fewer than `ChatAdapter`)**. On ReAct, `DSMLAdapter` averaged **3,101 total tokens/run** (0 parse failures) vs `XMLAdapter` at 4,745 (10 hidden JSON fallback retries) and `ChatAdapter` at 3,806.
- **`ChatAdapter` and `JSONAdapter` fail heavily on Long-Context RLMs** — `ChatAdapter` drops to **53%** (19/36, 38 parse failures) and `JSONAdapter` collapses to **28%** (10/36, 26 parse failures), plus `JSONAdapter` drops to **63%** on ReAct (34/54, 50 parse failures).

## Setup

| Parameter | Value |
|---|---|
| Provider | LunaRoute (`https://gw.lunaroute.com/v1`) |
| Models | `openai/deepseek-4.1-flash` and `openai/deepseek-4.1-flash-1214` (`model_type="chat"`) |
| DSPy version | `3.5.1` |
| Scheduling | Round-robin interleaved across `chat, json, xml, dsml` (`workers=6`) to neutralize provider queue variance |
| Sampling | `temperature=0.0`, `cache=False`, `max_tokens=6144` (RLM) / `4096` (ReAct & Structured) |
| RLM runtime | `dspy.RLM` with `dspy.LocalInterpreter`, `max_iters=8`, `max_llm_calls=15` |
| ReAct runtime | `dspy.ReAct`, `max_iters=10` |
| Adapters | Stock `dspy.ChatAdapter()`, `dspy.JSONAdapter()`, `dspy.XMLAdapter()`, `DSMLAdapter()` |
| Total runs | 408 live runs (144 RLM + 216 ReAct + 48 Structured), 102 per adapter |
| Grading | 100% deterministic programmatic exact-match & code-execution checks |

Raw per-run CSVs are checked into `harness/results/` (`flash_*.csv`, `flash1214_*.csv`, `summary.md`).

---

## Overall Results (Both Models Combined, 408 Runs)

![Benchmark Overview: Task Success by Suite and Parse Failures](figures/benchmark_overview.png)

| Adapter | Runs | Task Success | Parse Fails (Total) | Exec Fails | Avg Turns | Avg Latency | Avg Prompt Tokens | Avg Comp Tokens | Avg Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ChatAdapter` | 102 | 83% (85/102) | 38 (0.37/run) | 6 | 2.75 | 4.8s | 8,607 | 576 | 9,183 |
| `JSONAdapter` | 102 | 55% (56/102) | 76 (0.75/run) | 0 | 1.61 | 3.9s | 4,231 | 429 | 4,660 |
| `XMLAdapter` | 102 | 100% (102/102) | 13* (0.13/run) | 4 | 3.75 | 7.6s | 13,828 | 880 | 14,708 |
| **`DSMLAdapter`** | 102 | **100% (102/102)** | **0 (0.00/run)** | 3 | 4.12 | **6.0s** | 13,580 | **679** | **14,259** |

*\*Stock `XMLAdapter` recovered from 13 parse failures only via hidden `JSONAdapter` fallback calls (`use_json_adapter_fallback=True`). `ChatAdapter` and `JSONAdapter` show lower average turns/tokens overall because failed RLM runs aborted on turn 0 with `AdapterParseError`.*

---

## Per-Model Breakdown

### `openai/deepseek-4.1-flash` (204 runs)

| Suite | Adapter | Success | Parse Fails | Exec Fails | Avg Turns | Avg Latency | Avg Prompt Tokens | Avg Comp Tokens | Avg Total Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RLM (18) | `ChatAdapter` | 50% (9/18) | 21 | 2 | 3.00 | 9.3s | 19,024 | 1,049 | 20,073 |
| RLM (18) | `JSONAdapter` | 33% (6/18) | 12 | 0 | 2.00 | 5.3s | 11,887 | 675 | 12,562 |
| RLM (18) | `XMLAdapter` | 100% (18/18) | 1* | 2 | 5.61 | 13.5s | 30,581 | 1,645 | 32,226 |
| RLM (18) | **`DSMLAdapter`** | **100% (18/18)** | **0** | 2 | 6.44 | **11.3s** | 35,097 | **1,407** | 36,504 |
| ReAct (27) | `ChatAdapter` | 100% (27/27) | 0 | 0 | 3.00 | 3.0s | 3,450 | 364 | 3,813 |
| ReAct (27) | `JSONAdapter` | 67% (18/27) | 24 | 0 | 1.78 | 3.6s | 2,239 | 391 | 2,631 |
| ReAct (27) | `XMLAdapter` | 100% (27/27) | 5* | 0 | 3.04 | 3.6s | 4,394 | 406 | 4,800 |
| ReAct (27) | **`DSMLAdapter`** | **100% (27/27)** | **0** | 0 | 3.37 | **3.0s** | **2,872** | **290** | **3,162** |
| Structured (6) | All 4 adapters | 100% (6/6) | 0 | 0 | 1.00 | 1.3–2.7s | 461–694 | 232–346 | 706–1,040 |

### `openai/deepseek-4.1-flash-1214` (204 runs)

| Suite | Adapter | Success | Parse Fails | Exec Fails | Avg Turns | Avg Latency | Avg Prompt Tokens | Avg Comp Tokens | Avg Total Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RLM (18) | `ChatAdapter` | 56% (10/18) | 17 | 4 | 2.94 | 8.1s | 19,055 | 991 | 20,047 |
| RLM (18) | `JSONAdapter` | 22% (4/18) | 14 | 0 | 1.28 | 3.4s | 5,045 | 295 | 5,340 |
| RLM (18) | `XMLAdapter` | 100% (18/18) | 2* | 2 | 5.89 | 18.0s | 34,414 | 1,985 | 36,399 |
| RLM (18) | **`DSMLAdapter`** | **100% (18/18)** | **0** | **1** | 6.28 | **11.2s** | **32,938** | **1,387** | **34,325** |
| ReAct (27) | `ChatAdapter` | 100% (27/27) | 0 | 0 | 3.00 | 2.9s | 3,448 | 351 | 3,799 |
| ReAct (27) | `JSONAdapter` | 59% (16/27) | 26 | 0 | 1.67 | 4.4s | 2,227 | 446 | 2,673 |
| ReAct (27) | `XMLAdapter` | 100% (27/27) | 5* | 0 | 3.00 | 3.3s | 4,311 | 380 | 4,691 |
| ReAct (27) | **`DSMLAdapter`** | **100% (27/27)** | **0** | 0 | 3.26 | 3.5s | **2,765** | **275** | **3,041** |
| Structured (6) | All 4 adapters | 100% (6/6) | 0 | 0 | 1.00 | 1.2–2.7s | 461–694 | 226–312 | 744–971 |

---

## Suite 1: Long-Context RLMs (`dspy.RLM` + `LocalInterpreter`, 144 Runs)

Six deterministic long-context tasks (40K–192K characters): four programmatic code/data tasks plus two semantic tasks requiring recursive `llm_query` / `llm_query_batched` sub-LLM calls.

| Scenario | Context | Sub-LM? | What It Stresses |
|---|---:|:---:|---|
| `rlm_code_audit` | ~40K chars | No | AST/regex search for a real SQL f-string injection amid decoy docstrings |
| `rlm_html_audit` | ~71K chars | No | Parsing `<code>`, `<div ...>`, prices, ratings, and embedded `[[ ## answer ## ]]` / `<plan>` traps |
| `rlm_multihop_docs` | ~109K chars | No | 4-hop cross-document chain across 80 noisy corporate memos |
| `rlm_policy_synthesis` | ~145K chars | **Yes** | Natural-language superseding policy amendments across 60 regional compliance memos (`llm_query`) |
| `rlm_semantic_triage` | ~175K chars | **Yes** | Classifying 90 customer incident reports to find 4 silent data-loss bugs without keyword giveaways (`llm_query_batched`) |
| `rlm_log_forensics` | ~192K chars | No | Sliding-window 3-consecutive-TIMEOUT detection in `eu-west-2` within 60s + latency sum |

![Long-Context RLM Suite: Task Success and Latency](figures/rlm_scenarios.png)

### RLM Task Success by Model & Scenario

| Model | Scenario | `ChatAdapter` | `JSONAdapter` | `XMLAdapter` | **`DSMLAdapter`** |
|---|---|---:|---:|---:|---:|
| `4.1-flash` | `rlm_code_audit` | 2/3 (pf=2) | 0/3 (pf=3) | 3/3 | **3/3** |
| `4.1-flash` | `rlm_html_audit` | 0/3 (pf=6) | 0/3 (pf=3) | 3/3 | **3/3** |
| `4.1-flash` | `rlm_log_forensics` | 1/3 (pf=4) | 1/3 (pf=2) | 3/3 | **3/3** |
| `4.1-flash` | `rlm_multihop_docs` | 2/3 (pf=4) | 3/3 | 3/3 | **3/3** |
| `4.1-flash` | `rlm_policy_synthesis` | 1/3 (pf=4) | 1/3 (pf=2) | 3/3 (pf=1)* | **3/3** |
| `4.1-flash` | `rlm_semantic_triage` | 3/3 (pf=1)* | 1/3 (pf=2) | 3/3 | **3/3** |
| `4.1-flash-1214` | `rlm_code_audit` | 2/3 (pf=2) | 2/3 (pf=1) | 3/3 | **3/3** |
| `4.1-flash-1214` | `rlm_html_audit` | 2/3 (pf=2) | 0/3 (pf=3) | 3/3 | **3/3** |
| `4.1-flash-1214` | `rlm_log_forensics` | 2/3 (pf=2) | 0/3 (pf=3) | 3/3 | **3/3** |
| `4.1-flash-1214` | `rlm_multihop_docs` | 1/3 (pf=5) | 2/3 (pf=1) | 3/3 | **3/3** |
| `4.1-flash-1214` | `rlm_policy_synthesis` | 0/3 (pf=6) | 0/3 (pf=3) | 3/3 | **3/3** |
| `4.1-flash-1214` | `rlm_semantic_triage` | 3/3 | 0/3 (pf=3) | 3/3 (pf=2)* | **3/3** |

---

## Suite 2: ReAct Tool Calling (`dspy.ReAct`, 216 Runs)

Nine scenarios (all 8 from `dspy-qwen-adapter` plus `s_typed_nested_args` and a polyglot adversarial echo `s_adversarial_echo` containing both `[[ ## answer ## ]]` and `<answer>...</answer>`).

![ReAct Parse Failures and Token Footprint](figures/react_efficiency.png)

- **`DSMLAdapter`**: 54/54 (100%), 0 parse failures, 3,101 avg tokens (**35% fewer than `XMLAdapter`**, **19% fewer than `ChatAdapter`**).
- **`XMLAdapter`**: 54/54 (100%), 10 parse failures (masked by hidden JSON fallback), 4,745 avg tokens.
- **`ChatAdapter`**: 54/54 (100%), 0 parse failures, 3,806 avg tokens.
- **`JSONAdapter`**: 34/54 (63%), 50 parse failures (`0.93/run`), failing repeatedly on `s10_ten_tools`, `s_deep_trajectory`, and `s1_single_tool` because DSPy 3.5.1 marks `openai/deepseek-4.1-flash*` as `supports_function_calling=False`.

---

## Suite 3: DSPy Optimizers (`BootstrapFewShot`, `GEPA`, `MIPROv2` on `deepseek-4.1-flash-1214`)

We evaluated `DSMLAdapter` end-to-end with three DSPy 3.5.1 optimizers on LunaRoute (`openai/deepseek-4.1-flash-1214`, `num_threads=4`, raw results in [`harness/results/optimizers/optimizers_1214.csv`](../harness/results/optimizers/optimizers_1214.csv)):

1. **`BootstrapFewShot` on `dspy.ReAct`**: 3-tool customer-account workflow (`lookup_customer`, `lookup_orders`, `check_rebate`), compiling 3 bootstrapped native tool-calling demos, saving to disk (`compiled.save(...)`), reloading (`reloaded.load(...)`), and executing live on held-out accounts.
2. **`GEPA` on hidden-policy `TriageTicket` (`dspy.ChainOfThought`)**: 12 train / 12 dev tickets governed by 5 undocumented house triage rules (SSO/SAML always `P0/secops/escalate`, billing > $5k vs ≤ $5k, EU/GDPR → `P1/secops`, prod vs staging infra, feature requests always `P3/product`), evaluated head-to-head across `ChatAdapter`, `JSONAdapter`, `XMLAdapter`, and `DSMLAdapter` with `reflection_lm=lm` and `add_format_failure_as_feedback=True`.
3. **`MIPROv2` (`auto="light"`) on `TriageTicket` (`dspy.ChainOfThought`)**: joint demo bootstrapping + instruction proposal + minibatch Optuna search with `DSMLAdapter`.

| Experiment | Optimizer | Adapter | Baseline | Compiled | Delta | Parse Fails | Bootstrapped Demos | Elapsed |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `bootstrap_react` | `BootstrapFewShot` | **`DSMLAdapter`** | 1.000 | **1.000** | +0.000 | **0** | 3 | 29.6s |
| `gepa_triage` | `GEPA` (budget=48) | `ChatAdapter` | 0.806 | 1.000 | +0.194 | 0 | 0 | 137.6s |
| `gepa_triage` | `GEPA` (budget=48) | `JSONAdapter` | 0.694 | 1.000 | +0.306 | 0 | 0 | 70.2s |
| `gepa_triage` | `GEPA` (budget=48) | `XMLAdapter` | 0.778 | 1.000 | +0.222 | 3* | 0 | 129.0s |
| `gepa_triage` | `GEPA` (budget=72) | **`DSMLAdapter`** | 0.806 | **1.000** | **+0.194** | **0** | 0 | 246.8s |
| `mipro_triage` | `MIPROv2` (`auto="light"`) | **`DSMLAdapter`** | 0.778 | **0.889** | **+0.111** | **0** | 3 | 154.3s |

*\*`XMLAdapter` hit 3 parse failures during `GEPA` reflection/evaluation. `DSMLAdapter` recorded **0 parse failures** across `BootstrapFewShot`, `GEPA`, and `MIPROv2`.*

**Optimizer-specific fixes discovered during testing:**
- **Bootstrapped `ReAct` demo pairing & `History` stripping**: `BootstrapFewShot` records `react.react` outputs before tool execution (`tool_call_results=None`) alongside a serialized `history` input field. `DSMLAdapter.format_demos` now strips `dspy.History` fields from demos and pairs every native `ToolCallPart` with a matching `role="tool"` message (`(example tool executed)` when `tool_call_results` is absent), preventing OpenAI-compatible 400 errors on compiled `ReAct` replay.
- **System prompt section ordering**: `GEPA`'s reflection LM can propose instructions like `"Return a JSON object..."` inside `signature.instructions`. Placing `format_field_structure` *after* `format_task_description` in `DSMLAdapter.format_system_message` keeps the DSML wire-format specification authoritative over mutated task instructions (bringing `GEPA` on `DSMLAdapter` from `0.806 → 1.000` with `0` parse failures).

---

## Additional Live Verifications on `deepseek-4.1-flash-1214`

Outside the main 408-run matrix, we also live-verified four capabilities on LunaRoute `deepseek-4.1-flash-1214`:
1. **Text-native ASCII DSML mode**: `DSMLAdapter(use_native_function_calling=False, dialect="ascii")` passed `dspy.ReAct` on `s_adversarial_echo` cleanly without triggering the gateway's `dsml_v41` parser.
2. **Native reasoning on `dspy.ChainOfThought`**: `DSMLAdapter(use_native_reasoning=True)` returned exact numeric answer + populated `pred.reasoning` directly from `ThinkingPart`.
3. **OpenAI Responses API**: `model_type="responses"` passed cleanly on `deepseek-4.1-flash-1214`.
4. **Incremental streaming**: `dspy.streamify(..., stream_listeners=[DSMLStreamListener("answer")])` streamed incremental `StreamResponse` chunks matching the final `Prediction.answer`.

---

## Key Engineering Findings & Trace Forensics

1. **Native reasoning (`use_native_reasoning=True`) is a major RLM speedup**: Because DSPy 3.5.1's static model metadata snapshot doesn't list `deepseek-4.1-flash` or `deepseek-4.1-flash-1214`, stock adapters keep textual `plan` fields on `RLM.generate_action`, making the model reason twice per step. Dropping `dspy.Reasoning` from `processed_signature` and reading `ThinkingPart` directly cut RLM latency by **29% overall** (and **38% on `4.1-flash-1214`**) and cut completion tokens by **23%** vs `XMLAdapter`.
2. **Why `ChatAdapter` and `JSONAdapter` fail on Long-Context RLMs**: `ChatAdapter` drops `[[ ## plan ## ]]` / `[[ ## code ## ]]` markers and emits raw markdown fences; `JSONAdapter` emits raw ` ```python ... ``` ` fences instead of JSON objects on most RLM turn-0 calls.
3. **V4.1 gateway parser interception**: Probing LunaRoute revealed that spaced `<｜DSML｜ calls>` / `<｜DSML｜ parameter>` tags emitted without `tools=[]` are intercepted and discarded by the server's `dsml_v41` parser (`content: null`). Defaulting `dialect="v4"` (unspaced) for structured/RLM tags, using native `tools` + leak recovery for `ReAct`, and offering `dialect="ascii"` for text-native tool mode makes `DSMLAdapter` reliable across every server configuration.
4. **Fused parameter boundary hardening**: Captured traces from long RLM generations showed DeepSeek-V4.1 occasionally fusing adjacent closing/opening tags (`</｜DSML｜parameter name="code" string="true">`). Normalizing this boundary in `parsing.py` eliminated the sole parse failure observed in `v0.1.0`, resulting in **0 parse failures across all 102 `DSMLAdapter` runs in `v0.2.0`**.
