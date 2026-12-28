# Benchmarks: `DSMLAdapter` vs Stock DSPy 3.5.1 Adapters on `deepseek-4.1-flash`

Head-to-head evaluation of `DSMLAdapter` against stock `ChatAdapter`, `JSONAdapter`, and `XMLAdapter` on **DeepSeek-V4.1-Flash** (`openai/deepseek-4.1-flash`) served through **LunaRoute** (`https://gw.lunaroute.com/v1`).

## TL;DR

- **`DSMLAdapter` is the only adapter to achieve 100% task success (57/57) with 0.00 parse failures/run and 0.00 execution failures/run** across all three benchmark suites (long-context RLM, ReAct tool calling, and adversarial structured extraction).
- **On long-context RLMs (40K–192K chars), `ChatAdapter` drops to 50% (10/20) and `JSONAdapter` collapses to 10% (2/20).** Both `DSMLAdapter` and `XMLAdapter` achieve 100% (20/20), with `DSMLAdapter` recording 0 parse failures and 4% fewer tokens than `XMLAdapter` (20,012 vs 20,869 avg tokens).
- **On ReAct tool calling (9 scenarios), `DSMLAdapter` achieves 100% (27/27) with 0 parse failures and the lowest token footprint of all 100%-passing adapters** (3,405 avg tokens vs 3,759 for `ChatAdapter` and 4,711 for `XMLAdapter` — 28% fewer tokens than `XMLAdapter`). `JSONAdapter` drops to 70% (19/27, 23 parse failures) because DSPy 3.5.1 marks `openai/deepseek-4.1-flash` as `supports_function_calling=False`, forcing text JSON tool calling.
- **Hidden fallback retries matter.** Stock `XMLAdapter` only achieved 100% because its default `use_json_adapter_fallback=True` silently issued a second `JSONAdapter` LM call after 6 parse failures (5 in ReAct, 1 in RLM). `DSMLAdapter` ran with `use_json_adapter_fallback=False` and still posted zero parse failures across all 57 runs.

## Setup

| Parameter | Value |
|---|---|
| Provider | LunaRoute (`https://gw.lunaroute.com/v1`) |
| Model | `openai/deepseek-4.1-flash` (`model_type="chat"`) |
| DSPy version | `3.5.1` |
| Sampling | `temperature=0.0`, `cache=False`, `max_tokens=6144` (RLM) / `4096` (ReAct & Structured) |
| RLM runtime | `dspy.RLM` with `dspy.LocalInterpreter`, `max_iters=8`, `max_llm_calls=15` |
| ReAct runtime | `dspy.ReAct`, `max_iters=10` |
| Adapters | Stock `dspy.ChatAdapter()`, `dspy.JSONAdapter()`, `dspy.XMLAdapter()`, `DSMLAdapter()` |
| Total runs | 228 live runs (80 RLM + 108 ReAct + 40 Structured), 57 per adapter |
| Grading | 100% deterministic programmatic exact-match & code-execution checks |

Raw per-run CSVs are checked into `harness/results/` (`rlm.csv`, `react.csv`, `structured.csv`, `summary.md`).

## Overall Results

![Benchmark Overview: Task Success by Suite and Parse Failures](figures/benchmark_overview.png)

| Adapter | Runs | Task Success | Parse Fail / Run (Total) | Exec Fail / Run | Avg Turns | Avg Latency (s) | Avg Prompt Tokens | Avg Comp Tokens | Avg Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ChatAdapter` | 57 | 82% (47/57) | 0.40 (23) | 0.02 | 2.25 | 6.4 | 4,531 | 471 | 5,002 |
| `JSONAdapter` | 57 | 54% (31/57) | 0.72 (41) | 0.00 | 1.21 | 4.7 | 1,735 | 333 | 2,068 |
| `XMLAdapter` | 57 | 100% (57/57) | 0.11 (6) | 0.00 | 3.21 | 9.8 | 9,047 | 631 | 9,677 |
| **`DSMLAdapter`** | 57 | **100% (57/57)** | **0.00 (0)** | **0.00** | 3.56 | 10.3 | 8,200 | 612 | **8,812** |

*(Note: `ChatAdapter` and `JSONAdapter` show lower average turns/tokens overall only because failed RLM runs aborted on turn 0 with `AdapterParseError` before completing multi-turn trajectories.)*

---

## Suite 1: Long-Context RLMs (`dspy.RLM` + `LocalInterpreter`)

Four deterministic long-context tasks (40K–192K characters) requiring iterative Python REPL exploration, regex/AST/HTML/JSON parsing, and typed `SUBMIT(...)` outputs. 5 runs per `(scenario, adapter)` cell (80 runs total).

| Scenario | Context | What It Stresses |
|---|---|---|
| `rlm_code_audit` | ~40K chars (20 Python modules) | AST/regex search for a real SQL f-string injection amid decoy docstrings & parameterized queries |
| `rlm_html_audit` | ~71K chars (220 HTML product cards) | Parsing `<code>`, `<div ...>`, prices, ratings, and embedded `[[ ## answer ## ]]` / `<plan>` comment traps |
| `rlm_multihop_docs` | ~109K chars (80 corporate memos) | 4-hop cross-document chain (`INC-4821` → codename → engineer → cost center → budget & VP) |
| `rlm_log_forensics` | ~192K chars (1,150 mixed JSON/XML log lines) | Sliding-window 3-consecutive-TIMEOUT detection in `eu-west-2` within 60s + latency sum |

### RLM Task Success

![Long-Context RLM Suite: Task Success Across 40K-192K Char Contexts](figures/rlm_scenarios.png)

| Scenario | `ChatAdapter` | `JSONAdapter` | `XMLAdapter` | **`DSMLAdapter`** |
|---|---:|---:|---:|---:|
| `rlm_code_audit` | 4/5 (80%) ⚠ | 0/5 (0%) ⚠ | 5/5 (100%) ⚠ | **5/5 (100%)** |
| `rlm_html_audit` | 3/5 (60%) ⚠ | 1/5 (20%) ⚠ | 5/5 (100%) | **5/5 (100%)** |
| `rlm_log_forensics` | 3/5 (60%) ⚠ | 1/5 (20%) ⚠ | 5/5 (100%) | **5/5 (100%)** |
| `rlm_multihop_docs` | 0/5 (0%) ⚠ | 0/5 (0%) ⚠ | 5/5 (100%) | **5/5 (100%)** |
| **Suite Total** | **10/20 (50%)** | **2/20 (10%)** | **20/20 (100%)** | **20/20 (100%)** |

### RLM Suite Aggregates

| Adapter | Success | Parse Fails (Total) | Exec Fails | Avg Prompt Tokens | Avg Total Tokens | Avg Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| `ChatAdapter` | 50% | 23 (1.15/run) | 1 | 8,059 | 8,797 | 8.9 |
| `JSONAdapter` | 10% | 18 (0.90/run) | 0 | 1,241 | 1,367 | 4.4 |
| `XMLAdapter` | 100% | 1 (0.05/run) | 0 | 19,737 | 20,869 | 17.9 |
| **`DSMLAdapter`** | **100%** | **0 (0.00/run)** | **0** | **18,858** | **20,012** | 19.6 |

---

## Suite 2: ReAct Tool Calling (`dspy.ReAct`)

Nine scenarios (ported from `dspy-qwen-adapter` plus `s_typed_nested_args` and an upgraded polyglot adversarial echo `s_adversarial_echo` containing both `[[ ## answer ## ]]` and `<answer>...</answer>`). 3 runs per `(scenario, adapter)` cell (108 runs total).

### ReAct Task Success

| Scenario | `ChatAdapter` | `JSONAdapter` | `XMLAdapter` | **`DSMLAdapter`** |
|---|---:|---:|---:|---:|
| `s1_single_tool` | 3/3 (100%) | 1/3 (33%) ⚠ | 3/3 (100%) | **3/3 (100%)** |
| `s3_three_tools` | 3/3 (100%) | 3/3 (100%) ⚠ | 3/3 (100%) ⚠ | **3/3 (100%)** |
| `s10_ten_tools` | 3/3 (100%) | 0/3 (0%) ⚠ | 3/3 (100%) | **3/3 (100%)** |
| `s_sql_quoted_strings` | 3/3 (100%) | 3/3 (100%) ⚠ | 3/3 (100%) ⚠ | **3/3 (100%)** |
| `s_code_write_and_run` | 3/3 (100%) | 3/3 (100%) ⚠ | 3/3 (100%) ⚠ | **3/3 (100%)** |
| `s_adversarial_echo` | 3/3 (100%) | 3/3 (100%) ⚠ | 3/3 (100%) | **3/3 (100%)** |
| `s_deep_trajectory` | 3/3 (100%) | 0/3 (0%) ⚠ | 3/3 (100%) | **3/3 (100%)** |
| `s_multilingual_arg` | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | **3/3 (100%)** |
| `s_typed_nested_args` | 3/3 (100%) | 3/3 (100%) ⚠ | 3/3 (100%) | **3/3 (100%)** |
| **Suite Total** | **27/27 (100%)** | **19/27 (70%)** | **27/27 (100%)** | **27/27 (100%)** |

### ReAct Suite Aggregates

![ReAct Parse Failures and Token Footprint](figures/react_efficiency.png)

| Adapter | Success | Parse Fails (Total) | Exec Fails | Avg Prompt Tokens | Avg Total Tokens | Avg Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| `ChatAdapter` | 100% | 0 (0.00/run) | 0 | 3,405 | 3,759 | 6.4 |
| `JSONAdapter` | 70% | 23 (0.85/run) | 0 | 2,554 | 3,039 | 6.0 |
| `XMLAdapter` | 100% | 5 (0.19/run) | 0 | 4,308 | 4,711 | 6.9 |
| **`DSMLAdapter`** | **100%** | **0 (0.00/run)** | **0** | **3,085** | **3,405** | **6.3** |

---

## Suite 3: Adversarial Structured Extraction (`dspy.Predict`)

Two typed `dspy.Predict` scenarios (5 runs per cell, 40 runs total):
- `struct_code_and_xml`: generates an executable Python function containing regex backslashes (`r'[\s#]+'`), apostrophes, `<code>`, and `[[ ## badge ## ]]`, alongside typed `bool`/`str` fields.
- `struct_adversarial_extraction`: extracts a Pydantic `BaseModel` with `Optional[str] = None` from a payload laced with decoy `[[ ## record ## ]]`, `<record>...</record>`, and JSON blocks.

All four adapters passed 10/10 (100%) with 0 parse failures on this single-turn suite.

---

## Trace Forensics & Key Engineering Findings

### 1. Why `ChatAdapter` and `JSONAdapter` fail on Long-Context RLMs
Captured traces show the exact failure mode on `deepseek-4.1-flash`:
- **`ChatAdapter`** (`rlm_multihop_docs` 0/5): the RLM prompt instructs the model to write ` ```python ... ``` ` code blocks. DeepSeek-V4.1 responds with plain prose + a raw markdown code fence + `[[ ## completed ## ]]`, completely omitting `[[ ## plan ## ]]` and `[[ ## code ## ]]`. `ChatAdapter` then falls back to `JSONAdapter`, which also fails to parse the raw Python fence.
- **`JSONAdapter`** (`rlm_code_audit` 0/5, `rlm_multihop_docs` 0/5): `deepseek-4.1-flash` emits raw ` ```python ... ``` ` code instead of a JSON object on 18/20 runs, crashing immediately on turn 0.
- **`DSMLAdapter`** (20/20): `<｜DSML｜parameter name="code" string="true">...</｜DSML｜parameter>` uses DeepSeek's native `｜DSML｜` delimiter token with raw verbatim strings, cleanly wrapping multi-line Python code without fighting markdown fences or requiring JSON escaping.

### 2. Why `JSONAdapter` and `XMLAdapter` hit parse failures on ReAct
- **`JSONAdapter` (23 parse failures, 70% success)**: DSPy 3.5.1's static model metadata snapshot does not list `openai/deepseek-4.1-flash`, so `lm.supports_function_calling` is `False`. `JSONAdapter` falls back to text JSON tool calling and frequently emits `{"next_thought": "..."}` without the required `tool_calls` field on multi-turn chains (`s10_ten_tools` 0/3, `s_deep_trajectory` 0/3).
- **`XMLAdapter` (5 parse failures, 4,711 avg tokens)**: on `s3`, `s_code`, and `s_sql`, `deepseek-4.1-flash` emits `<tool_calls>...</tool_calls>` without `<next_thought>...</next_thought>`. `XMLAdapter` raises `AdapterParseError` and silently burns a second `JSONAdapter` LM call to recover.
- **`DSMLAdapter` (0 parse failures, 3,405 avg tokens)**: sends tool definitions natively regardless of DSPy's static capability table, activating LunaRoute's native DeepSeek-V4.1 DSML template (`<｜DSML｜ calls>` + `<tool_result>`) while guarding against leaked raw DSML in `_call_postprocess`.

### 3. Live Gateway Discovery: V4.1 Server Parser Interception
During live probing of `deepseek-4.1-flash` on LunaRoute:
- Prompting with V4.1 spaced `<｜DSML｜ calls>` or `<｜DSML｜ parameter>` *without* passing `tools=[]` triggers the gateway's `dsml_v41` tool-call parser, which strips the tags and returns `content: null` with `tool_calls: null`.
- Prompting with V4 unspaced `<｜DSML｜parameter name="..." string="true|false">` (default `dialect="v4"`) passes straight through the V4.1 gateway on `Predict` and `RLM` calls while staying in DeepSeek's native `｜DSML｜` token distribution.

### 4. Real-Trace Discovery: Fused Parameter Boundary Hardening
In our initial 80-run RLM pass, `DSMLAdapter` scored 19/20 (95%) with a single parse failure on `rlm_code_audit` run 0. Inspecting the captured trace showed that `deepseek-4.1-flash` fused an adjacent closing and opening tag into:

```xml
</｜DSML｜parameter name="code" string="true">
```

Adding fused-boundary normalization in `dspy_dsml_adapter/parsing.py` (with a unit regression test from the exact trace) raised `DSMLAdapter` to **20/20 (100%) with 0.00 parse failures/run** on a fresh 20-run RLM verification pass.

## Limitations

- **Sample size**: N=5 per cell on RLM and Structured, N=3 per cell on ReAct (228 total runs). Adequate for large reliability gaps (10% / 50% vs 100% and 0.00 vs 0.19–0.85 parse failures/run); latency averages reflect live LunaRoute load variance across parallel workers rather than controlled single-tenant timing.
- **Single model & gateway**: Benchmarked on `deepseek-4.1-flash` via LunaRoute (`model_type="chat"`). Behavior on self-hosted vLLM/SGLang/llama.cpp depends on each server's tool-call parser configuration (where `use_native_function_calling=False` and `dialect="v4"` / `"v4.1"` / `"v3.2"` provide explicit fallbacks).
- **Synthetic contexts**: RLM tasks use deterministic generated corpora (logs, HTML, memos, Python modules) rather than external benchmarks so ground truth is 100% verifiable without an LLM judge.
