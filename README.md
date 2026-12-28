# dspy-dsml-adapter

A drop-in **DSPy 3.5.1+** adapter built on **DeepSeek Markup Language (DSML)** for the **DeepSeek-V4 series** (DeepSeek-V4, DeepSeek-V4-Flash, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, DeepSeek-V4.1-Flash-1214, and DeepSeek-V3.2) across `dspy.Predict`, `dspy.ChainOfThought`, `dspy.ReAct`, `dspy.RLM`, and `dspy.streamify`.

## Why this exists

DeepSeek-V4 and DeepSeek-V4.1 models are natively post-trained on **DSML (DeepSeek Markup Language)** — an XML-like protocol anchored on the full-width special token `｜DSML｜` (`U+FF5C`) with explicit `string="true|false"` parameter typing:

- **DeepSeek-V4** (`encoding_dsv4.py`): `<｜DSML｜tool_calls>`, `<｜DSML｜invoke name="...">`, `<｜DSML｜parameter name="..." string="true|false">...</｜DSML｜parameter>`
- **DeepSeek-V4.1** (`encoding.py`): leading-space tags `<｜DSML｜ calls>`, `<｜DSML｜ invoke name="...">`, `<｜DSML｜ parameter name="..." string="true|false">...</｜DSML｜ parameter>`
- **DeepSeek-V3.2** (`encoding_dsv32.py`): `<｜DSML｜function_calls>`, `<｜DSML｜invoke>`, `<｜DSML｜parameter>`
- **Tool results**: merged into user turns as `<tool_result>...</tool_result>` blocks.

DSPy 3.5.1's stock adapters hit four real problems on DeepSeek-V4.1 endpoints (LunaRoute, vLLM, SGLang, LM Studio):

1. **DSPy's static capability table doesn't recognize custom DeepSeek-V4.1 model IDs.** Both `lm.supports_function_calling` and `lm.supports_reasoning` default to `False` for `openai/deepseek-4.1-flash` and `openai/deepseek-4.1-flash-1214`, forcing `JSONAdapter` into text-only JSON tool calling (63% ReAct pass rate, 50 parse failures) and forcing `RLM` / `ChainOfThought` to reason twice (once inside `<think>`, then again in a textual `plan` field).
2. **Stock `ChatAdapter` and `JSONAdapter` break on long-context `dspy.RLM`.** Over 40K–192K character contexts (including sub-LLM `llm_query` / `llm_query_batched` tasks), `ChatAdapter` drops to 53% (38 parse failures) and `JSONAdapter` collapses to 28% (26 parse failures).
3. **Stock `XMLAdapter` silently relies on `JSONAdapter` fallback retries** (13 hidden fallback calls across 102 runs) and pays higher RLM latency and ReAct token overhead.
4. **The DSML leak & parser-interception traps.** Gateways running `dsml_v41` intercept spaced `<｜DSML｜ calls>` / `<｜DSML｜ parameter>` when `tools` isn't sent (returning empty `content`), while misconfigured gateways leak raw `<｜DSML｜...>` tags into `message.content` instead of `tool_calls`.

`DSMLAdapter` solves all four:

- **DSML structured outputs for `Predict`, `ChainOfThought`, and `RLM`**: renders fields as `<｜DSML｜parameter name="..." string="true|false">...</｜DSML｜parameter>`. String fields (including multi-line Python code in `dspy.RLM`) pass verbatim without JSON or XML escaping and never collide with HTML/XML tags or `[[ ## ... ## ]]` markers, while typed non-string fields use JSON. RLM REPL outputs replay as `<tool_result>` blocks inside merged user turns for strict role alternation and KV prefix caching.
- **Native reasoning (`use_native_reasoning=True`, default)**: eliminates double-reasoning on `dspy.RLM` and `dspy.ChainOfThought` by reading `dspy.Reasoning` directly from `ThinkingPart` / `reasoning_content`, cutting RLM latency by **29%** and completion tokens by **23%** vs `XMLAdapter`.
- **Native DSML tool calling with automatic DSML leak recovery**: passes tool definitions natively regardless of DSPy's static capability table, preserves ReAct few-shot demos (`BootstrapFewShot` / `GEPA`) as native `ToolCallPart` + `tool_result` turns, and automatically parses any raw DSML (`v4`, `v4.1`, `v3.2`, or ASCII `|DSML|`) that leaks into `message.content` or reasoning blocks.
- **Hardened text-native mode** (`use_native_function_calling=False`, `dialect="ascii"`) for servers that reject `tools=[]`.
- **Incremental streaming** via `DSMLStreamListener` for `dspy.streamify()`.

## Benchmark results (`deepseek-4.1-flash` & `deepseek-4.1-flash-1214` on LunaRoute)

**408 live interleaved runs** on DSPy 3.5.1 via LunaRoute (`https://gw.lunaroute.com/v1`, `temperature=0.0`, round-robin interleaved across adapters to neutralize provider queue variance): 204 runs on `openai/deepseek-4.1-flash` + 204 runs on `openai/deepseek-4.1-flash-1214`, spanning 6 long-context RLM tasks (40K–192K chars, including 2 sub-LLM semantic tasks using `llm_query` / `llm_query_batched`), 9 ReAct tool-calling scenarios, and 2 adversarial structured-output tasks (3 runs per cell). See [docs/benchmarks.md](https://github.com/cmpnd-ai/dspy-dsml-adapter/blob/main/docs/benchmarks.md) for per-model tables, methodology, and trace forensics.

![Benchmark Overview: Task Success by Suite and Parse Failures](https://raw.githubusercontent.com/cmpnd-ai/dspy-dsml-adapter/main/docs/figures/benchmark_overview.png)

### Combined Overall (102 runs per adapter across both models)

| Adapter | Overall Success | Long-Context RLM (36) | ReAct (54) | Structured (12) | Parse Fails (Total) | Avg Latency | Avg Comp Tokens | Avg Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ChatAdapter` | 83% (85/102) | 53% (19/36) | 100% (54/54) | 100% (12/12) | 38 (0.37/run) | 4.8s | 576 | 9,183 |
| `JSONAdapter` | 55% (56/102) | 28% (10/36) | 63% (34/54) | 100% (12/12) | 76 (0.75/run) | 3.9s | 429 | 4,660 |
| `XMLAdapter` | 100% (102/102) | 100% (36/36) | 100% (54/54) | 100% (12/12) | 13* (0.13/run) | 7.6s | 880 | 14,708 |
| **`DSMLAdapter`** | **100% (102/102)** | **100% (36/36)** | **100% (54/54)** | **100% (12/12)** | **0 (0.00/run)** | **6.0s** | **679** | **14,259** |

*\*Stock `XMLAdapter` incurred 13 parse failures (10 in ReAct, 3 in RLM) that recovered only via hidden `JSONAdapter` fallback calls (`use_json_adapter_fallback=True`). `DSMLAdapter` ran with `use_json_adapter_fallback=False`, posted **0 parse failures across all 102 runs** on both models, ran **21% faster overall** than `XMLAdapter` (6.0s vs 7.6s), and used **23% fewer completion tokens** (679 vs 880).*

### Per-Model Highlights (`deepseek-4.1-flash` vs `deepseek-4.1-flash-1214`)

| Model | Adapter | Overall | RLM (18) | RLM Latency | RLM Comp Tokens | ReAct (27) | ReAct Total Tokens | Parse Fails |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `deepseek-4.1-flash` | `ChatAdapter` | 82% | 50% | 9.3s | 1,049 | 100% | 3,813 | 21 |
| `deepseek-4.1-flash` | `JSONAdapter` | 59% | 33% | 5.3s | 675 | 67% | 2,631 | 36 |
| `deepseek-4.1-flash` | `XMLAdapter` | 100% | 100% | 13.5s | 1,645 | 100% | 4,800 | 6* |
| `deepseek-4.1-flash` | **`DSMLAdapter`** | **100%** | **100%** | **11.3s** | **1,407** | **100%** | **3,162** | **0** |
| `deepseek-4.1-flash-1214` | `ChatAdapter` | 84% | 56% | 8.1s | 991 | 100% | 3,799 | 17 |
| `deepseek-4.1-flash-1214` | `JSONAdapter` | 51% | 22% | 3.4s | 295 | 59% | 2,673 | 40 |
| `deepseek-4.1-flash-1214` | `XMLAdapter` | 100% | 100% | 18.0s | 1,985 | 100% | 4,691 | 7* |
| `deepseek-4.1-flash-1214` | **`DSMLAdapter`** | **100%** | **100%** | **11.2s** | **1,387** | **100%** | **3,041** | **0** |

### Long-Context RLM Suite (`dspy.RLM` + `LocalInterpreter`, 144 Runs)

![Long-Context RLM Suite: Task Success and Latency](https://raw.githubusercontent.com/cmpnd-ai/dspy-dsml-adapter/main/docs/figures/rlm_scenarios.png)

### ReAct Tool-Calling Efficiency & Reliability (`dspy.ReAct`, 216 Runs)

![ReAct Parse Failures and Token Footprint](https://raw.githubusercontent.com/cmpnd-ai/dspy-dsml-adapter/main/docs/figures/react_efficiency.png)

### DSPy Optimizers (`BootstrapFewShot`, `GEPA`, `MIPROv2` on `deepseek-4.1-flash-1214`)

Verified end-to-end on LunaRoute (`num_threads=4`) with **0 parse failures** across all three optimizers (details in [docs/benchmarks.md](https://github.com/cmpnd-ai/dspy-dsml-adapter/blob/main/docs/benchmarks.md#suite-3-dspy-optimizers-bootstrapfewshot-gepa-miprov2-on-deepseek-41-flash-1214)):

| Optimizer | Task / Module | Adapter | Baseline | Compiled | Delta | Parse Fails |
|---|---|---|---:|---:|---:|---:|
| `BootstrapFewShot` | Multi-tool `dspy.ReAct` (+ `save`/`load`) | **`DSMLAdapter`** | 1.000 | **1.000** | +0.000 (3 demos) | **0** |
| `GEPA` | Hidden-policy `TriageTicket` (`ChainOfThought`) | `ChatAdapter` | 0.806 | 1.000 | +0.194 | 0 |
| `GEPA` | Hidden-policy `TriageTicket` (`ChainOfThought`) | `JSONAdapter` | 0.694 | 1.000 | +0.306 | 0 |
| `GEPA` | Hidden-policy `TriageTicket` (`ChainOfThought`) | `XMLAdapter` | 0.778 | 1.000 | +0.222 | 3* |
| `GEPA` | Hidden-policy `TriageTicket` (`ChainOfThought`) | **`DSMLAdapter`** | 0.806 | **1.000** | **+0.194** | **0** |
| `MIPROv2` (`auto="light"`) | Hidden-policy `TriageTicket` (`ChainOfThought`) | **`DSMLAdapter`** | 0.778 | **0.889** | **+0.111** (3 demos) | **0** |

## Install

```bash
pip install dspy-dsml-adapter
```

From source (editable):

```bash
git clone https://github.com/cmpnd-ai/dspy-dsml-adapter
cd dspy-dsml-adapter
pip install -e .
```

## Quickstart

### LunaRoute + `deepseek-4.1-flash` / `deepseek-4.1-flash-1214`

```python
import os
import dspy
from dspy_dsml_adapter import DSMLAdapter

lm = dspy.LM(
    "openai/deepseek-4.1-flash-1214",  # or "openai/deepseek-4.1-flash"
    api_base="https://gw.lunaroute.com/v1",
    api_key=os.environ["LUNAROUTE_API_KEY"],
    model_type="chat",
    temperature=0.0,
    max_tokens=4096,
)
dspy.configure(lm=lm, adapter=DSMLAdapter())
```

### `dspy.RLM` (Long-Context Recursive Language Models)

```python
rlm = dspy.RLM(
    "context, query -> answer",
    max_iters=8,
    interpreter_factory=dspy.LocalInterpreter,
)
pred = rlm(context=long_document, query="Find the root cause and approved budget.")
print(pred.answer)
```

### `dspy.ReAct` (Tool Calling)

```python
def get_weather(city: str) -> str:
    """Get the current weather in a city."""
    return f"sunny, 72F in {city}"

react = dspy.ReAct("question -> answer", tools=[get_weather])
print(react(question="What's the weather in Tokyo?").answer)
```

### Incremental Streaming (`dspy.streamify`)

```python
import asyncio
import dspy
from dspy.streaming import StreamResponse
from dspy_dsml_adapter import DSMLAdapter, DSMLStreamListener

async def main():
    prog = dspy.Predict("question -> answer")
    stream_prog = dspy.streamify(
        prog,
        stream_listeners=[DSMLStreamListener(signature_field_name="answer")],
    )
    async for chunk in stream_prog(question="Explain DSML in one sentence."):
        if isinstance(chunk, StreamResponse):
            print(chunk.chunk, end="", flush=True)

asyncio.run(main())
```

## Configuration

```python
DSMLAdapter(
    callbacks=None,                     # list[BaseCallback]
    dialect="v4",                       # "v4" (default), "v4.1", "v3.2", or "ascii"
    use_native_function_calling=True,   # True: native tools + DSML leak recovery
                                        # False: pure text-native DSML tool prompting
    use_native_reasoning=True,          # True: strip Reasoning text fields & read ThinkingPart
                                        # False: keep textual plan/reasoning fields
    parallel_tool_calls=None,           # Optional[bool] forwarded in native mode
    native_response_types=None,         # list[type] forwarded to base Adapter
    strict_parse=False,                 # True: raise AdapterParseError if no call found
    use_json_adapter_fallback=False,    # True: retry with JSONAdapter on parse error
)
```

**Choosing `dialect` and `use_native_function_calling`:**
- **Default (`dialect="v4"`, `use_native_function_calling=True`, `use_native_reasoning=True`)**: recommended for LunaRoute, DeepSeek API, and vLLM/SGLang with DeepSeek-V4/V4.1 tool parsers. Tool calls run natively with automatic DSML leak recovery; `Predict`, `ChainOfThought`, and `RLM` emit unspaced V4 DSML parameter tags that pass cleanly through `dsml_v41` server parsers.
- **Text-native mode on V4.1 gateways**: use `DSMLAdapter(use_native_function_calling=False, dialect="ascii")` so V4.1 server parsers never intercept tool calls in `message.content`.
- **Raw / unparsed V4.1 endpoints**: use `DSMLAdapter(dialect="v4.1")`.
- **Non-reasoning models**: pass `DSMLAdapter(use_native_reasoning=False)` (or disable thinking on the LM via `thinking={"type": "disabled"}`, which `DSMLAdapter` detects automatically).

The parser always accepts all four dialects (`v4`, `v4.1`, `v3.2`, and `ascii`) unconditionally.

## How it compares

| | `ChatAdapter` | `JSONAdapter` | `XMLAdapter` | **`DSMLAdapter`** |
|---|---|---|---|---|
| Field delimiter | `[[ ## field ## ]]` | JSON object | `<field>...</field>` | `<｜DSML｜parameter name="..." string="true\|false">` |
| Verbatim code / HTML / quotes | Yes (can collide with `[[ ##`) | No (requires JSON escaping) | Can collide with `<tag>` | **Yes (`string="true"`, `｜DSML｜` token)** |
| Typed values (int/list/Pydantic) | Python/JSON heuristic | JSON | Nested `<item>` / `<entry>` XML | **Native DSML `string="false"` JSON** |
| Tool calling on custom V4.1 endpoints | Text JSON | Text JSON (`supports_function_calling=False`) | Text JSON inside XML | **Native tools + DSML leak recovery (or text DSML)** |
| Native reasoning on custom V4.1 endpoints | Textual `plan` (double-thinks) | Textual `plan` (double-thinks) | Textual `plan` (double-thinks) | **Native `ThinkingPart` (`use_native_reasoning=True`)** |
| RLM REPL output replay | `[[ ## repl_output ## ]]` | `[[ ## repl_output ## ]]` | `<repl_output>` | **`<tool_result>` in merged user turn** |
| Streaming (`dspy.streamify`) | Built-in | Built-in | Built-in | **`DSMLStreamListener`** |

## Compatibility

- **Models**: DeepSeek-V4, DeepSeek-V4-Flash, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, DeepSeek-V4.1-Flash-1214, DeepSeek-V3.2.
- **Endpoints**: Any OpenAI-compatible Chat Completions or Responses endpoint (tested on LunaRoute `https://gw.lunaroute.com/v1` over both `chat` and `responses`; works with DeepSeek API, vLLM, SGLang, llama.cpp, Ollama, LM Studio).
- **Python**: 3.12+
- **DSPy**: 3.5.1+

## Development & Reproducing Benchmarks

Run the unit and integration test suite:

```bash
pip install -e '.[dev]'
pytest tests/ -v
```

Reproduce the LunaRoute benchmarks (interleaved round-robin across adapters):

```bash
export LUNAROUTE_API_KEY="your-key"
for MODEL in openai/deepseek-4.1-flash openai/deepseek-4.1-flash-1214; do
  python -m harness.run_bench --model "$MODEL" --suite rlm --runs 3 --workers 6 --max-tokens 6144
  python -m harness.run_bench --model "$MODEL" --suite react --runs 3 --workers 6 --max-tokens 4096
  python -m harness.run_bench --model "$MODEL" --suite structured --runs 3 --workers 6 --max-tokens 4096
done
python -m harness.analyze
python -m harness.plot_results
python -m harness.run_opt_bench
```

## License

MIT.
