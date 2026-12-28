# dspy-dsml-adapter

A drop-in **DSPy 3.5.1+** adapter built on **DeepSeek Markup Language (DSML)** for the **DeepSeek-V4 series** (DeepSeek-V4, DeepSeek-V4-Flash, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, and DeepSeek-V3.2) across `dspy.Predict`, `dspy.ChainOfThought`, `dspy.ReAct`, and `dspy.RLM`.

## Why this exists

DeepSeek-V4 and DeepSeek-V4.1 models are natively post-trained on **DSML (DeepSeek Markup Language)** — an XML-like protocol anchored on the full-width special token `｜DSML｜` (`U+FF5C`) with explicit `string="true|false"` parameter typing:

- **DeepSeek-V4** (`encoding_dsv4.py`): `<｜DSML｜tool_calls>`, `<｜DSML｜invoke name="...">`, `<｜DSML｜parameter name="..." string="true|false">...</｜DSML｜parameter>`
- **DeepSeek-V4.1** (`encoding.py`): leading-space tags `<｜DSML｜ calls>`, `<｜DSML｜ invoke name="...">`, `<｜DSML｜ parameter name="..." string="true|false">...</｜DSML｜ parameter>`
- **DeepSeek-V3.2** (`encoding_dsv32.py`): `<｜DSML｜function_calls>`, `<｜DSML｜invoke>`, `<｜DSML｜parameter>`
- **Tool results**: merged into user turns as `<tool_result>...</tool_result>` blocks.

DSPy 3.5.1's stock adapters hit four real problems on DeepSeek-V4.1 endpoints (LunaRoute, vLLM, SGLang, LM Studio):

1. **DSPy's static capability table doesn't recognize custom DeepSeek-V4.1 model IDs.** `lm.supports_function_calling` defaults to `False` for `openai/deepseek-4.1-flash`, forcing `JSONAdapter` into text-only JSON tool calling where it drops `tool_calls` on multi-step ReAct chains (0/3 on `s10` and `s_deep`).
2. **Stock `ChatAdapter` and `JSONAdapter` break on long-context `dspy.RLM`.** When generating iterative Python code over 40K–192K character contexts, `deepseek-4.1-flash` frequently drops `[[ ## plan ## ]]` / `[[ ## code ## ]]` markers (50% RLM success for `ChatAdapter`) or emits raw fenced Python instead of JSON (10% RLM success for `JSONAdapter`).
3. **Stock `XMLAdapter` silently relies on `JSONAdapter` fallback retries** on ReAct turns where the model omits `<next_thought>`, inflating token usage and latency.
4. **The DSML leak & parser-interception traps.** Gateways running `dsml_v41` intercept spaced `<｜DSML｜ calls>` / `<｜DSML｜ parameter>` when `tools` isn't sent (returning empty `content`), while misconfigured gateways leak raw `<｜DSML｜...>` tags into `message.content` instead of `tool_calls`.

`DSMLAdapter` solves all four:

- **DSML structured outputs for `Predict`, `ChainOfThought`, and `RLM`**: renders fields as `<｜DSML｜parameter name="..." string="true|false">...</｜DSML｜parameter>`. String fields (including multi-line Python code in `dspy.RLM`) pass verbatim without JSON or XML escaping and never collide with HTML/XML tags or `[[ ## ... ## ]]` markers, while typed non-string fields use JSON. RLM REPL outputs replay as `<tool_result>` blocks inside merged user turns for strict role alternation and KV prefix caching.
- **Native DSML tool calling with automatic DSML leak recovery**: for `dspy.ReAct` / `dspy.ToolCalls`, passes tool definitions natively even when DSPy's static model table reports `supports_function_calling=False`, activating the server's official DeepSeek-V4/V4.1 DSML template — and automatically parses any raw DSML (`v4`, `v4.1`, `v3.2`, or ASCII `|DSML|`) that leaks into `message.content` or reasoning blocks.
- **Text-native DSML fallback mode** (`use_native_function_calling=False`) for servers that reject `tools=[]`.
- **Reasoning resilience**: strips leaked `<think>` blocks, repairs fused `</｜DSML｜parameter name="...">` boundaries observed in long RLM generations, and rescues answers or tool calls routed into `ThinkingPart` / `reasoning_content`.

## Benchmark results (`deepseek-4.1-flash` on LunaRoute)

228 live runs on DSPy 3.5.1 against `openai/deepseek-4.1-flash` via LunaRoute (`https://gw.lunaroute.com/v1`, `temperature=0.0`), comparing stock `ChatAdapter`, `JSONAdapter`, `XMLAdapter`, and `DSMLAdapter` across 4 long-context RLM tasks (40K–192K chars, 5 runs each), 9 ReAct tool-calling scenarios (3 runs each), and 2 adversarial structured-output tasks (5 runs each). See [docs/benchmarks.md](docs/benchmarks.md) for methodology, scenario details, and trace forensics.

![Benchmark Overview: Task Success by Suite and Parse Failures](docs/figures/benchmark_overview.png)

### Overall (57 runs per adapter)

| Adapter | Overall Success | Long-Context RLM (20) | ReAct (27) | Structured (10) | Parse Fail / Run | Exec Fail / Run | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ChatAdapter` | 82% (47/57) | 50% (10/20) | 100% (27/27) | 100% (10/10) | 0.40 (23) | 0.02 | 5,002 |
| `JSONAdapter` | 54% (31/57) | 10% (2/20) | 70% (19/27) | 100% (10/10) | 0.72 (41) | 0.00 | 2,068 |
| `XMLAdapter` | 100% (57/57) | 100% (20/20) | 100% (27/27) | 100% (10/10) | 0.11 (6*) | 0.00 | 9,677 |
| **`DSMLAdapter`** | **100% (57/57)** | **100% (20/20)** | **100% (27/27)** | **100% (10/10)** | **0.00 (0)** | **0.00** | **8,812** |

*\*Stock `XMLAdapter` had 6 parse failures (5 in ReAct, 1 in RLM) that only succeeded because of hidden second LM calls via `use_json_adapter_fallback=True`. `DSMLAdapter` ran with `use_json_adapter_fallback=False` and recorded zero parse failures across all 57 runs, using 28% fewer tokens than `XMLAdapter` on ReAct (3,405 vs 4,711 avg tokens) and 4% fewer tokens on RLM (20,012 vs 20,869).*

### Long-Context RLM Suite (`dspy.RLM` + `LocalInterpreter`)

![Long-Context RLM Suite: Task Success Across 40K-192K Char Contexts](docs/figures/rlm_scenarios.png)

| Scenario | Context Size | `ChatAdapter` | `JSONAdapter` | `XMLAdapter` | **`DSMLAdapter`** |
|---|---:|---:|---:|---:|---:|
| `rlm_code_audit` | ~40K chars | 4/5 (80%) ⚠ | 0/5 (0%) ⚠ | 5/5 (100%) ⚠ | **5/5 (100%)** |
| `rlm_html_audit` | ~71K chars | 3/5 (60%) ⚠ | 1/5 (20%) ⚠ | 5/5 (100%) | **5/5 (100%)** |
| `rlm_multihop_docs` | ~109K chars | 0/5 (0%) ⚠ | 0/5 (0%) ⚠ | 5/5 (100%) | **5/5 (100%)** |
| `rlm_log_forensics` | ~192K chars | 3/5 (60%) ⚠ | 1/5 (20%) ⚠ | 5/5 (100%) | **5/5 (100%)** |

*(⚠ = parse failures occurred in this cell.)*

### ReAct Tool-Calling Efficiency & Reliability (`dspy.ReAct`, 9 Scenarios)

![ReAct Parse Failures and Token Footprint](docs/figures/react_efficiency.png)

| Adapter | ReAct Success (27) | Parse Failures | Avg Prompt Tokens | Avg Total Tokens | Avg Latency (s) |
|---|---:|---:|---:|---:|---:|
| `ChatAdapter` | 27/27 (100%) | 0 | 3,405 | 3,759 | 6.4 |
| `JSONAdapter` | 19/27 (70%) | 23 | 2,554 | 3,039 | 6.0 |
| `XMLAdapter` | 27/27 (100%) | 5* | 4,308 | 4,711 | 6.9 |
| **`DSMLAdapter`** | **27/27 (100%)** | **0** | **3,085** | **3,405** | **6.3** |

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

### LunaRoute + `deepseek-4.1-flash`

```python
import os
import dspy
from dspy_dsml_adapter import DSMLAdapter

lm = dspy.LM(
    "openai/deepseek-4.1-flash",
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

### `dspy.Predict` / `dspy.ChainOfThought`

```python
class Extract(dspy.Signature):
    text: str = dspy.InputField()
    summary: str = dspy.OutputField()
    tags: list[str] = dspy.OutputField()
    confidence: float = dspy.OutputField()

pred = dspy.Predict(Extract)(text="...")
```

## Configuration

```python
DSMLAdapter(
    callbacks=None,                     # list[BaseCallback]
    dialect="v4",                       # "v4" (default), "v4.1", or "v3.2"
    use_native_function_calling=True,   # True: native tools + DSML leak recovery
                                        # False: pure text-native DSML tool prompting
    parallel_tool_calls=None,           # Optional[bool] forwarded in native mode
    native_response_types=None,         # list[type] forwarded to base Adapter
    strict_parse=False,                 # True: raise AdapterParseError if no call found
    use_json_adapter_fallback=False,    # True: retry with JSONAdapter on parse error
)
```

**Why `dialect="v4"` is the default (even on DeepSeek-V4.1):**
Hosted DeepSeek-V4.1 gateways (such as LunaRoute or vLLM with `--tool-call-parser dsml_v41`) run a server-side V4.1 parser that intercepts spaced `<｜DSML｜ calls>` and `<｜DSML｜ parameter>` tags even on non-tool requests, stripping them from `message.content`. Unspaced V4 DSML (`<｜DSML｜parameter name="..." string="true|false">`) uses the exact same `｜DSML｜` special token and grammar, passes cleanly through V4.1 server parsers on `Predict` and `RLM` calls, and is followed reliably by DeepSeek-V4.1, V4, and V3.2. Meanwhile, the parser accepts **all** dialects (`v4`, `v4.1`, `v3.2`, and ASCII `|DSML|`) unconditionally. If you run against a raw/unparsed V4.1 endpoint without a server-side parser, you can opt into `DSMLAdapter(dialect="v4.1")`.

## How it compares

| | `ChatAdapter` | `JSONAdapter` | `XMLAdapter` | **`DSMLAdapter`** |
|---|---|---|---|---|
| Field delimiter | `[[ ## field ## ]]` | JSON object | `<field>...</field>` | `<｜DSML｜parameter name="..." string="true\|false">` |
| Verbatim code / HTML / quotes | Yes (can collide with `[[ ##`) | No (requires JSON escaping) | Can collide with `<tag>` | **Yes (`string="true"`, `｜DSML｜` token)** |
| Typed values (int/list/Pydantic) | Python/JSON heuristic | JSON | Nested `<item>` / `<entry>` XML | **Native DSML `string="false"` JSON** |
| Tool calling on custom V4.1 endpoints | Text JSON | Text JSON (`supports_function_calling=False`) | Text JSON inside XML | **Native tools + DSML leak recovery (or text DSML)** |
| RLM REPL output replay | `[[ ## repl_output ## ]]` | `[[ ## repl_output ## ]]` | `<repl_output>` | **`<tool_result>` in merged user turn** |
| `<think>` / reasoning rescue | — | — | Strips leading `<think>` | **Strips `<think>` + rescues thinking channel** |

## Compatibility

- **Models**: DeepSeek-V4, DeepSeek-V4-Flash, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, DeepSeek-V3.2.
- **Endpoints**: Any OpenAI-compatible Chat Completions or Responses endpoint (tested on LunaRoute `https://gw.lunaroute.com/v1`; works with DeepSeek API, vLLM, SGLang, llama.cpp, Ollama, LM Studio).
- **Python**: 3.12+
- **DSPy**: 3.5.1+

## Development & Reproducing Benchmarks

Run the unit and integration test suite:

```bash
pip install -e '.[dev]'
pytest tests/ -v
```

Reproduce the LunaRoute benchmarks:

```bash
export LUNAROUTE_API_KEY="your-key"
python -m harness.run_bench --suite rlm --runs 5 --workers 6 --max-tokens 6144
python -m harness.run_bench --suite react --runs 3 --workers 6 --max-tokens 4096
python -m harness.run_bench --suite structured --runs 5 --workers 6 --max-tokens 4096
python -m harness.analyze
python -m harness.plot_results
```

## License

MIT.
