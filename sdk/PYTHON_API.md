# Python API

`pandora_lfm3_1p7b` · Public Python API for LFM3-1.7B on Qualcomm NPU (PNPU backend).

## Quick start

```python
from pandora_lfm3_1p7b import LanguageModel

with LanguageModel.from_pretrained("models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu") as model:
    result = model.generate(
        [{"role": "user", "content": "My name is Alice. What is the capital of France?"}],
        max_new_tokens=128,
        do_sample=True,
        temperature=0.1,
        top_k=50,
        repetition_penalty=1.1,
    )
    print(result.text, result.finish_reason)
```

## API overview

| Symbol | Purpose |
| --- | --- |
| `LanguageModel.from_pretrained(model_file, *, context_length="auto", kv_cache_type="auto", runtime=None, max_concurrency=1, async_init=True, load_threads=3)` | Load an encrypted `.pnpu` model file |
| `model.generate(messages, *, ...)` | Synchronous generation returning `GenerationResult` |
| `model.generate_stream(messages, *, ...)` | Streaming generation yielding `StreamUpdate` chunks; `.result` holds final `GenerationResult` |
| `model.count_tokens(messages, *, ...)` | Exact prompt token and context-budget planning without running inference |
| `model.capabilities` | Read-only capability dictionary |
| `model.max_concurrency` | Configured concurrency limit (`int`) |
| `DynamicCache()` | Reusable multi-turn KV/recurrent cache (`query()`, `reset()`, `rebuild()`, `save()`, `DynamicCache.load()`) |
| `Runtime`, `CpuOptions`, `PnpuOptions`, `RuntimeNativeError` | Hardware runtime controls (see [Runtime API](RUNTIME_API.md)) |
| `InputError`, `InvalidInputError`, `UnsupportedFeatureError`, `ModelPackageError`, `ResourceError`, `AuthorizationError`, `BackendError`, `StateError`, `BusyError`, `PandoraError` | Typed SDK exceptions (`InputError` is the primary input validation error; `InvalidInputError` is an alias) |

## Parameters

### Loading options (`from_pretrained`)

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model_file` | `str \| PathLike` | required | Path to an encrypted `.pnpu` model file |
| `context_length` | `int \| "auto"` | `"auto"` | Context capacity (`"auto"` resolves to `8192`; integer range `512..131072`, capped by model train context) |
| `kv_cache_type` | `"auto" \| "q8_0" \| "f16"` | `"auto"` | KV cache precision (`"auto"` resolves to `"q8_0"`) |
| `runtime` | `Runtime \| None` | `None` | Optional shared `Runtime` (see [Runtime API](RUNTIME_API.md)) |
| `max_concurrency` | `int` | `1` | Maximum concurrent inference slots (`>= 1`) |
| `async_init` | `bool` | `True` | Enable parallel model initialization |
| `load_threads` | `int` | `3` | Parallel load threads (`1..16`; effective when `async_init=True`) |

### Generation parameters (`generate` / `generate_stream`)

Omitting sampling parameters defaults to **greedy decoding** (`do_sample=False`, `temperature=1.0`, `top_p=1.0`, `top_k=0`, `repetition_penalty=1.0`, `presence_penalty=0.0`, `frequency_penalty=0.0`, `seed=42`, `max_new_tokens=None` unlimited).

Recommended sampling profile from upstream `LiquidAI/LFM3-1.7B` (`models.json` `recommended_generation.default`):

| Parameter | SDK default | Recommended value |
| --- | --- | --- |
| `do_sample` | `False` (greedy) | `True` |
| `temperature` | `1.0` | `0.1` |
| `top_k` | `0` (off) | `50` |
| `repetition_penalty` | `1.0` (off) | `1.1` |

Full parameter reference:

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `messages` | `Sequence[Mapping]` | required | Non-empty message list (`system`, `user`, `assistant`, `tool`) |
| `max_new_tokens` | `int \| None` | `None` | Maximum generated tokens (`None` = unlimited until EOS or context limit) |
| `do_sample` | `bool \| None` | `None` (`False`) | Enable stochastic sampling |
| `temperature` | `float \| None` | `None` (`1.0`) | Sampling temperature (`> 0`) |
| `top_p` | `float \| None` | `None` (`1.0`) | Nucleus sampling probability (`(0, 1]`) |
| `top_k` | `int \| None` | `None` (`0`) | Top-K cutoff (`>= 1` when set) |
| `repetition_penalty` | `float \| None` | `None` (`1.0`) | Repetition penalty over last 64 tokens (`> 0`) |
| `presence_penalty` | `float \| None` | `None` (`0.0`) | Presence penalty over generated tokens (`[-2, 2]`) |
| `frequency_penalty` | `float \| None` | `None` (`0.0`) | Frequency penalty over generated tokens (`[-2, 2]`) |
| `seed` | `int \| None` | `None` (`42`) | Deterministic RNG seed (`0..2147483647`) |
| `prefill_error_threshold` | `int \| None` | `None` (`0`) | Per-request adaptive prefill accuracy threshold (`0..99`; `0` = full-speed default, `10` or `20` for high-precision prompts; resets to `0` when omitted) |
| `thinking` | `bool` | `False` | Enable `<think>` reasoning trace returned separately in `result.thinking` |
| `past_key_values` | `DynamicCache \| None` | `None` | Multi-turn KV/recurrent cache |
| `tools` | `Sequence[Mapping] \| None` | `None` | OpenAI-format function tool definitions |
| `tool_choice` | `str \| Mapping \| None` | `None` | `"auto"`, `"none"`, `"required"`, or `{"type": "function", "function": {"name": "..."}}` |
| `parallel_tool_calls` | `bool` | `True` | Allow multiple tool calls in a single turn |
| `response_format` | `Mapping \| None` | `None` | `{"type": "text"}`, `{"type": "json_object"}`, or `{"type": "json_schema", "json_schema": {...}}` |

### Default system prompt

When no `system` message is passed on the first turn, the SDK aligns with the upstream chat template and uses an empty default system prompt (`""`, exposed in `model.capabilities["default_system_prompt"]`).
Passing `{"role": "system", "content": ""}` likewise renders an empty system segment.

## Results and cleanup

### `GenerationResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | Final visible assistant text |
| `thinking` | `str \| None` | Optional `<think>` reasoning trace when `thinking=True` |
| `audio` | `None` | Always `None` for this text-only model |
| `tool_calls` | `list[dict] \| None` | Parsed tool calls when `tools` are invoked |
| `finish_reason` | `str` | `"stop"`, `"length"`, `"cancelled"`, or `"tool_calls"` |
| `statistics` | `dict` | `prompt_tokens`, `context_tokens`, `new_prefill_tokens`, `cached_tokens`, `generated_tokens`, `prefill_ms`, `prefill_tokens_per_second`, `lm_ttft_ms`, `decode_tokens_per_second`, `prefill_error_threshold`, `total_native_request_ms` |

`StreamUpdate` (yielded by `generate_stream`) exposes `delta`, `text`, `thinking_delta`, `thinking`, `audio_delta` (`None`), `tool_call_deltas`, and `finish_reason`.

### Errors

All SDK exceptions inherit from `PandoraError` and expose `.category` (`"input"`, `"unsupported"`, `"resource"`, `"authorization"`, `"backend"`, `"closed"`, `"busy"`, `"internal"`).

| Exception | When |
| --- | --- |
| `InputError` (`InvalidInputError`) | Invalid arguments, non-`.pnpu` file, tampered `.pnpu` header, unencrypted downgraded `.pnpu` package, or context exceeding available capacity (`code="context_length_exceeded"`) |
| `UnsupportedFeatureError` | Unsupported option or non-PNPU hardware runtime configuration |
| `ModelPackageError` | Missing, unreadable, or incompatible model package |
| `ResourceError` | Memory or native resource allocation failure |
| `AuthorizationError` | Aidlux LMS license verification failure |
| `BackendError` | Native inference execution error |
| `StateError` | Operation called on a closed model, cache, or stream |
| `BusyError` | All concurrency slots are busy or cache is currently in use |

### Lifecycle

Returned `GenerationResult` and `StreamUpdate` objects own plain Python values and remain valid after the stream or model closes. When exiting a stream early, close it (or exit its `with` block) to cancel generation cleanly. Always close streams first, then caches, then the model, then any external `Runtime`:

```python
with LanguageModel.from_pretrained("models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu") as model:
    with model.generate_stream([{"role": "user", "content": "Hello"}]) as stream:
        for update in stream:
            print(update.delta, end="", flush=True)
```

## Advanced

- **Multi-turn cache & reset**: Create `DynamicCache()`, pass as `past_key_values=cache`, inspect budget via `cache.query()` (`system_tokens`, `turn_tokens`, `remaining_tokens`), save/load via `cache.save(dir)` / `DynamicCache.load(dir, model)`, rebuild via `cache.rebuild(system=..., retain_from_turn=...)`, or clear immediately via `cache.reset()`.
- **Concurrency**: Load with `max_concurrency=2` (or higher) to serve concurrent streaming requests and isolated `DynamicCache` sessions from a single model instance.
