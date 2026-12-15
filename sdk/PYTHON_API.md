# Python API

`pandora_lfm3_1p7b` · On-device text generation and multi-turn conversation SDK for LFM3-1.7B on Qualcomm NPU devices.

## Quick start

```python
from pandora_lfm3_1p7b import LanguageModel

with LanguageModel.from_pretrained("models") as model:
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

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `LanguageModel.from_pretrained` | `(model_dir, *, runtime=None, max_concurrency=1, async_init=False)` | `LanguageModel` | Load a model folder (with optional multi-slot concurrency and async context init) |
| `LanguageModel.capabilities` | property | `Mapping[str, Any]` | Read-only capability map |
| `LanguageModel.max_concurrency` | property | `int` | Configured concurrent slot limit (`>= 1`) |
| `LanguageModel.generate` | `(messages, *, max_new_tokens=None, do_sample=None, temperature=None, top_p=None, top_k=None, repetition_penalty=None, presence_penalty=None, frequency_penalty=None, thinking=False, return_audio=False, seed=None, past_key_values=None, tools=None, tool_choice=None, parallel_tool_calls=True, response_format=None)` | `GenerationResult` | Run a complete generation request |
| `LanguageModel.generate_stream` | `(messages, *, max_new_tokens=None, do_sample=None, temperature=None, top_p=None, top_k=None, repetition_penalty=None, presence_penalty=None, frequency_penalty=None, thinking=False, return_audio=False, seed=None, past_key_values=None, tools=None, tool_choice=None, parallel_tool_calls=True, response_format=None)` | `GenerationStream` | Stream incremental generation updates |
| `LanguageModel.count_tokens` | `(messages, *, thinking=False, return_audio=False, past_key_values=None, max_new_tokens=None, tools=None, tool_choice=None, parallel_tool_calls=True)` | `Mapping[str, Any]` | Count prompt tokens and context fit without running inference |
| `LanguageModel.close` | `()` | `None` | Release the model; safe to call twice |
| `DynamicCache` | `()` | `DynamicCache` | Create a reusable multi-turn cache |
| `DynamicCache.query` | `()` | `Mapping[str, Any]` | Inspect turn count, `system_tokens`, `turn_tokens`, history tokens, capacity, remaining tokens and validity |
| `DynamicCache.reset` | `()` | `None` | Clear conversation state (including system prompt) without touching the NPU; recovers an invalid cache |
| `DynamicCache.rebuild` | `(*, system=None, retain_from_turn=0)` | `DynamicCache` | Rebuild into a new cache with a new system prompt and/or retained tail turns |
| `DynamicCache.save` | `(path)` | `Mapping[str, Any]` | Persist KV/recurrent state and history to a directory |
| `DynamicCache.load` | `(path, model)` | `DynamicCache` | Restore a saved cache bound to `model` |
| `DynamicCache.close` | `()` | `None` | Release the cache; safe to call twice |
| `GenerationStream.cancel` | `()` | `None` | Request early cancellation of an active stream |
| `GenerationStream.result` | property | `GenerationResult` | Final result after the stream completes |
| `GenerationStream.close` | `()` | `None` | Release stream resources; safe to call twice |

## Parameters

### `LanguageModel.from_pretrained`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `model_dir` | `str \| os.PathLike[str]` | required | directory path | Model folder containing `models.json`, shared resources, and the device target |
| `runtime` | `Runtime \| None` | `None` | `Runtime` or `None` | Optional external runtime configuration; `None` uses the SDK default runtime |
| `max_concurrency` | `int` | `1` | `>= 1` | Maximum concurrent inference slots sharing one copy of model weights (`hot_slots=1` on 32-bit DSP PD SoCs) |
| `async_init` | `bool` | `False` | `True` / `False` | Opt-in asynchronous QNN context initialization to speed up multi-shard model loading; non-`bool` raises `InvalidInputError`. Exposed in `model.capabilities["async_init"]` |

### `generate` and `generate_stream`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `messages` | `Sequence[Mapping[str, Any]]` | required | non-empty list | Chat messages with `role` (`"system"`, `"user"`, `"assistant"`, `"tool"`) and UTF-8 `content` (plus optional `tool_calls` on `"assistant"` and `tool_call_id`/`name` on `"tool"`) |
| `max_new_tokens` | `int \| None` | `None` | `1..context_capacity` or `None` | Maximum tokens to generate; `None` applies no artificial cap and stops at EOS or usable context |
| `do_sample` | `bool \| None` | `None` | `True` / `False` | Sampling toggle; `None` uses greedy decoding (`False`) |
| `temperature` | `float \| None` | `None` | `> 0` | Sampling temperature; `None` defaults to `1.0` when `do_sample=True`. Raises `InvalidInputError` when effective `do_sample=False` |
| `top_p` | `float \| None` | `None` | `(0, 1]` | Nucleus sampling cutoff; `None` defaults to `1.0` when `do_sample=True`. Raises `InvalidInputError` when effective `do_sample=False` |
| `top_k` | `int \| None` | `None` | `>= 1` | Top-k sampling cutoff; `None` disables top-k filtering (`0`) when `do_sample=True`. Raises `InvalidInputError` when effective `do_sample=False` |
| `repetition_penalty` | `float \| None` | `None` | `> 0` | Repetition penalty over the last 64 tokens of the full sequence (prompt, earlier turns and generated tokens); `None` defaults to `1.0` (disabled). Applies under greedy decoding too |
| `presence_penalty` | `float \| None` | `None` | `-2..2` | OpenAI presence penalty over the generated tokens among the last 64; `None` defaults to `0` (disabled) |
| `frequency_penalty` | `float \| None` | `None` | `-2..2` | OpenAI frequency penalty over the generated tokens among the last 64; `None` defaults to `0` (disabled) |
| `thinking` | `bool` | `False` | `True` / `False` | Enable thinking mode; reasoning is returned in `thinking` / `thinking_delta` |
| `return_audio` | `bool` | `False` | `False` | Not supported by this text-only model; passing `True` raises `UnsupportedFeatureError` |
| `seed` | `int \| None` | `None` | `0..2147483647` | Random seed for `do_sample=True`, applied at the start of every request; `None` uses `42`. The same seed and input give the same output at any `max_concurrency`; no effect under greedy decoding |
| `past_key_values` | `DynamicCache \| None` | `None` | `DynamicCache` | Multi-turn cache bound to the same `LanguageModel` instance |
| `tools` | `Sequence[Mapping[str, Any]] \| None` | `None` | OpenAI function tools list | Function tool definitions (`{"type": "function", "function": {"name", "description", "parameters"}}`) |
| `tool_choice` | `str \| Mapping[str, Any] \| None` | `None` | `"auto"`, `"none"`, `"required"`, or `{"type": "function", "function": {"name": ...}}` | Controls whether and which tool may be called; `None` defaults to `"auto"` when `tools` is provided |
| `parallel_tool_calls` | `bool` | `True` | `True` / `False` | Allow emitting multiple tool calls in a single turn; non-`bool` raises `InvalidInputError` |
| `response_format` | `Mapping[str, Any] \| None` | `None` | `{"type": "text" \| "json_object" \| "json_schema", ...}` | Optional grammar-constrained output format; `"json_schema"` takes `{"name": ..., "schema": ...}` |

Omitting sampling parameters defaults to greedy decoding (`do_sample=False`, `max_new_tokens=None`). Official recommended sampling parameters recorded in `models.json` (`recommended_generation`, sourced from `LiquidAI/LFM3-1.7B` `README.md` and `generation_config.json`): `do_sample=True`, `temperature=0.1`, `top_k=50`, `repetition_penalty=1.1`.

### `count_tokens`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `messages` | `Sequence[Mapping[str, Any]]` | required | non-empty list | Messages formatted with the same chat template as `generate` |
| `thinking` | `bool` | `False` | `True` / `False` | Match thinking prompt formatting |
| `return_audio` | `bool` | `False` | `False` | Passing `True` raises `UnsupportedFeatureError` |
| `past_key_values` | `DynamicCache \| None` | `None` | `DynamicCache` | Optional cache whose `cached_tokens` are accounted for without mutation |
| `max_new_tokens` | `int \| None` | `None` | `>= 0` or `None` | Reserved output tokens when computing `fits` |
| `tools` | `Sequence[Mapping[str, Any]] \| None` | `None` | OpenAI function tools list | Optional tool definitions whose system prompt overhead is included in the token count |
| `tool_choice` | `str \| Mapping[str, Any] \| None` | `None` | `"auto"` / `"none"` / `"required"` / function dict | Match tool prompt formatting |
| `parallel_tool_calls` | `bool` | `True` | `True` / `False` | Match tool prompt formatting |

### `DynamicCache.rebuild`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `system` | `str \| None` | `None` | string or `None` | `None` uses the default system prompt (`"You are a helpful assistant trained by Liquid AI."`); `""` renders an empty system segment |
| `retain_from_turn` | `int` | `0` | `0..turns` | Zero-based turn index to keep from; passing `turns` drops all turns |

## Results and cleanup

### `GenerationResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | Final assistant reply text |
| `finish_reason` | `str` | `"stop"`, `"length"`, `"cancelled"`, or `"tool_calls"` |
| `thinking` | `str` | Reasoning text when `thinking=True`, otherwise `""` |
| `audio` | `None` | Always `None` (text-only model) |
| `tool_calls` | `list[dict[str, Any]]` | Flat list of tool calls `[{"id": str, "name": str, "arguments": str}]` (empty when none) |
| `statistics` | `Mapping[str, Any]` | Read-only generation metrics (prefill, cached tokens, generated tokens, timing) |

### `StreamUpdate`

| Field | Type | Meaning |
| --- | --- | --- |
| `delta` | `str` | Incremental reply text for this step |
| `text` | `str` | Cumulative reply text so far |
| `finish_reason` | `str \| None` | `None` while streaming, or `"stop"` / `"length"` / `"cancelled"` / `"tool_calls"` on the final update |
| `thinking_delta` | `str` | Incremental reasoning text when `thinking=True` |
| `thinking` | `str` | Cumulative reasoning text so far |
| `audio_delta` | `None` | Always `None` |
| `tool_call_deltas` | `list[dict[str, Any]]` | Incremental tool call deltas `[{"index", "id", "name", "arguments"}]` |

### Errors

| Exception | When |
| --- | --- |
| `InvalidInputError` | Invalid arguments, malformed messages, template control tokens in system text, sampling options with `do_sample=False`, or context overflow (`.code == "context_length_exceeded"`) |
| `UnsupportedFeatureError` | Requesting an unsupported capability such as `return_audio=True` |
| `ModelPackageError` | Missing or mismatched model files, wrong SoC target, or invalid `models.json` |
| `AuthorizationError` | Aidlux LMS activation check failed |
| `ResourceError` | Runtime or memory allocation failure |
| `BackendError` | Underlying QNN/Genie execution error |
| `StateError` | Using a closed model/cache/stream, reading `stream.result` before completion, or using handles after `fork()` |
| `BusyError` | Starting a concurrent request while another stream or generation is active on the same model |

All exceptions inherit from `PandoraError` and expose `.category`.

### Lifecycle

Use `with` blocks or call `close()` explicitly in reverse order: close active streams first, then caches, then `LanguageModel`, then any external `Runtime`. Returned strings and mappings are owned by Python and remain valid after `close()`.

```python
with LanguageModel.from_pretrained("models") as model:
    with model.generate_stream([{"role": "user", "content": "Hello!"}], max_new_tokens=64) as stream:
        for update in stream:
            print(update.delta, end="", flush=True)
        result = stream.result
```

To stop a stream early, call `stream.cancel()` and exit the `with` block; partial output is committed to `past_key_values` if one was attached, while backend errors roll back the failed turn.

## Advanced

- **Capabilities**: inspect `model.capabilities` (read-only mapping) for `context_capacity` (`8192`), `context_usable_tokens` (`8158`), `default_system_prompt`, `async_init` (`True` / `False`), `thinking`, `thinking_history` (`"upstream"`), `tools` (`True`), `parallel_tool_calls` (`True`), `tool_format` (`"lfm3"`), `response_format` (`("text", "json_object", "json_schema")`), and cache features.
- **Tool calling and structured output**: pass `tools` / `tool_choice` / `parallel_tool_calls` to `generate()` or `generate_stream()`. When `result.finish_reason == "tool_calls"`, execute the requested functions locally and pass `{"role": "tool", "tool_call_id": ..., "name": ..., "content": ...}` messages in the next turn; with `past_key_values=cache`, the KV state is committed and reused on the follow-up turn (`cached_tokens > 0`). Pass `response_format={"type": "json_object"}` or `{"type": "json_schema", "json_schema": {"name": ..., "schema": ...}}` for grammar-constrained JSON output.
- **System prompt**: omitting a `system` message uses `"You are a helpful assistant trained by Liquid AI."`. Passing `{"role": "system", "content": ""}` renders an explicit empty system segment. A `system` message is only allowed as `messages[0]` on a fresh conversation.
- **Multi-turn cache and snapshots**: pass `past_key_values=DynamicCache()` across turns, call `cache.query()` (including per-turn `system_tokens` and `turn_tokens`), `cache.reset()` (clears the conversation immediately without touching the NPU so you can restart or re-seed a trimmed history), `cache.rebuild(...)` (which returns a new cache; close the old one separately), or persist across sessions with `cache.save(dir)` and `DynamicCache.load(dir, model)`.
- **Hardware settings**: see [Runtime](RUNTIME_API.md) for CPU affinity, QNN performance mode, priority and NPU device selection.
- **Runnable examples**: see [examples](../examples/README.md).
