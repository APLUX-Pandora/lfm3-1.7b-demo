# C ABI

Native C99 interface for `pandora_lfm3_1p7b` (`sdk/include/pandora_lfm3_1p7b.h`).

## Build and link

Install the bundled `pandora-runtime` wheel first (provides `libpandora_runtime.so.5`):

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
```

The SDK delivers a single statically-merged native library `sdk/lib/libpandora_lfm3_1p7b.so` together with the Hexagon DSP skel libraries under `sdk/lib/pnpu/`.

Compile and link a C application from the Demo root:

```bash
RT_DIR=$(python3 -c 'import pandora_runtime, pathlib; print(pathlib.Path(pandora_runtime.__file__).resolve().parent)')
gcc -O2 -I sdk/include examples/c/text_chat.c   -L sdk/lib -lpandora_lfm3_1p7b   -L "$RT_DIR" -l:libpandora_runtime.so.5   -Wl,-rpath,'$ORIGIN/sdk/lib' -Wl,-rpath,"$RT_DIR"   -o text_chat
```

## Lifecycle

1. Optionally create a `pandora_runtime_t` via `pandora_runtime.h` (or pass `NULL` for defaults).
2. Open the model with `lfm3_model_open_json(model_file, runtime, options_json, &model, err, sizeof(err))` (or `lfm3_model_open`).
3. Run `lfm3_generate`, `lfm3_generate_json`, `lfm3_stream_create` / `lfm3_stream_next`, or `lfm3_stream_create_json` / `lfm3_stream_next_json`.
4. Destroy streams (`lfm3_stream_destroy`), then caches (`lfm3_cache_destroy`), then the model (`lfm3_model_destroy`), then any external runtime.

## Functions

- `lfm3_sdk_version()` — returns the SDK version string (`"2.0.0"`).
- `lfm3_generate_options_default()` — returns default `lfm3_generate_options_t` (greedy, unlimited length).
- `lfm3_model_open` / `lfm3_model_open_ex` / `lfm3_model_open_json` — open an encrypted `.pnpu` model. Supported `options_json` fields: `"model_file"`, `"max_concurrency"` (default `1`), `"async_init"` (default `true`), `"load_threads"` (`1..16`, default `3`), `"context_length"` (`"auto"` or `512..131072`), `"kv_cache_type"` (`"auto"`/`"q8_0"`/`"f16"`).
- `lfm3_model_capabilities_json` / `lfm3_model_last_statistics_json` — query JSON metadata and timings.
- `lfm3_count_tokens_json` / `lfm3_count_tokens_request_json` — plan prompt token counts without inference.
- `lfm3_cache_create` / `lfm3_cache_query_json` / `lfm3_cache_reset` / `lfm3_cache_rebuild` / `lfm3_cache_save` / `lfm3_cache_load` / `lfm3_cache_destroy` — multi-turn KV/recurrent cache management.
- `lfm3_stream_create` / `lfm3_stream_next` / `lfm3_stream_cancel` / `lfm3_stream_statistics_json` / `lfm3_stream_destroy` — struct-based streaming.
- `lfm3_stream_create_json` / `lfm3_stream_next_json` / `lfm3_generate_json` / `lfm3_string_free` — JSON request/event API supporting `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, and `prefill_error_threshold` (`0..99`, default `0`).
- `lfm3_generate` / `lfm3_result_free` — synchronous generation.

## Error codes

| Status | Value | Meaning |
| --- | --- | --- |
| `LFM3_OK` | `0` | Success |
| `LFM3_ERROR_INVALID_ARGUMENT` | `1` | Invalid argument, JSON, or invalid/tampered/unencrypted model file |
| `LFM3_ERROR_UNSUPPORTED_FEATURE` | `2` | Unsupported feature or runtime setting |
| `LFM3_ERROR_MODEL_PACKAGE` | `3` | Model file not found |
| `LFM3_ERROR_AUTHORIZATION` | `4` | Aidlux LMS authorization failure |
| `LFM3_ERROR_RUNTIME` | `5` | Runtime/hardware resource error |
| `LFM3_ERROR_BACKEND` | `6` | Native PNPU execution failure |
| `LFM3_ERROR_STATE` | `7` | Invalid lifecycle state |
| `LFM3_ERROR_BUSY` | `8` | Concurrent access on an active cache or busy model |
| `LFM3_ERROR_CLOSED` | `9` | Handle already closed |
| `LFM3_ERROR_INTERNAL` | `10` | Internal error |
| `LFM3_ERROR_CONTEXT_LENGTH_EXCEEDED` | `11` | Input exceeds context window |

## Threads and ownership

- `lfm3_model_t` is thread-safe for concurrent requests up to `max_concurrency`.
- A `lfm3_cache_t` must not be used concurrently by two active streams.
- Outputs from `lfm3_generate` must be freed with `lfm3_result_free`; strings from `*_json` must be freed with `lfm3_string_free`.

## Example

See [examples/c/text_chat.c](../examples/c/text_chat.c).
