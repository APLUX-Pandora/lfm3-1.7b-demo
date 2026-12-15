# C ABI

`sdk/include/pandora_lfm3_1p7b.h` · `sdk/lib/libpandora_lfm3_1p7b.so` · Native C ABI for running LFM3-1.7B on Qualcomm NPU devices.

## Build and link

From the Demo root, compile against the shipped header and library; the library carries its QNN runtime:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lpandora_lfm3_1p7b -Wl,-rpath,'$ORIGIN/sdk/lib' -o your_app
```

## Lifecycle

```text
pandora_runtime_create (optional)
  -> lfm3_model_open / lfm3_model_open_ex / lfm3_model_open_json
     -> lfm3_cache_create / lfm3_cache_load (optional)
     -> lfm3_generate / lfm3_generate_json
        OR  lfm3_stream_create / lfm3_stream_create_json -> lfm3_stream_next / lfm3_stream_next_json ... -> lfm3_stream_destroy
     -> lfm3_result_free (for lfm3_generate) / lfm3_string_free (for JSON-request outputs)
     -> lfm3_cache_destroy
  -> lfm3_model_destroy
-> pandora_runtime_destroy (if created externally)
```

Destroy handles in reverse order. If `lfm3_generate` or `lfm3_stream_create` fails with an argument or context error, the model and any attached cache remain valid and can be retried after fixing the input. On a cancelled or length-limited stream, partial output is committed to the attached cache; on a backend error, the failed turn is rolled back.

`lfm3_generate_options_default()` sets `max_new_tokens=-1`, `do_sample=-1`, `temperature=NaN`, `top_p=NaN`, `top_k=-1`, `repetition_penalty=NaN`, `thinking=0`, `seed=0`, `presence_penalty=NaN`, `frequency_penalty=NaN`, resolving to greedy decoding by default (`do_sample=0`, `temperature=1.0`, `top_p=1.0`, `top_k=0`, `repetition_penalty=1.0`, `presence_penalty=0`, `frequency_penalty=0`). `seed=0` samples with seed 42; explicit seeds use `1..2147483647`, bit 63 marks an explicit seed 0, and bits 31..62 must be 0. `presence_penalty` and `frequency_penalty` must be in `[-2, 2]`. Penalties look at the last 64 tokens of the full sequence; `presence_penalty` and `frequency_penalty` count only generated tokens. Passing explicit `temperature`, `top_p`, or `top_k` while effective `do_sample == 0` returns `LFM3_ERROR_INVALID_ARGUMENT`.

## Functions

| Function | Purpose | Returns |
| --- | --- | --- |
| `lfm3_sdk_version` | Return the SDK version string | `const char*` |
| `lfm3_generate_options_default` | Return an initialized default `lfm3_generate_options_t` | `lfm3_generate_options_t` |
| `lfm3_model_open` | Open a model folder with an optional external `pandora_runtime_t*` | `lfm3_status_t` |
| `lfm3_model_open_ex` | Open a model folder with an optional external `pandora_runtime_t*` and `max_concurrency` (`>= 1`) | `lfm3_status_t` |
| `lfm3_model_open_json` | Open a model folder with an optional external `pandora_runtime_t*` and JSON options (`max_concurrency` default `1`, `async_init` boolean default `false`; non-boolean returns `LFM3_ERROR_INVALID_ARGUMENT`) | `lfm3_status_t` |
| `lfm3_model_destroy` | Destroy a model handle (`NULL`-safe) | `void` |
| `lfm3_model_capabilities_json` | Write the model capability JSON (including `max_concurrency` and `async_init`) into `out_buf` | `lfm3_status_t` |
| `lfm3_model_last_statistics_json` | Write the last generation statistics JSON into `out_buf` | `lfm3_status_t` |
| `lfm3_count_tokens_json` | Count prompt tokens and context fit as JSON without inference | `lfm3_status_t` |
| `lfm3_cache_create` | Create an empty multi-turn cache bound to `model` | `lfm3_status_t` |
| `lfm3_cache_destroy` | Destroy a cache handle (`NULL`-safe) | `void` |
| `lfm3_cache_query_json` | Write cache status JSON (`turns`, `system_tokens`, `turn_tokens`, capacity, `valid`) | `lfm3_status_t` |
| `lfm3_cache_reset` | Clear conversation state (including system prompt) without touching the NPU | `lfm3_status_t` |
| `lfm3_cache_rebuild` | Rebuild a cache into a new cache handle with a new system prompt and/or `retain_from_turn` | `lfm3_status_t` |
| `lfm3_cache_save` | Persist cache state and history to a directory | `lfm3_status_t` |
| `lfm3_cache_load` | Restore a saved cache bound to `model` | `lfm3_status_t` |
| `lfm3_stream_create` | Start a streaming generation request | `lfm3_status_t` |
| `lfm3_stream_next` | Read the next stream event | `1` event, `0` done, `< 0` negated `lfm3_status_t` |
| `lfm3_stream_cancel` | Request cancellation of an active stream | `void` |
| `lfm3_stream_statistics_json` | Write per-stream generation statistics JSON into `out_buf` | `lfm3_status_t` |
| `lfm3_stream_destroy` | Destroy a stream handle (`NULL`-safe) | `void` |
| `lfm3_generate` | Run a synchronous generation request | `lfm3_status_t` |
| `lfm3_result_free` | Free buffers owned by `lfm3_result_t` | `void` |
| `lfm3_count_tokens_request_json` | Count prompt tokens and context fit from a JSON request (including `tools` overhead) | `lfm3_status_t` |
| `lfm3_stream_create_json` | Start a streaming generation request from a JSON payload (`messages`, `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, sampling) | `lfm3_status_t` |
| `lfm3_stream_next_json` | Read the next stream event as a heap-allocated JSON string (`delta`, `text`, `thinking_delta`, `thinking`, `tool_call_deltas`, `tool_calls`, `finish_reason`) | `1` event, `0` done, `< 0` negated `lfm3_status_t` |
| `lfm3_generate_json` | Run a synchronous generation request from a JSON payload and return a heap-allocated result JSON string | `lfm3_status_t` |
| `lfm3_string_free` | Free a heap-allocated string returned by `lfm3_stream_next_json` or `lfm3_generate_json` (`NULL`-safe) | `void` |

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `LFM3_OK` (0) | Success | Continue |
| `LFM3_ERROR_INVALID_ARGUMENT` (1) | Null/invalid arguments, bad roles, control tokens in system text, or invalid sampling combination | Fix the request inputs and retry |
| `LFM3_ERROR_UNSUPPORTED_FEATURE` (2) | Requested feature is not supported | Remove the unsupported option |
| `LFM3_ERROR_MODEL_PACKAGE` (3) | Missing/corrupt model files or SoC target mismatch | Verify the downloaded model folder matches this device |
| `LFM3_ERROR_AUTHORIZATION` (4) | Aidlux LMS activation failed | Check `sudo lms check` on the device |
| `LFM3_ERROR_RUNTIME` (5) | Runtime configuration or hardware setting error | Fix the `pandora_runtime_t` options |
| `LFM3_ERROR_BACKEND` (6) | QNN/Genie inference failure | Inspect `err_buf`; retry or reopen the model |
| `LFM3_ERROR_STATE` (7) | Invalid object state or use after `fork()` | Respect handle lifecycle and process boundaries |
| `LFM3_ERROR_BUSY` (8) | Another generation or stream is active on this model | Finish or cancel the active request first |
| `LFM3_ERROR_CLOSED` (9) | Handle has already been closed | Open a new handle before calling again |
| `LFM3_ERROR_INTERNAL` (10) | Unexpected internal error | Inspect `err_buf` and report if reproducible |
| `LFM3_ERROR_CONTEXT_LENGTH_EXCEEDED` (11) | Prompt exceeds usable context window | Shorten the prompt or rebuild the cache to drop older turns |

## Threads and ownership

- With `max_concurrency == 1` (default `lfm3_model_open`), one active generation or stream is allowed per `lfm3_model_t` at a time; concurrent calls return `LFM3_ERROR_BUSY`. With `lfm3_model_open_ex(..., max_concurrency > 1)`, multiple threads may run concurrent streams and independent `lfm3_cache_t` handles on one model instance (at most one active stream per `lfm3_cache_t`). The streams share one copy of the model weights and take turns on the NPU: one stream's KV cache is resident at a time and the others are swapped in from device memory every few tokens. `lfm3_stream_cancel` may be called from another thread while `lfm3_stream_next` is running.
- `lfm3_result_t.text` and `lfm3_result_t.thinking` are heap-allocated by the library and must be released with `lfm3_result_free`.
- Strings returned by `lfm3_stream_next_json` and `lfm3_generate_json` are heap-allocated by the library and must be released with `lfm3_string_free`. `lfm3_finish_reason_t` includes `LFM3_FINISH_TOOL_CALLS` (`4`).
- Pointers inside `lfm3_stream_event_t` (`delta`, `text`, `thinking_delta`, `thinking`) are owned by the stream and remain valid only until the next `lfm3_stream_next` call or `lfm3_stream_destroy`.
- `lfm3_cache_rebuild` allocates a new `lfm3_cache_t`; the caller must destroy both the old and new cache handles separately.
- Handles must not be used across `fork()`.

## Example

A complete program is in [examples/c/text_chat.c](../examples/c/text_chat.c).
