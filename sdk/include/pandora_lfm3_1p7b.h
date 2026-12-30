/* Copyright (c) 2026 APLUX. Licensed under Pandora Model SDK Agreement. */
#ifndef PANDORA_LFM3_1P7B_H
#define PANDORA_LFM3_1P7B_H

#include <stddef.h>
#include <stdint.h>

#include "pandora_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LFM3_API __attribute__((visibility("default")))
#else
#define LFM3_API
#endif

typedef struct lfm3_model lfm3_model_t;
typedef struct lfm3_cache lfm3_cache_t;
typedef struct lfm3_stream lfm3_stream_t;

typedef enum lfm3_status {
    LFM3_OK = 0,
    LFM3_ERROR_INVALID_ARGUMENT = 1,
    LFM3_ERROR_UNSUPPORTED_FEATURE = 2,
    LFM3_ERROR_MODEL_PACKAGE = 3,
    LFM3_ERROR_AUTHORIZATION = 4,
    LFM3_ERROR_RUNTIME = 5,
    LFM3_ERROR_BACKEND = 6,
    LFM3_ERROR_STATE = 7,
    LFM3_ERROR_BUSY = 8,
    LFM3_ERROR_CLOSED = 9,
    LFM3_ERROR_INTERNAL = 10,
    LFM3_ERROR_CONTEXT_LENGTH_EXCEEDED = 11
} lfm3_status_t;

typedef enum lfm3_finish_reason {
    LFM3_FINISH_NONE = 0,
    LFM3_FINISH_STOP = 1,
    LFM3_FINISH_LENGTH = 2,
    LFM3_FINISH_CANCELLED = 3,
    LFM3_FINISH_TOOL_CALLS = 4
} lfm3_finish_reason_t;

typedef struct lfm3_message {
    const char* role;     /* "system", "user", or "assistant" */
    const char* content;  /* UTF-8 text (non-null) */
} lfm3_message_t;

typedef struct lfm3_generate_options {
    int32_t max_new_tokens;      /* -1 = no artificial cap (until EOS or usable context), else 1..context_capacity */
    int32_t do_sample;           /* -1 = default (0, greedy), 0 = false, 1 = true */
    float temperature;           /* NaN = default (1.0) */
    float top_p;                 /* NaN = default (1.0) */
    int32_t top_k;               /* -1 = default (0, off) */
    float repetition_penalty;    /* NaN = default (1.0, off); > 0 */
    int32_t thinking;            /* 0 = false (default), 1 = true */
    uint64_t seed;               /* 0 = default (42); else 1..2147483647 (bit 63 marks explicit seed 0; bits 31..62 must be 0) */
    lfm3_cache_t* past_key_values;
    float presence_penalty;      /* NaN = default (0, off); -2..2, generated tokens only */
    float frequency_penalty;     /* NaN = default (0, off); -2..2, generated tokens only */
} lfm3_generate_options_t;

typedef struct lfm3_result {
    char* text;
    char* thinking;
    lfm3_finish_reason_t finish_reason;
} lfm3_result_t;

typedef struct lfm3_stream_event {
    const char* delta;
    const char* text;
    const char* thinking_delta;
    const char* thinking;
    lfm3_finish_reason_t finish_reason;
} lfm3_stream_event_t;

LFM3_API const char* lfm3_sdk_version(void);
LFM3_API lfm3_generate_options_t lfm3_generate_options_default(void);

LFM3_API lfm3_status_t lfm3_model_open(const char* model_dir,
                                       pandora_runtime_t* runtime,
                                       lfm3_model_t** out_model,
                                       char* err_buf,
                                       size_t err_cap);
LFM3_API lfm3_status_t lfm3_model_open_ex(const char* model_dir,
                                          pandora_runtime_t* runtime,
                                          uint32_t max_concurrency,
                                          lfm3_model_t** out_model,
                                          char* err_buf,
                                          size_t err_cap);
/* Open a model with an optional external runtime and JSON options object.
 * Supported JSON fields when options_json is non-NULL and non-empty:
 *   "model_file": path to encrypted .pnpu model file (optional if model_dir is the .pnpu path)
 *   "max_concurrency": integer >= 1 (default 1)
 *   "async_init": boolean (default true); non-boolean returns LFM3_ERROR_INVALID_ARGUMENT
 *   "load_threads": integer 1..16 (default 3)
 *   "context_length": "auto" (8192) or integer >= 512
 *   "kv_cache_type": "auto" ("q8_0"), "q8_0", or "f16" */
LFM3_API lfm3_status_t lfm3_model_open_json(const char* model_dir,
                                            pandora_runtime_t* runtime,
                                            const char* options_json,
                                            lfm3_model_t** out_model,
                                            char* err_buf,
                                            size_t err_cap);
LFM3_API void lfm3_model_destroy(lfm3_model_t* model);

LFM3_API lfm3_status_t lfm3_model_capabilities_json(const lfm3_model_t* model,
                                                    char* out_buf,
                                                    size_t out_cap);

LFM3_API lfm3_status_t lfm3_model_last_statistics_json(const lfm3_model_t* model,
                                                       char* out_buf,
                                                       size_t out_cap);

LFM3_API lfm3_status_t lfm3_count_tokens_json(lfm3_model_t* model,
                                              const lfm3_message_t* messages,
                                              size_t num_messages,
                                              const lfm3_generate_options_t* options,
                                              char* out_json,
                                              size_t out_cap,
                                              char* err_buf,
                                              size_t err_cap);

LFM3_API lfm3_status_t lfm3_cache_create(lfm3_model_t* model,
                                         lfm3_cache_t** out_cache,
                                         char* err_buf,
                                         size_t err_cap);
LFM3_API void lfm3_cache_destroy(lfm3_cache_t* cache);

LFM3_API lfm3_status_t lfm3_cache_query_json(lfm3_cache_t* cache,
                                             char* out_json,
                                             size_t out_cap,
                                             char* err_buf,
                                             size_t err_cap);

/* Clears the conversation state (including system prompt) without touching the NPU.
 * Recovers a cache whose query() reported valid=false. Returns LFM3_ERROR_BUSY if a
 * stream is active on this cache. */
LFM3_API lfm3_status_t lfm3_cache_reset(lfm3_cache_t* cache,
                                        char* err_buf,
                                        size_t err_cap);

/* Rebuilds a cache into a NEW cache handle; caller closes the old handle separately.
 *   system_text == NULL  -> use default system prompt ("", empty system segment)
 *   system_text != NULL  -> use custom system prompt ("" or whitespace renders an empty system segment)
 *   retain_from_turn     -> 0-based turn index to retain from (equal to turn count keeps 0 turns). */
LFM3_API lfm3_status_t lfm3_cache_rebuild(lfm3_cache_t* cache,
                                          const char* system_text,
                                          uint32_t retain_from_turn,
                                          lfm3_cache_t** out_new_cache,
                                          char* err_buf,
                                          size_t err_cap);

LFM3_API lfm3_status_t lfm3_cache_save(lfm3_cache_t* cache,
                                       const char* dir,
                                       char* out_json,
                                       size_t out_cap,
                                       char* err_buf,
                                       size_t err_cap);

LFM3_API lfm3_status_t lfm3_cache_load(lfm3_model_t* model,
                                       const char* dir,
                                       lfm3_cache_t** out_cache,
                                       char* err_buf,
                                       size_t err_cap);

LFM3_API lfm3_status_t lfm3_stream_create(lfm3_model_t* model,
                                          const lfm3_message_t* messages,
                                          size_t num_messages,
                                          const lfm3_generate_options_t* options,
                                          lfm3_stream_t** out_stream,
                                          char* err_buf,
                                          size_t err_cap);

/* Returns 1 when an event was written, 0 when the stream ended cleanly,
 * or < 0 (-(int)lfm3_status_t) on error. */
LFM3_API int lfm3_stream_next(lfm3_stream_t* stream,
                              lfm3_stream_event_t* out_event,
                              char* err_buf,
                              size_t err_cap);

LFM3_API void lfm3_stream_cancel(lfm3_stream_t* stream);
LFM3_API lfm3_status_t lfm3_stream_statistics_json(const lfm3_stream_t* stream,
                                                   char* out_buf,
                                                   size_t out_cap);
LFM3_API void lfm3_stream_destroy(lfm3_stream_t* stream);

LFM3_API lfm3_status_t lfm3_generate(lfm3_model_t* model,
                                     const lfm3_message_t* messages,
                                     size_t num_messages,
                                     const lfm3_generate_options_t* options,
                                     lfm3_result_t* out_result,
                                     char* err_buf,
                                     size_t err_cap);

LFM3_API void lfm3_result_free(lfm3_result_t* result);

/* --- JSON-request API (Tool Calling, Structured Output & PNPU Per-Request Options) ---
 * request_json supports:
 *   messages: [{role: "system"|"user"|"assistant"|"tool", content, tool_calls?, tool_call_id?, name?}]
 *   tools: OpenAI function tools array
 *   tool_choice: "auto" | "none" | "required" | {type:"function", function:{name}}
 *   parallel_tool_calls: bool (default true)
 *   response_format: {type: "text"|"json_object"|"json_schema", json_schema?: {...}}
 *   max_new_tokens, do_sample, temperature, top_p, top_k, repetition_penalty,
 *   presence_penalty, frequency_penalty, thinking, seed,
 *   prefill_error_threshold: int 0..99 (default 0)
 */
LFM3_API lfm3_status_t lfm3_count_tokens_request_json(lfm3_model_t* model,
                                                      const char* request_json,
                                                      lfm3_cache_t* past_key_values,
                                                      char* out_json,
                                                      size_t out_cap,
                                                      char* err_buf,
                                                      size_t err_cap);

LFM3_API lfm3_status_t lfm3_stream_create_json(lfm3_model_t* model,
                                               const char* request_json,
                                               lfm3_cache_t* past_key_values,
                                               lfm3_stream_t** out_stream,
                                               char* err_buf,
                                               size_t err_cap);

/* Returns 1 when an event JSON object was written (or buffer too small -> negative error),
 * 0 when the stream ended cleanly, or < 0 (-(int)lfm3_status_t) on error.
 * Event JSON fields: delta, text, thinking_delta, thinking, tool_call_deltas, tool_calls, finish_reason. */
LFM3_API int lfm3_stream_next_json(lfm3_stream_t* stream,
                                   char** out_event_json,
                                   char* err_buf,
                                   size_t err_cap);

LFM3_API lfm3_status_t lfm3_generate_json(lfm3_model_t* model,
                                          const char* request_json,
                                          lfm3_cache_t* past_key_values,
                                          char** out_result_json,
                                          char* err_buf,
                                          size_t err_cap);

LFM3_API void lfm3_string_free(char* s);

#ifdef __cplusplus
}
#endif

#endif /* PANDORA_LFM3_1P7B_H */
