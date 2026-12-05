# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/text_chat.py](python/text_chat.py) | Streaming text chat with SDK default sampling |
| [python/thinking_chat.py](python/thinking_chat.py) | Streaming thinking mode (`thinking=True`) |
| [python/kv_cache_chat.py](python/kv_cache_chat.py) | Multi-turn `DynamicCache`, `cache.query()`, and `cache.rebuild()` |
| [python/snapshot_chat.py](python/snapshot_chat.py) | `cache.save()` and `DynamicCache.load()` persistence across an unrelated request |
| [python/token_count.py](python/token_count.py) | Prompt token counting and context fit planning without inference |
| [python/concurrent_chat.py](python/concurrent_chat.py) | Concurrent streaming generation and isolated multi-turn `DynamicCache` sessions (`max_concurrency=2`) |
| [c/text_chat.c](c/text_chat.c) | Native C ABI text chat |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### text_chat.py

Streaming text chat with SDK default sampling.

```bash
python examples/python/text_chat.py
```

Output:

```text
User: My name is Alice. What is the capital of France?
Assistant: The capital of France is Paris. Let me know if you'd like to know anything else about Paris or other topics.
finish_reason: stop
```

### thinking_chat.py

Streaming thinking mode (`thinking=True`) separating reasoning and final answer.

```bash
python examples/python/thinking_chat.py
```

Output:

```text
User: How many letters are in the word strawberry, and which letters repeat?
Thinking: We need to answer the user's question: "How many letters are in the word strawberry, and which letters repeat?" Let's break it down.
...
Answer: The word **"strawberry"** has **10 letters**.

The letters that repeat are:
- **r** appears **three times** (in positions 3, 8, and 9).

All other letters (s, t, a, w, b, e, y) appear only once. So **r** is the only repeating letter.
finish_reason: stop
```

### kv_cache_chat.py

Multi-turn `DynamicCache` reuse, `cache.query()`, and `cache.rebuild()` with a new system prompt.

```bash
python examples/python/kv_cache_chat.py
```

Output:

```text
Turn 1: Alice, welcome to Rome! How can I help you today?
cache after turn 1: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 47, 'remaining_tokens': 8111, 'turns': 1, 'valid': True}
Turn 2: Your name is Alice and you live in Rome.
Turn 2 stats: cached=47, new_prefill=22
rebuilt cache: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 44, 'remaining_tokens': 8114, 'turns': 1, 'valid': True}
Turn 3 (rebuilt): HELLO! MY NAME IS ALICE AND I LIVE IN ROME. HOW CAN I HELP YOU TODAY?
```

### snapshot_chat.py

Persisting a `DynamicCache` snapshot to disk with `cache.save()`, running an unrelated request, and restoring it with `DynamicCache.load()`.

```bash
python examples/python/snapshot_chat.py
```

Output:

```text
Turn 1: I'm an LFM3 model, and I can help you with many things. I can help with writing, coding, summarization, question answering, translation, and general reasoning. I am built for efficient inference, including on-device scenarios.
Saved snapshot: {'history_tokens': 88, 'turns': 1}
Unrelated request: The color blue.
Turn 2 (restored): You said your name is Alice and your city is Rome. Would you like to set a reminder or get help with something specific?
cached_tokens: 88
```

### token_count.py

Prompt token counting and context fit planning without running inference.

```bash
python examples/python/token_count.py
```

Output:

```text
Short prompt plan: {'cached_tokens': 4, 'context_capacity': 8192, 'context_usable_tokens': 8158, 'fits': True, 'input_tokens': 36, 'new_prefill_tokens': 32, 'reserved_output_tokens': 128}
Oversized prompt plan: {'cached_tokens': 4, 'context_capacity': 8192, 'context_usable_tokens': 8158, 'fits': False, 'input_tokens': 10027, 'new_prefill_tokens': 10023, 'reserved_output_tokens': 128}
```

### concurrent_chat.py

Concurrent multi-stream generation and isolated multi-turn `DynamicCache` sessions on one loaded model (`max_concurrency=2`).

```bash
python examples/python/concurrent_chat.py
```

Output:

```text
Loaded with max_concurrency=2
[stateless 1] chunks=7 answer=The capital of France is Paris.
[stateless 2] chunks=7 answer=The capital of Japan is Tokyo.
[session A] cached=88 answer=You said your name is Alice and your location is Rome. Would you like to know anything else about me?
[session B] cached=88 answer=You said your name is Bob and your location is Tokyo. Would you like to set a "name and location" profile for me?
```

## C example

### text_chat.c

Single-turn text chat using the native C ABI.

Build against the headers and prebuilt library in `sdk/`:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -Wall -Wextra -Werror -I sdk/include examples/c/text_chat.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lpandora_lfm3_1p7b -Wl,-rpath,'$ORIGIN/../../sdk/lib' -o examples/c/text_chat
examples/c/text_chat models
```

Output:

```text
Answer: The capital of France is Paris. Let me know if you'd like to know anything else about Paris or other topics.
Finish reason: 1
```

See [C ABI](../docs/C_ABI.md) for ownership and error handling.
