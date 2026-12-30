# Examples

Runnable Python examples for LFM3-1.7B on Qualcomm NPU (PNPU backend).

## Overview

| Example | What it shows |
| --- | --- |
| [python/01_text_chat.py](python/01_text_chat.py) | Streaming text chat, token counting, and optional `--thinking` mode |
| [python/02_multi_turn.py](python/02_multi_turn.py) | Multi-turn `DynamicCache`, `query()`, snapshot `save()` / `load()`, and `reset()` |
| [python/03_concurrency.py](python/03_concurrency.py) | Single-instance `max_concurrency=2` concurrent sessions with isolated caches |
| [python/04_tool_calling.py](python/04_tool_calling.py) | Two-turn tool calling loop and JSON Schema structured output |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### 01_text_chat.py

Streaming text chat, token counting, and optional `--thinking` mode.

```bash
python examples/python/01_text_chat.py
```

Output:

```text
Token plan: input=38, fits=True
The capital of France is Paris. Let me know if you'd like help with anything else!
finish=stop ttft=49.6ms decode=36.8tok/s
```

Pass `--thinking` to enable reasoning traces:

```bash
python examples/python/01_text_chat.py --thinking
```

### 02_multi_turn.py

Multi-turn `DynamicCache`, `query()`, snapshot `save()` / `load()`, and `reset()`.

```bash
python examples/python/02_multi_turn.py
```

Output:

```text
Turn 1: I'm an LFM3 model, built by Liquid AI. I can tell you more about the LFM family or Liquid AI if you're interested.
After turn 1: turns=1 system_tokens=16 turn_tokens=[53] remaining=8119
Turn 2: Your favorite color is teal. I'll keep that in mind!
Turn 2 cached_tokens=67
Restored turn: teal
After reset: turns=0 history_tokens=0
```

### 03_concurrency.py

Single-instance `max_concurrency=2` concurrent sessions with isolated caches.

```bash
python examples/python/03_concurrency.py
```

Output:

```text
[Alice] You said earlier that your name is Alice and you live in Paris. So I'm Alice, living in Paris.
[Bob] You said your name is Bob and you live in Tokyo. Both are good guesses. I'm actually LFM3, built by Liquid AI.
```

### 04_tool_calling.py

Two-turn tool calling loop and JSON Schema structured output.

```bash
python examples/python/04_tool_calling.py
```

Output:

```text
Tool call finish: tool_calls calls: [{'id': 'call_90a1b2c30001', 'name': 'get_weather', 'arguments': '{"city":"Tokyo"}'}]
Final answer: The current weather in Tokyo is sunny with a temperature of 22°C.
Structured JSON: {'city': 'Paris', 'country': 'France'}
```
