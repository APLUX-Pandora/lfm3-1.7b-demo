# OpenAI API

Chat with LFM3-1.7B over an OpenAI-compatible HTTP API with streaming, thinking mode, tool calling, structured JSON output, and persistent multi-turn conversations from any OpenAI client.
The same server also shows the Web page.

## Quick start

On the device, from the Demo root, after [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model):

```bash
sh openai/start.sh            # API + Web page (default)
sh openai/start.sh --no-web       # API only
sh openai/start.sh --async-init   # faster multi-shard model loading (default: off)
```

Leave it running. In a second terminal on the device, enter the Demo root, activate the environment and call it with curl:

```bash
cd lfm3-1.7b-demo
source .venv/bin/activate
sh openai/examples/curl/text_chat.sh
```

```text
POST http://localhost:7860/v1/chat/completions
{"model": "lfm3-1.7b", "max_tokens": 128, "messages": [{"role": "user", "content": "My name is Alice. What is the capital of France?"}]}

answer: The capital of France is Paris. Let me know if you'd like to know anything else about Paris or other topics.
usage: {'prompt_tokens': 38, 'completion_tokens': 24, 'total_tokens': 62, 'prompt_tokens_details': {'cached_tokens': 4}}
```

Or with the OpenAI Python client:

```bash
pip install -r openai/requirements.txt
python openai/examples/python/text_chat.py
```

```text
User: My name is Alice. What is the capital of France?
Assistant: The capital of France is Paris. Let me know if you'd like to know anything else about Paris or other topics.
finish_reason: stop
```

## Examples

Each example asks the same question, with the same media, as the [SDK example](../examples/README.md) of the same name.
Run them the same way as `text_chat.py`.

| Example | What it does |
| --- | --- |
| [python/text_chat.py](examples/python/text_chat.py) | Text, streamed |
| [python/thinking_chat.py](examples/python/thinking_chat.py) | Thinking mode (`reasoning_effort="low"`), streamed |
| [python/conversation.py](examples/python/conversation.py) | Multi-turn; save the conversation and load it later (SDK: `kv_cache_chat.py` / `snapshot_chat.py`) |
| [python/concurrent_chat.py](examples/python/concurrent_chat.py) | Concurrent streaming requests and isolated multi-turn conversations (start with `--max-concurrency 2`) |
| [python/context_control.py](examples/python/context_control.py) | Inspect per-turn context usage, reset KV cache while keeping displayed history, and continue with a new system prompt |
| [python/async_init.py](examples/python/async_init.py) | Streaming text chat against a server started with `--async-init` (faster multi-shard model loading) |
| [python/tool_calling.py](examples/python/tool_calling.py) | Multi-turn tool calling and structured JSON output (`json_schema`) |
| [curl/text_chat.sh](examples/curl/text_chat.sh) | Text with curl |

SDK examples with no HTTP counterpart:
- `examples/python/token_count.py`: local pre-flight token counting is an SDK-only API; the OpenAI HTTP contract does not expose a standalone `count_tokens` endpoint.
- `examples/c/text_chat.c`: native C ABI integration example (in-process shared library, not HTTP).

## Save and load a conversation

Calls are not saved by default. A request that names a conversation is: the server keeps its messages and KV cache under
`run/`, and restores the KV cache by itself, also after a restart.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:7860/v1", api_key="local")
conv = client.conversations.create()
first = client.responses.create(model="lfm3-1.7b", conversation=conv.id, input="My name is Alice and I live in Rome.", max_output_tokens=64)
second = client.responses.create(model="lfm3-1.7b", conversation=conv.id, input="What is my name?", max_output_tokens=64)
items = list(client.conversations.items.list(conv.id))
client.conversations.delete(conv.id)
```

Runnable: [conversation.py](examples/python/conversation.py) saves one and prints its id; run it again with that id to load it.

## Web page

Open the printed `https://<device-ip>:7860/?token=…` address on your computer and accept the certificate warning once.
The page takes text prompts, supports optional thinking mode, and uses the official recommended sampling parameters from `models.json` (`temperature=0.1`, `top_k=50`, `repetition_penalty=1.1`, sourced from `LiquidAI/LFM3-1.7B` `README.md` and `generation_config.json`; sampling parameters, `seed`, `presence_penalty` and `frequency_penalty` can be adjusted in the page panel) and the default system prompt (`"You are a helpful assistant trained by Liquid AI."`). Direct HTTP API requests that omit sampling fields still default to greedy decoding (`do_sample=False`, no penalties).
`--max-tokens N` sets the longest reply on the page (default `0`); `--max-tokens 0` lets a reply run to its end or to the
remaining context.

## Call it from another machine

Start the server with an API key of your choice in a file:

```bash
API_KEY_FILE=/path/to/api-key.txt
sh openai/start.sh --api-key-file "$API_KEY_FILE"
```

Copy `run/tls/cert.pem` from the device to the other machine, then run any example there:

```bash
export SSL_CERT_FILE=/path/to/cert.pem
export OPENAI_BASE_URL=https://DEVICE_IP:7860/v1
export OPENAI_API_KEY=your-api-key
python openai/examples/python/text_chat.py
```

## Limits

- Context length is 8,192 tokens (8,158 usable); text-only (no image or audio input). Supports function tool calling (`tools`, `tool_choice`, `parallel_tool_calls`) and structured output (`response_format`: `text`, `json_object`, `json_schema`). Unsupported parameters are rejected with `unsupported_parameter`.
- By default one request runs at a time; pass `--max-concurrency N` (for example `sh openai/start.sh --max-concurrency 4`) to serve up to `N` concurrent requests with an `N`-slot hot KV LRU pool (additional requests queue up to 16 deep for 300 s, and requests targeting the same conversation run in order).
  The `N` requests share one copy of the model weights. One request's KV cache sits on the NPU at a time; the others are kept in device memory and swapped in every few tokens, so each stream is slower than a single request while total throughput stays close to it.

- Model loading is synchronous by default (`async_init=False`). Pass `--async-init` (for example `sh openai/start.sh --async-init`) to opt in to asynchronous multi-shard QNN context initialization for faster startup.

See [HTTP_API.md](HTTP_API.md) for every endpoint, field and error.
