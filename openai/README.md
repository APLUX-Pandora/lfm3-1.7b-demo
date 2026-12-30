# OpenAI API

Chat with LFM3-1.7B from any OpenAI client with streaming, optional thinking mode, persistent multi-turn conversations, single-instance concurrency, tool calling, and structured output.
The same server also shows the Web page.

## Quick start

On the device, from the Demo root, after [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model):

```bash
sh openai/start.sh --model-file models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu          # API + Web page (default)
sh openai/start.sh --model-file models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu --no-web # API only
```

### CLI options

`openai/start.sh` forwards all arguments to `openai/serve.py`:

| Option | Default | Description |
| --- | --- | --- |
| `--model-file PATH` | required | Path to encrypted `.pnpu` model file (recommended `Q4_K_M` or optional `Q4_0`) |
| `--context-length N\|auto` | `auto` (`8192`) | Context capacity (`512..131072`) |
| `--kv-cache-type auto\|q8_0\|f16` | `auto` (`q8_0`) | KV cache precision |
| `--max-concurrency N` | `1` | Maximum concurrent inference slots on one loaded model |
| `--load-threads N` | `3` | Parallel load threads (`1..16`) when `--async-init` is enabled |
| `--async-init` / `--no-async-init` | enabled | Enable or disable parallel model initialization |
| `--max-tokens N` | `0` (unlimited) | Default Web page output token cap (`0` = unlimited) |
| `--no-web` | off | Serve HTTP API only without the Web page |
| `--host H` | `0.0.0.0` | Bind address (`127.0.0.1` for local only) |
| `--port P` | `7860` | Listen port |
| `--store-dir DIR` | `./run` | Persistent conversation storage and TLS certificate directory |
| `--api-key-file F` | `None` | Optional bearer API key file required for remote HTTPS clients |
| `--tls-cert C` / `--tls-key K` | auto self-signed | Optional custom TLS certificate and private key |

Leave it running. In a second terminal on the device, enter the Demo root, activate the environment and call it with curl:

```bash
cd lfm3-1.7b-demo
source .venv/bin/activate
sh openai/examples/curl/text_chat.sh
```

```text
POST http://localhost:7860/v1/chat/completions
{"model": "lfm3-1.7b", "max_tokens": 128, "messages": [{"role": "user", "content": "My name is Alice. What is the capital of France?"}]}

answer: The capital of France is Paris.
usage: {'prompt_tokens': 24, 'completion_tokens': 8, 'total_tokens': 32, 'prompt_tokens_details': {'cached_tokens': 0}}
```

Or with the OpenAI Python client:

```bash
pip install -r openai/requirements.txt
python openai/examples/python/01_text_chat.py
```

## Examples

Each example asks the same question as the [SDK example](../examples/README.md) of the same name, with the same recommended settings.
Run them the same way as `01_text_chat.py`.

| Example | What it does |
| --- | --- |
| [python/01_text_chat.py](examples/python/01_text_chat.py) | Streaming text chat (pass `--thinking` to enable `reasoning_effort`) |
| [python/02_multi_turn.py](examples/python/02_multi_turn.py) | Multi-turn conversation via Responses API, `/context` inspection, and `/reset` |
| [python/03_concurrency.py](examples/python/03_concurrency.py) | Concurrent clients with isolated conversations (start server with `--max-concurrency 2`) |
| [python/04_tool_calling.py](examples/python/04_tool_calling.py) | Two-turn tool calling loop (`tools` / `role="tool"`) and `json_schema` structured output |
| [curl/text_chat.sh](examples/curl/text_chat.sh) | Plain curl chat completion request |

The SDK's C example (`examples/c/text_chat.c`) is native-only and has no HTTP counterpart.

`top_k`, `repetition_penalty`, and `prefill_error_threshold` (`0..99`, default `0`) are extension fields: the OpenAI Python client sends them via `extra_body={...}`.

## Save and load a conversation

Calls are not saved by default. A request that passes `store=True`, `conversation`, or `previous_response_id` is: the server keeps its messages and KV/recurrent cache under `run/`, and restores the cached state automatically, including after a server restart.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:7860/v1", api_key="local")
conv = client.conversations.create()  # start saving

client.responses.create(
    model="lfm3-1.7b",
    conversation=conv.id,
    input="My favorite color is teal. Remember it.",
    temperature=0.1,
    extra_body={"top_k": 50, "repetition_penalty": 1.1},
)

# load: use the same id any time later
client.responses.create(
    model="lfm3-1.7b",
    conversation=conv.id,
    input="What is my favorite color?",
    temperature=0.1,
    extra_body={"top_k": 50, "repetition_penalty": 1.1},
)
client.conversations.items.list(conv.id)  # read the messages
client.conversations.delete(conv.id)      # delete everything
```

Runnable: [02_multi_turn.py](examples/python/02_multi_turn.py) creates a persistent conversation, checks `/context` token usage, and resets KV cache via `/reset`.

## Web page

Open the printed `https://<device-ip>:7860/?token=…` address on your computer and accept the certificate warning once.
The page takes text, streams replies with offline Markdown rendering, supports toggling thinking mode, lets you reset the model context while keeping the chat log on screen, exposes `Prefill error threshold (%)`, and keeps saved conversations.
It pre-fills the recommended `LiquidAI/LFM3-1.7B` profile (`temperature=0.1`, `top_k=50`, `repetition_penalty=1.1`), configured in [serve.py](serve.py); you can also override them on the page.
`--max-tokens N` sets the longest reply on the page (default `0`): `--max-tokens 0` lets a reply run to completion or to the remaining context.

## Call it from another machine

Start the server with an API key of your choice in a file:

```bash
sh openai/start.sh --model-file models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu --api-key-file <key-file>
```

Copy `run/tls/cert.pem` from the device to the other machine, then run any example there:

```bash
export SSL_CERT_FILE=<path-to>/cert.pem
export OPENAI_BASE_URL=https://<device-ip>:7860/v1
export OPENAI_API_KEY=<your-key>
python openai/examples/python/01_text_chat.py
```

Localhost calls on the device (`http://localhost:7860/v1`) do not require a key.

## Limits

- Context: default 8,192 tokens (configurable via `--context-length`, `512..131072`). Text only (no image, audio, or speech output); supports native tool calling (`tools`, `tool_choice`, `parallel_tool_calls`) and structured output (`json_object`, `json_schema`). Unsupported parameters are rejected with `unsupported_parameter`.
- Thinking: `reasoning_effort` (Chat Completions) or `reasoning.effort` (Responses) other than `none` enables thinking mode; earlier reasoning traces are not fed back to the model.
- System prompt: empty by default (`""`, aligned with the upstream chat template). Send a leading `system` / `developer` message (Chat Completions) or `instructions` (Responses) to set one.
- Sampling defaults: omitting sampling parameters uses the SDK greedy default (`temperature=1.0`, `top_p=1.0`, `top_k=0`, `repetition_penalty=1.0`, `seed=42`, unlimited output length). Recommended profile (from `models.json`): `temperature=0.1, top_k=50, repetition_penalty=1.1`.
- Concurrency: one model instance is loaded per server process; `--max-concurrency N` (default `1`) runs up to `N` concurrent requests sharing that instance, and up to 16 additional requests wait in order for 300 s.

See [HTTP_API.md](HTTP_API.md) for every endpoint, field and error.
