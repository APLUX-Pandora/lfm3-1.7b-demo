"""Concurrent streaming requests and isolated multi-turn conversations over the OpenAI API.
HTTP counterpart of examples/python/concurrent_chat.py.
Start the server first: sh openai/start.sh --max-concurrency 2
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:7860/v1")
API_KEY = os.environ.get("OPENAI_API_KEY", "not-needed-on-localhost")
MODEL = "lfm3-1.7b"
STATELESS_PROMPTS = [
    "Name the capital of France in one short sentence.",
    "Name the capital of Japan in one short sentence.",
]


def _make_client() -> OpenAI:
    return OpenAI(base_url=BASE_URL, api_key=API_KEY)


def _stream_once(prompt: str) -> tuple[str, int]:
    client = _make_client()
    chunks = 0
    parts: list[str] = []
    stream = client.chat.completions.create(
        model=MODEL,
        max_tokens=64,
        stream=True,
        messages=[{"role": "user", "content": prompt}],
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta.content:
            chunks += 1
            parts.append(delta.content)
    return "".join(parts), chunks


def _run_conversation(intro: str, followup: str) -> tuple[str, int]:
    client = _make_client()
    conv = client.conversations.create()
    try:
        client.responses.create(
            model=MODEL,
            conversation=conv.id,
            input=intro,
            max_output_tokens=64,
        )
        r2 = client.responses.create(
            model=MODEL,
            conversation=conv.id,
            input=followup,
            max_output_tokens=64,
        )
        cached = 0
        if r2.usage and r2.usage.input_tokens_details:
            cached = int(r2.usage.input_tokens_details.cached_tokens or 0)
        return r2.output_text, cached
    finally:
        client.conversations.delete(conv.id)


def main() -> None:
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_stream_once, p) for p in STATELESS_PROMPTS]
        for idx, fut in enumerate(futs, 1):
            text, chunks = fut.result()
            print(f"[stateless {idx}] chunks={chunks} answer={text}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(
            _run_conversation,
            "My name is Alice and I live in Rome.",
            "What is my name and where do I live?",
        )
        fb = pool.submit(
            _run_conversation,
            "My name is Bob and I live in Tokyo.",
            "What is my name and where do I live?",
        )
        a2, a_cached = fa.result()
        b2, b_cached = fb.result()
        print(f"[session A] cached={a_cached} answer={a2}")
        print(f"[session B] cached={b_cached} answer={b2}")


if __name__ == "__main__":
    main()
