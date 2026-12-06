"""Streaming text chat against a server started with --async-init.
HTTP counterpart of examples/python/async_init.py.
Start the server first: sh openai/start.sh --async-init
"""

from __future__ import annotations

import os

from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:7860/v1"),
    api_key=os.environ.get("OPENAI_API_KEY", "not-needed-on-localhost"),
)
MODEL = "lfm3-1.7b"
QUESTION = "My name is Alice. What is the capital of France?"


def main() -> None:
    print("User:", QUESTION)
    print("Assistant: ", end="", flush=True)
    stream = client.chat.completions.create(
        model=MODEL,
        max_tokens=128,
        stream=True,
        messages=[{"role": "user", "content": QUESTION}],
    )
    finish = None
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta.content:
            print(delta.content, end="", flush=True)
        if chunk.choices[0].finish_reason:
            finish = chunk.choices[0].finish_reason
    print()
    print("finish_reason:", finish)


if __name__ == "__main__":
    main()
