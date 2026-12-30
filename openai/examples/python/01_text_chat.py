"""OpenAI streaming text chat with optional thinking mode."""

from __future__ import annotations

import argparse
from typing import Any

from openai import OpenAI


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:7860/v1")
    parser.add_argument("--api-key", default="local")
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    prompt = (
        "How many letters are in the word strawberry, and which letters repeat?"
        if args.thinking
        else "My name is Alice. What is the capital of France?"
    )
    extra_body = {"top_k": 50, "repetition_penalty": 1.1}
    create_kwargs: dict[str, Any] = {
        "model": "lfm3-1.7b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024 if args.thinking else 256,
        "temperature": 0.1,
        "stream": True,
        "extra_body": extra_body,
    }
    if args.thinking:
        create_kwargs["reasoning_effort"] = "medium"

    stream = client.chat.completions.create(**create_kwargs)
    thinking_open = False
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning:
            if not thinking_open:
                print("[thinking] ", end="", flush=True)
                thinking_open = True
            print(reasoning, end="", flush=True)
        if delta.content:
            if thinking_open:
                print("\n[answer] ", end="", flush=True)
                thinking_open = False
            print(delta.content, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
