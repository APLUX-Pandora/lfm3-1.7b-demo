"""Concurrent OpenAI client requests with isolated conversations."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI


def _run_session(base_url: str, api_key: str, name: str, city: str) -> tuple[str, str]:
    client = OpenAI(base_url=base_url, api_key=api_key)
    conv = client.conversations.create()
    try:
        client.responses.create(
            model="lfm3-1.7b",
            conversation=conv.id,
            input=f"My name is {name} and I live in {city}.",
            max_output_tokens=48,
            temperature=0.1,
            extra_body={"top_k": 50, "repetition_penalty": 1.1},
        )
        r2 = client.responses.create(
            model="lfm3-1.7b",
            conversation=conv.id,
            input="What is my name and where do I live?",
            max_output_tokens=48,
            temperature=0.1,
            extra_body={"top_k": 50, "repetition_penalty": 1.1},
        )
        return name, r2.output_text
    finally:
        client.conversations.delete(conv.id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:7860/v1")
    parser.add_argument("--api-key", default="local")
    args = parser.parse_args()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_session, args.base_url, args.api_key, "Alice", "Paris")
        f2 = pool.submit(_run_session, args.base_url, args.api_key, "Bob", "Tokyo")
        for name, reply in (f1.result(), f2.result()):
            print(f"[{name}] {reply}")


if __name__ == "__main__":
    main()
