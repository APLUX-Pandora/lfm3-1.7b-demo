"""Streaming thinking chat over the OpenAI-compatible HTTP API.
HTTP counterpart of examples/python/thinking_chat.py.
Start the server first: sh openai/start.sh
"""
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:7860/v1"),
    api_key=os.environ.get("OPENAI_API_KEY", "not-needed-on-localhost"),
)
MODEL = "lfm3-1.7b"
QUESTION = "How many letters are in the word strawberry, and which letters repeat?"


def main() -> None:
    print("User:", QUESTION)
    stream = client.chat.completions.create(
        model=MODEL,
        reasoning_effort="low",
        stream=True,
        messages=[{"role": "user", "content": QUESTION}],
    )
    printed_think = False
    printed_answer = False
    finish = None
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        reasoning = (delta.model_extra or {}).get("reasoning_content")
        if reasoning:
            if not printed_think:
                print("Thinking: ", end="", flush=True)
                printed_think = True
            print(reasoning, end="", flush=True)
        if delta.content:
            if not printed_answer:
                if printed_think:
                    print()
                print("Answer: ", end="", flush=True)
                printed_answer = True
            print(delta.content, end="", flush=True)
        if chunk.choices[0].finish_reason:
            finish = chunk.choices[0].finish_reason
    print()
    print("finish_reason:", finish)


if __name__ == "__main__":
    main()
