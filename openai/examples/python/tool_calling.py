"""Tool calling and structured JSON output via the OpenAI-compatible HTTP server."""

from __future__ import annotations

import argparse
import json
import os

from openai import OpenAI

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "not-needed"))
    parser.add_argument("--model", default="lfm3-1.7b")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    print("=== 1. Chat Completions Tool Calling ===")
    messages: list[dict] = [
        {"role": "user", "content": "What is the current weather in Tokyo in celsius?"}
    ]
    r1 = client.chat.completions.create(
        model=args.model,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        temperature=0.1,
        max_tokens=256,
        extra_body={"top_k": 50, "repetition_penalty": 1.1},
    )
    msg = r1.choices[0].message
    print("Turn 1 finish_reason:", r1.choices[0].finish_reason)
    print("Turn 1 tool_calls:", msg.tool_calls)

    if msg.tool_calls:
        messages.append(msg.model_dump(exclude_none=True))
        for tc in msg.tool_calls:
            fn_args = json.loads(tc.function.arguments or "{}")
            result = json.dumps({
                "city": fn_args.get("city", "Tokyo"),
                "temperature": 22,
                "unit": fn_args.get("unit", "celsius"),
                "condition": "sunny",
            })
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
        r2 = client.chat.completions.create(
            model=args.model,
            messages=messages,
            tools=TOOLS,
            temperature=0.1,
            max_tokens=256,
            extra_body={"top_k": 50, "repetition_penalty": 1.1},
        )
        print("Turn 2 answer:", r2.choices[0].message.content)

    print("\n=== 2. Structured Output (json_schema) ===")
    r3 = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": "Return basic facts about Tokyo in JSON."}],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "city_info",
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "country": {"type": "string"},
                        "population_millions": {"type": "number"},
                    },
                    "required": ["city", "country", "population_millions"],
                },
            },
        },
        temperature=0.1,
        max_tokens=128,
        extra_body={"top_k": 50, "repetition_penalty": 1.1},
    )
    print("Structured JSON:", r3.choices[0].message.content)


if __name__ == "__main__":
    main()
