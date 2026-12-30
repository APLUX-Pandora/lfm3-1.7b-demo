"""OpenAI tool calling loop and JSON Schema structured output."""

from __future__ import annotations

import argparse
import json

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
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            },
        },
    }
]

CITY_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "city_info",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "country": {"type": "string"},
            },
            "required": ["city", "country"],
            "additionalProperties": False,
        },
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:7860/v1")
    parser.add_argument("--api-key", default="local")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    messages: list[dict] = [{"role": "user", "content": "What is the weather in Tokyo right now?"}]
    r1 = client.chat.completions.create(
        model="lfm3-1.7b",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        max_tokens=128,
        temperature=0.1,
        extra_body={"top_k": 50, "repetition_penalty": 1.1},
    )
    msg = r1.choices[0].message
    print("Tool call finish:", r1.choices[0].finish_reason, "calls:", msg.tool_calls)
    if msg.tool_calls:
        tc = msg.tool_calls[0]
        messages.append(msg.model_dump())
        messages.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "name": tc.function.name,
            "content": json.dumps({"city": "Tokyo", "temperature_c": 22, "condition": "sunny"}),
        })
        r2 = client.chat.completions.create(
            model="lfm3-1.7b",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=128,
            temperature=0.1,
            extra_body={"top_k": 50, "repetition_penalty": 1.1},
        )
        print("Final answer:", r2.choices[0].message.content)

    r3 = client.chat.completions.create(
        model="lfm3-1.7b",
        messages=[{"role": "user", "content": "Return the city and country for Paris in JSON."}],
        response_format=CITY_SCHEMA,
        max_tokens=64,
        temperature=0.1,
        extra_body={"top_k": 50, "repetition_penalty": 1.1},
    )
    print("Structured JSON:", json.loads(r3.choices[0].message.content))


if __name__ == "__main__":
    main()
