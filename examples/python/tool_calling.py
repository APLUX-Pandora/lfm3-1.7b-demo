"""Tool calling (with DynamicCache KV reuse) and structured JSON output with LFM3-1.7B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pandora_lfm3_1p7b import DynamicCache, LanguageModel

ROOT = Path(__file__).resolve().parents[2]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. Tokyo"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }
]


def _run_tool(name: str, arguments: str) -> str:
    args = json.loads(arguments) if arguments else {}
    if name == "get_weather":
        city = args.get("city", "Unknown")
        unit = args.get("unit", "celsius")
        return json.dumps({"city": city, "temperature": 22, "unit": unit, "condition": "sunny"})
    return json.dumps({"error": f"unknown tool: {name}"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=str(ROOT / "models"), help="model directory")
    args = parser.parse_args()

    # Official LiquidAI/LFM3-1.7B recommended sampling parameters
    sampling = {"do_sample": True, "temperature": 0.1, "top_k": 50, "repetition_penalty": 1.1}

    with LanguageModel.from_pretrained(args.models) as model:
        print("=== 1. Multi-turn Tool Calling (with DynamicCache) ===")
        with DynamicCache() as cache:
            r1 = model.generate(
                [{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}],
                tools=TOOLS,
                tool_choice="auto",
                past_key_values=cache,
                max_new_tokens=256,
                **sampling,
            )
            print("Turn 1 finish_reason:", r1.finish_reason)
            print("Turn 1 tool_calls:", r1.tool_calls)
            if r1.tool_calls:
                tool_msgs = [
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["name"],
                        "content": _run_tool(tc["name"], tc["arguments"]),
                    }
                    for tc in r1.tool_calls
                ]
                r2 = model.generate(
                    tool_msgs,
                    tools=TOOLS,
                    tool_choice="auto",
                    past_key_values=cache,
                    max_new_tokens=256,
                    **sampling,
                )
                print("Turn 2 cached_tokens:", r2.statistics.get("cached_tokens"))
                print("Turn 2 finish_reason:", r2.finish_reason)
                print("Turn 2 answer:", r2.text)

        print("\n=== 2. Structured Output (json_schema) ===")
        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "country": {"type": "string"},
                "population_millions": {"type": "number"},
            },
            "required": ["city", "country", "population_millions"],
        }
        r3 = model.generate(
            [{"role": "user", "content": "Return basic facts about Tokyo in JSON."}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "city_info", "schema": schema},
            },
            max_new_tokens=128,
            **sampling,
        )
        print("Structured JSON:", r3.text)
        parsed = json.loads(r3.text)
        print("Parsed keys:", sorted(parsed.keys()))


if __name__ == "__main__":
    main()
