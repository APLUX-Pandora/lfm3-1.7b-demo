"""Tool calling loop and JSON Schema structured output."""

from __future__ import annotations

import argparse
import json

from pandora_lfm3_1p7b import DynamicCache, LanguageModel

DEFAULT_MODEL = "models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu"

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
    parser.add_argument("--model-file", default=DEFAULT_MODEL, help="Path to encrypted .pnpu model file")
    args = parser.parse_args()

    with LanguageModel.from_pretrained(args.model_file) as model:
        # 1. Two-turn tool calling loop with DynamicCache
        with DynamicCache() as cache:
            r1 = model.generate(
                [{"role": "user", "content": "What is the weather in Tokyo right now?"}],
                tools=TOOLS,
                tool_choice="auto",
                max_new_tokens=128,
                do_sample=True,
                temperature=0.1,
                top_k=50,
                repetition_penalty=1.1,
                past_key_values=cache,
            )
            print("Tool call finish:", r1.finish_reason, "calls:", r1.tool_calls)
            if r1.tool_calls:
                call = r1.tool_calls[0]
                tool_output = json.dumps({"city": "Tokyo", "temperature_c": 22, "condition": "sunny"})
                r2 = model.generate(
                    [{"role": "tool", "tool_call_id": call["id"], "name": call["name"], "content": tool_output}],
                    tools=TOOLS,
                    tool_choice="auto",
                    max_new_tokens=128,
                    do_sample=True,
                    temperature=0.1,
                    top_k=50,
                    repetition_penalty=1.1,
                    past_key_values=cache,
                )
                print("Final answer:", r2.text)

        # 2. Structured JSON Schema output
        r3 = model.generate(
            [{"role": "user", "content": "Return the city and country for Paris in JSON."}],
            response_format=CITY_SCHEMA,
            max_new_tokens=64,
            do_sample=True,
            temperature=0.1,
            top_k=50,
            repetition_penalty=1.1,
        )
        parsed = json.loads(r3.text)
        print("Structured JSON:", parsed)


if __name__ == "__main__":
    main()
