"""Inspect conversation context token usage and reset KV cache via the HTTP extension endpoint.
HTTP counterpart of examples/python/context_control.py.
Start the server first: sh openai/start.sh
"""

import json
import os
import urllib.request

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "not-needed-on-localhost")
MODEL = "lfm3-1.7b"

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


def _ext_request(method: str, path: str) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        method=method,
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    conv = client.conversations.create()
    try:
        r1 = client.responses.create(
            model=MODEL,
            conversation=conv.id,
            instructions="Answer in one short sentence.",
            input="My name is Alice and I live in Rome.",
            max_output_tokens=64,
        )
        print("Turn 1:", r1.output_text)

        ctx_before = _ext_request("GET", f"/edge_extension/conversations/{conv.id}/context")
        print(
            "Context before reset:",
            f"turns={ctx_before.get('turns')}",
            f"system_tokens={ctx_before.get('system_tokens')}",
            f"turn_tokens={ctx_before.get('turn_tokens')}",
        )

        # Reset KV cache while keeping displayed conversation history items intact.
        _ext_request("POST", f"/edge_extension/conversations/{conv.id}/reset")
        ctx_after = _ext_request("GET", f"/edge_extension/conversations/{conv.id}/context")
        items = list(client.conversations.items.list(conv.id))
        print(
            "Context after reset:",
            f"turns={ctx_after.get('turns')}",
            f"used={ctx_after.get('used_tokens')}",
            f"kept_items={len(items)}",
            f"resets={ctx_after.get('resets')}",
        )

        r2 = client.responses.create(
            model=MODEL,
            conversation=conv.id,
            instructions="Answer in uppercase.",
            input="Say hello.",
            max_output_tokens=32,
        )
        print("Turn 2 (after reset):", r2.output_text)
        print("cached tokens after reset:", r2.usage.input_tokens_details.cached_tokens)
    finally:
        client.conversations.delete(conv.id)


if __name__ == "__main__":
    main()
