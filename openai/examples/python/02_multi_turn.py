"""Multi-turn conversation via Responses API, context inspection, and KV reset."""

from __future__ import annotations

import argparse
import json
import urllib.request

from openai import OpenAI


def _http_json(url: str, method: str = "GET") -> dict:
    req = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:7860/v1")
    parser.add_argument("--api-key", default="local")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    conv = client.conversations.create()
    cid = conv.id
    print("Created conversation:", cid)

    r1 = client.responses.create(
        model="lfm3-1.7b",
        conversation=cid,
        input="My favorite color is teal. Remember it.",
        max_output_tokens=64,
        temperature=0.1,
        extra_body={"top_k": 50, "repetition_penalty": 1.1},
    )
    print("Turn 1:", r1.output_text)

    r2 = client.responses.create(
        model="lfm3-1.7b",
        conversation=cid,
        input="What is my favorite color?",
        max_output_tokens=64,
        temperature=0.1,
        extra_body={"top_k": 50, "repetition_penalty": 1.1},
    )
    print("Turn 2:", r2.output_text)

    ctx = _http_json(f"{args.base_url.rstrip('/')}/edge_extension/conversations/{cid}/context")
    print("Context before reset:", ctx.get("turns"), ctx.get("logical_history_tokens"))

    _http_json(f"{args.base_url.rstrip('/')}/edge_extension/conversations/{cid}/reset", method="POST")
    ctx_after = _http_json(f"{args.base_url.rstrip('/')}/edge_extension/conversations/{cid}/context")
    print("Context after reset:", ctx_after.get("turns"), ctx_after.get("logical_history_tokens"))

    client.conversations.delete(cid)


if __name__ == "__main__":
    main()
