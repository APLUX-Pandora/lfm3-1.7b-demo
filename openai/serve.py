"""OpenAI-compatible HTTP server and Web UI for LFM3-1.7B."""

from __future__ import annotations

import argparse
from pathlib import Path

from pandora_lfm3_1p7b import LanguageModel
from pandora_openai import WebConfig, serve

ROOT = Path(__file__).resolve().parents[1]


def _parse_max_tokens(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if val < 0:
        raise argparse.ArgumentTypeError("must be >= 0 (0 means unlimited)")
    return val


def _parse_max_concurrency(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if val < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return val


def _parse_context_length(raw: str) -> int | str:
    if raw == "auto":
        return "auto"
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be 'auto' or an integer >= 512") from exc
    if val < 512 or val > 131072:
        raise argparse.ArgumentTypeError("must be between 512 and 131072")
    return val


def _parse_load_threads(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if val < 1 or val > 16:
        raise argparse.ArgumentTypeError("must be in range 1..16")
    return val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-file",
        required=True,
        help="encrypted .pnpu model file path (e.g. models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu)",
    )
    parser.add_argument(
        "--context-length",
        type=_parse_context_length,
        default="auto",
        help="context length: 'auto' (8192) or integer >= 512",
    )
    parser.add_argument(
        "--kv-cache-type",
        choices=("auto", "q8_0", "f16"),
        default="auto",
        help="KV cache precision: 'auto' (q8_0), 'q8_0', or 'f16'",
    )
    parser.add_argument(
        "--load-threads",
        type=_parse_load_threads,
        default=3,
        help="parallel load threads (1..16, default: 3)",
    )
    parser.add_argument("--store-dir", default=str(ROOT / "run"), help="conversation storage directory")
    parser.add_argument("--host", default="0.0.0.0", help="bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=7860, help="HTTP/HTTPS port (default: 7860)")
    parser.add_argument("--no-web", action="store_true", help="serve only the OpenAI API without the Web UI")
    parser.add_argument(
        "--max-tokens",
        type=_parse_max_tokens,
        default=0,
        help="default Web UI max output tokens (default: 0 = unlimited)",
    )
    parser.add_argument(
        "--max-concurrency",
        type=_parse_max_concurrency,
        default=1,
        help="maximum concurrent inference slots (default: 1)",
    )
    parser.add_argument(
        "--async-init",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable parallel model initialization (default: on; pass --no-async-init to disable)",
    )
    parser.add_argument("--api-key-file", default=None, help="file containing API bearer key")
    parser.add_argument("--tls-cert", default=None, help="TLS certificate path")
    parser.add_argument("--tls-key", default=None, help="TLS private key path")
    args = parser.parse_args()

    web = None if args.no_web else WebConfig(
        title="LFM3-1.7B",
        description="Compact hybrid convolutional and attention language model with optional thinking and tool calling on Qualcomm NPU.",
        max_tokens=None if args.max_tokens == 0 else args.max_tokens,
        temperature=0.1,
        top_k=50,
        repetition_penalty=1.1,
        examples=[
            {"title": "Text chat", "text": "Introduce yourself in two sentences."},
            {
                "title": "Thinking",
                "text": "How many letters are in the word strawberry, and which letters repeat?",
                "thinking": True,
            },
            {
                "title": "Coding",
                "text": "Write a concise Python function to check if a string is a palindrome.",
            },
        ],
    )
    with LanguageModel.from_pretrained(
        args.model_file,
        context_length=args.context_length,
        kv_cache_type=args.kv_cache_type,
        max_concurrency=args.max_concurrency,
        async_init=args.async_init,
        load_threads=args.load_threads,
    ) as model:
        serve(
            model,
            model_id="lfm3-1.7b",
            host=args.host,
            port=args.port,
            web=web,
            store_dir=args.store_dir,
            api_key_file=args.api_key_file,
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
        )


if __name__ == "__main__":
    main()
