"""Streaming text chat with optional thinking mode and token counting."""

from __future__ import annotations

import argparse

from pandora_lfm3_1p7b import LanguageModel

DEFAULT_MODEL = "models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", default=DEFAULT_MODEL, help="Path to encrypted .pnpu model file")
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode")
    parser.add_argument("--no-async-init", action="store_true", help="Disable parallel model loading")
    args = parser.parse_args()

    prompt = (
        "How many letters are in the word strawberry, and which letters repeat?"
        if args.thinking
        else "My name is Alice. What is the capital of France?"
    )
    messages = [{"role": "user", "content": prompt}]

    with LanguageModel.from_pretrained(
        args.model_file,
        async_init=not args.no_async_init,
    ) as model:
        plan = model.count_tokens(messages, thinking=args.thinking, max_new_tokens=256)
        print(f"Token plan: input={plan['input_tokens']}, fits={plan['fits']}")

        with model.generate_stream(
            messages,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.1,
            top_k=50,
            repetition_penalty=1.1,
            thinking=args.thinking,
        ) as stream:
            thinking_open = False
            for update in stream:
                if update.thinking_delta:
                    if not thinking_open:
                        print("[thinking] ", end="", flush=True)
                        thinking_open = True
                    print(update.thinking_delta, end="", flush=True)
                if update.delta:
                    if thinking_open:
                        print("\n[answer] ", end="", flush=True)
                        thinking_open = False
                    print(update.delta, end="", flush=True)
            print()
            res = stream.result
            print(
                f"finish={res.finish_reason} "
                f"ttft={res.statistics.get('lm_ttft_ms', 0.0):.1f}ms "
                f"decode={res.statistics.get('decode_tokens_per_second', 0.0):.1f}tok/s"
            )


if __name__ == "__main__":
    main()
