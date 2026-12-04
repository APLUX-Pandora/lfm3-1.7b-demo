"""Concurrent multi-stream generation and isolated DynamicCache sessions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from pandora_lfm3_1p7b import DynamicCache, LanguageModel

MODEL_DIR = "models"
STATELESS_PROMPTS = [
    "Name the capital of France in one short sentence.",
    "Name the capital of Japan in one short sentence.",
]


def _stream_once(model: LanguageModel, prompt: str) -> tuple[str, int]:
    chunks = 0
    with model.generate_stream(
        [{"role": "user", "content": prompt}],
        max_new_tokens=64,
    ) as stream:
        for update in stream:
            if update.delta:
                chunks += 1
        return stream.result.text, chunks


def _run_session(model: LanguageModel, intro: str, followup: str) -> tuple[str, str, int]:
    with DynamicCache() as cache:
        r1 = model.generate(
            [{"role": "user", "content": intro}],
            max_new_tokens=64,
            past_key_values=cache,
        )
        r2 = model.generate(
            [{"role": "user", "content": followup}],
            max_new_tokens=64,
            past_key_values=cache,
        )
        cached = int(r2.statistics.get("cached_tokens", 0))
        return r1.text, r2.text, cached


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR, max_concurrency=2) as model:
        print(f"Loaded with max_concurrency={model.max_concurrency}")

        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_stream_once, model, p) for p in STATELESS_PROMPTS]
            for idx, fut in enumerate(futs, 1):
                text, chunks = fut.result()
                print(f"[stateless {idx}] chunks={chunks} answer={text}")

        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(
                _run_session,
                model,
                "My name is Alice and I live in Rome.",
                "What is my name and where do I live?",
            )
            fb = pool.submit(
                _run_session,
                model,
                "My name is Bob and I live in Tokyo.",
                "What is my name and where do I live?",
            )
            _, a2, a_cached = fa.result()
            _, b2, b_cached = fb.result()
            print(f"[session A] cached={a_cached} answer={a2}")
            print(f"[session B] cached={b_cached} answer={b2}")


if __name__ == "__main__":
    main()
