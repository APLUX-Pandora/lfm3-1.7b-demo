"""Load LFM3-1.7B with opt-in asynchronous QNN context initialization (async_init=True)."""

from __future__ import annotations

import time

from pandora_lfm3_1p7b import LanguageModel

MODEL_DIR = "models"
QUESTION = "My name is Alice. What is the capital of France?"


def main() -> None:
    t0 = time.perf_counter()
    with LanguageModel.from_pretrained(MODEL_DIR, async_init=True) as model:
        load_ms = (time.perf_counter() - t0) * 1000.0
        print(f"async_init: {model.capabilities.get('async_init')}")
        print(f"load_ms: {load_ms:.1f}")
        result = model.generate(
            [{"role": "user", "content": QUESTION}],
            max_new_tokens=128,
        )
        print("User:", QUESTION)
        print("Assistant:", result.text)
        print("finish_reason:", result.finish_reason)


if __name__ == "__main__":
    main()
