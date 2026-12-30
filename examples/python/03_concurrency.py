"""Single-instance multi-slot concurrent streaming with isolated DynamicCache sessions."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

from pandora_lfm3_1p7b import DynamicCache, LanguageModel

DEFAULT_MODEL = "models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu"


def _run_session(model: LanguageModel, name: str, city: str) -> tuple[str, str]:
    with DynamicCache() as cache:
        model.generate(
            [{"role": "user", "content": f"My name is {name} and I live in {city}."}],
            max_new_tokens=48,
            do_sample=True,
            temperature=0.1,
            top_k=50,
            repetition_penalty=1.1,
            past_key_values=cache,
        )
        res = model.generate(
            [{"role": "user", "content": "What is my name and where do I live?"}],
            max_new_tokens=48,
            do_sample=True,
            temperature=0.1,
            top_k=50,
            repetition_penalty=1.1,
            past_key_values=cache,
        )
        return name, res.text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", default=DEFAULT_MODEL, help="Path to encrypted .pnpu model file")
    args = parser.parse_args()

    with LanguageModel.from_pretrained(args.model_file, max_concurrency=2) as model:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_run_session, model, "Alice", "Paris")
            f2 = pool.submit(_run_session, model, "Bob", "Tokyo")
            for name, reply in (f1.result(), f2.result()):
                print(f"[{name}] {reply}")


if __name__ == "__main__":
    main()
