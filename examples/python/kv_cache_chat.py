"""Multi-turn conversation using DynamicCache, cache.query(), and cache.rebuild()."""

from pandora_lfm3_1p7b import DynamicCache, LanguageModel

MODEL_DIR = "models"


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model, DynamicCache() as cache:
        r1 = model.generate(
            [
                {"role": "system", "content": "Answer in one short sentence."},
                {"role": "user", "content": "My name is Alice and I live in Rome."},
            ],
            max_new_tokens=64,
            past_key_values=cache,
        )
        print("Turn 1:", r1.text)
        print("cache after turn 1:", dict(cache.query()))

        r2 = model.generate(
            [{"role": "user", "content": "What is my name and which city do I live in?"}],
            max_new_tokens=64,
            past_key_values=cache,
        )
        print("Turn 2:", r2.text)
        print(
            f"Turn 2 stats: cached={r2.statistics.get('cached_tokens')}, "
            f"new_prefill={r2.statistics.get('new_prefill_tokens')}, "
            f"ttft={r2.statistics.get('lm_ttft_ms', 0.0):.1f} ms"
        )

        # Rebuild the cache keeping only turn 1 onward with a new system prompt.
        with cache.rebuild(system="Answer in uppercase.", retain_from_turn=1) as rebuilt:
            print("rebuilt cache:", dict(rebuilt.query()))
            r3 = model.generate(
                [{"role": "user", "content": "Say hello to me."}],
                max_new_tokens=32,
                past_key_values=rebuilt,
            )
            print("Turn 3 (rebuilt):", r3.text)


if __name__ == "__main__":
    main()
