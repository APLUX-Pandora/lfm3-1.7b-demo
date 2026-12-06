"""Inspect per-turn token usage with cache.query(), reset the KV cache, and re-seed trimmed history."""

from pandora_lfm3_1p7b import DynamicCache, LanguageModel

MODEL_DIR = "models"


def main() -> None:
    history: list[dict[str, str]] = [
        {"role": "system", "content": "Answer in one short sentence."},
    ]
    with LanguageModel.from_pretrained(MODEL_DIR) as model, DynamicCache() as cache:
        u1 = {"role": "user", "content": "My name is Alice and I live in Rome."}
        r1 = model.generate(history + [u1], max_new_tokens=64, past_key_values=cache)
        history.extend([u1, {"role": "assistant", "content": r1.text}])
        print("Turn 1:", r1.text)

        u2 = {"role": "user", "content": "My favorite color is blue."}
        r2 = model.generate([u2], max_new_tokens=64, past_key_values=cache)
        history.extend([u2, {"role": "assistant", "content": r2.text}])
        print("Turn 2:", r2.text)

        q_before = cache.query()
        print(
            "Before reset:",
            f"turns={q_before['turns']}",
            f"system_tokens={q_before['system_tokens']}",
            f"turn_tokens={q_before['turn_tokens']}",
            f"total={q_before['logical_history_tokens']}",
        )

        # Clear KV state immediately without touching the NPU, then re-seed only the recent turn.
        cache.reset()
        q_after = cache.query()
        print("After reset:", f"turns={q_after['turns']}", f"total={q_after['logical_history_tokens']}")

        trimmed = [history[0], history[3], history[4]]
        u3 = {"role": "user", "content": "What is my favorite color?"}
        r3 = model.generate(trimmed + [u3], max_new_tokens=64, past_key_values=cache)
        print("Turn 3 (after reset + re-seed):", r3.text)
        print("After re-seed:", dict(cache.query()))


if __name__ == "__main__":
    main()
