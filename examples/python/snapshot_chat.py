"""Save a DynamicCache conversation snapshot, run an unrelated request, and restore the conversation."""

from pathlib import Path
import tempfile

from pandora_lfm3_1p7b import DynamicCache, LanguageModel

MODEL_DIR = "models"


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="lfm3_snap_") as tmp:
        snap_dir = Path(tmp) / "alice_session"
        with LanguageModel.from_pretrained(MODEL_DIR) as model:
            with DynamicCache() as cache:
                r1 = model.generate(
                    [{"role": "user", "content": "My name is Alice and I live in Rome."}],
                    max_new_tokens=64,
                    past_key_values=cache,
                )
                print("Turn 1:", r1.text)
                meta = cache.save(snap_dir)
                print("Saved snapshot:", dict(meta))

            other = model.generate(
                [{"role": "user", "content": "Name a colour."}],
                max_new_tokens=16,
            )
            print("Unrelated request:", other.text)

            with DynamicCache.load(snap_dir, model) as restored:
                r2 = model.generate(
                    [{"role": "user", "content": "What is my name and which city do I live in?"}],
                    max_new_tokens=64,
                    past_key_values=restored,
                )
                print("Turn 2 (restored):", r2.text)
                print("cached_tokens:", r2.statistics.get("cached_tokens"))


if __name__ == "__main__":
    main()
