"""Multi-turn conversation with DynamicCache, budget query, reset, and snapshot save/load."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from pandora_lfm3_1p7b import DynamicCache, LanguageModel

DEFAULT_MODEL = "models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", default=DEFAULT_MODEL, help="Path to encrypted .pnpu model file")
    args = parser.parse_args()

    with LanguageModel.from_pretrained(args.model_file) as model:
        with DynamicCache() as cache:
            r1 = model.generate(
                [{"role": "user", "content": "My favorite color is teal. Remember it."}],
                max_new_tokens=64,
                do_sample=True,
                temperature=0.1,
                top_k=50,
                repetition_penalty=1.1,
                past_key_values=cache,
            )
            print("Turn 1:", r1.text)
            q1 = cache.query()
            print(
                f"After turn 1: turns={q1['turns']} system_tokens={q1['system_tokens']} "
                f"turn_tokens={list(q1['turn_tokens'])} remaining={q1['remaining_tokens']}"
            )

            r2 = model.generate(
                [{"role": "user", "content": "What is my favorite color?"}],
                max_new_tokens=64,
                do_sample=True,
                temperature=0.1,
                top_k=50,
                repetition_penalty=1.1,
                past_key_values=cache,
            )
            print("Turn 2:", r2.text)
            print(f"Turn 2 cached_tokens={r2.statistics.get('cached_tokens', 0)}")

            # Save and reload snapshot
            with tempfile.TemporaryDirectory(prefix="lfm3_snap_") as tmp:
                snap_dir = Path(tmp) / "session"
                cache.save(snap_dir)
                with DynamicCache.load(snap_dir, model) as restored:
                    r3 = model.generate(
                        [{"role": "user", "content": "Repeat my favorite color in one word."}],
                        max_new_tokens=32,
                        do_sample=True,
                        temperature=0.1,
                        top_k=50,
                        repetition_penalty=1.1,
                        past_key_values=restored,
                    )
                    print("Restored turn:", r3.text)

            # Reset KV cache and start fresh
            cache.reset()
            q_reset = cache.query()
            print(f"After reset: turns={q_reset['turns']} history_tokens={q_reset['logical_history_tokens']}")


if __name__ == "__main__":
    main()
