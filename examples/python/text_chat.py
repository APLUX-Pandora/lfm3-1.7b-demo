"""Streaming text chat with LFM3-1.7B (uses model package default sampling)."""

from pandora_lfm3_1p7b import LanguageModel

MODEL_DIR = "models"
QUESTION = "My name is Alice. What is the capital of France?"


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model:
        messages = [{"role": "user", "content": QUESTION}]
        print("User:", QUESTION)
        print("Assistant: ", end="", flush=True)
        with model.generate_stream(messages, max_new_tokens=128) as stream:
            for update in stream:
                if update.delta:
                    print(update.delta, end="", flush=True)
            result = stream.result
        print()
        print("finish_reason:", result.finish_reason)
        print(
            f"stats: prefill={result.statistics.get('new_prefill_tokens')} tok, "
            f"generated={result.statistics.get('generated_tokens')} tok, "
            f"ttft={result.statistics.get('lm_ttft_ms', 0.0):.1f} ms, "
            f"decode={result.statistics.get('decode_tokens_per_second', 0.0):.1f} tok/s"
        )


if __name__ == "__main__":
    main()
