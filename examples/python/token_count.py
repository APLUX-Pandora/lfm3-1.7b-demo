"""Count prompt tokens and verify context fit without running inference."""

from pandora_lfm3_1p7b import LanguageModel

MODEL_DIR = "models"


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model:
        short_msgs = [{"role": "user", "content": "Explain why the sky is blue in two sentences."}]
        plan_short = model.count_tokens(short_msgs, max_new_tokens=128)
        print("Short prompt plan:", dict(plan_short))

        long_msgs = [{"role": "user", "content": "word " * 10000}]
        plan_long = model.count_tokens(long_msgs, max_new_tokens=128)
        print("Oversized prompt plan:", dict(plan_long))


if __name__ == "__main__":
    main()
