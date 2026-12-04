"""Streaming text chat with thinking mode enabled."""

from pandora_lfm3_1p7b import LanguageModel

MODEL_DIR = "models"
QUESTION = "How many letters are in the word strawberry, and which letters repeat?"


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model:
        messages = [{"role": "user", "content": QUESTION}]
        print("User:", QUESTION)
        printed_think = False
        printed_answer = False
        with model.generate_stream(messages, thinking=True) as stream:
            for update in stream:
                if update.thinking_delta:
                    if not printed_think:
                        print("Thinking: ", end="", flush=True)
                        printed_think = True
                    print(update.thinking_delta, end="", flush=True)
                if update.delta:
                    if not printed_answer:
                        if printed_think:
                            print()
                        print("Answer: ", end="", flush=True)
                        printed_answer = True
                    print(update.delta, end="", flush=True)
            result = stream.result
        print()
        print("finish_reason:", result.finish_reason)


if __name__ == "__main__":
    main()
