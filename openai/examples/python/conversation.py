"""Save a conversation on the server, load it later (also after a restart), or delete it.
HTTP counterpart of examples/python/kv_cache_chat.py and examples/python/snapshot_chat.py.
Start the server first: sh openai/start.sh

    python openai/examples/python/conversation.py                  # create and save a new conversation
    python openai/examples/python/conversation.py <conv_id>        # load and continue it (cached tokens > 0)
    python openai/examples/python/conversation.py --delete <id>    # delete the saved conversation
"""
import argparse
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:7860/v1"),
    api_key=os.environ.get("OPENAI_API_KEY", "not-needed-on-localhost"),
)
MODEL = "lfm3-1.7b"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("conversation_id", nargs="?", default=None, help="saved conversation id to load or delete")
    parser.add_argument("--delete", action="store_true", help="delete the saved conversation")
    args = parser.parse_args()

    if args.delete:
        if not args.conversation_id:
            parser.error("--delete requires a conversation_id")
        client.conversations.delete(args.conversation_id)
        print("deleted:", args.conversation_id)
        return

    if args.conversation_id:
        items = list(client.conversations.items.list(args.conversation_id))
        print(f"loaded {args.conversation_id} ({len(items)} saved items)")
        reply = client.responses.create(
            model=MODEL,
            conversation=args.conversation_id,
            input="Which city do I live in?",
            max_output_tokens=64,
        )
        print("Turn (continued):", reply.output_text)
        print("cached tokens:", reply.usage.input_tokens_details.cached_tokens)
        return

    conv = client.conversations.create()
    first = client.responses.create(
        model=MODEL,
        conversation=conv.id,
        input="My name is Alice and I live in Rome.",
        max_output_tokens=64,
    )
    print("Turn 1:", first.output_text)

    other = client.responses.create(
        model=MODEL,
        input="Name a colour.",
        max_output_tokens=16,
    )
    print("Another request:", other.output_text)

    second = client.responses.create(
        model=MODEL,
        conversation=conv.id,
        input="What is my name?",
        max_output_tokens=64,
    )
    print("Turn 2 (restored):", second.output_text)
    print("cached tokens in turn 2:", second.usage.input_tokens_details.cached_tokens)
    print("conversation_id:", conv.id)


if __name__ == "__main__":
    main()
