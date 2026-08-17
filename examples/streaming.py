"""Streaming usage (sync). Works identically across all providers."""
from modelmesh import SyncChatClient

client = SyncChatClient(model="anthropic/claude-3-5-sonnet-latest")

for chunk in client.chat_stream(
    {
        "model": "anthropic/claude-3-5-sonnet-latest",
        "messages": [{"role": "user", "content": "写一首关于秋天的短诗。"}],
        "stream": True,
    }
):
    for choice in chunk.choices:
        if choice.delta and choice.delta.content:
            print(choice.delta.content, end="", flush=True)
print()
