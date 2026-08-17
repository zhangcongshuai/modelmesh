"""Basic synchronous usage — switch models by changing one string."""
from modelmesh import SyncChatClient

client = SyncChatClient(model="openai/gpt-4o")

resp = client.chat(
    {
        "model": "openai/gpt-4o",  # change to "deepseek/deepseek-chat" with zero other changes
        "messages": [{"role": "user", "content": "用一句话解释什么是向量数据库。"}],
        "temperature": 0.7,
    }
)

print(resp.choices[0].message.content)
print("usage:", resp.usage.model_dump())
