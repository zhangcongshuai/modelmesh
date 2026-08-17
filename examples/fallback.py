"""Fallback routing — if the primary model fails, try the next one.

The fallback chain is fully normalized: a failure from OpenAI transparently
falls through to DeepSeek (domestic) without any change to your parsing code.
"""
import asyncio

from modelmesh import ChatClient

client = ChatClient(
    model="openai/gpt-4o",
    fallback=["deepseek/deepseek-chat", "moonshot/moonshot-v1-8k"],
)


async def main():
    resp = await client.chat(
        {
            "model": "openai/gpt-4o",
            "messages": [{"role": "user", "content": "Hello from modelmesh!"}],
        }
    )
    print(resp.choices[0].message.content)
    print("served by:", resp.model)


asyncio.run(main())
