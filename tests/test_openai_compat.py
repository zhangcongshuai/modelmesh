import httpx
import respx

from modelmesh import SyncChatClient


@respx.mock
def test_openai_chat_normalizes():
    route = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            },
        )
    )
    client = SyncChatClient(model="openai/gpt-4o", api_key="sk-test")
    resp = client.chat({"model": "openai/gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.choices[0].message.content == "hi"
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage.total_tokens == 3
    assert route.called


@respx.mock
def test_openai_tool_calls_normalize():
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "c1",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city":"BJ"}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    client = SyncChatClient(model="openai/gpt-4o", api_key="sk-test")
    resp = client.chat({"model": "openai/gpt-4o", "messages": [{"role": "user", "content": "weather"}]})
    tc = resp.choices[0].message.tool_calls[0]
    assert tc.function.name == "get_weather"
    assert tc.function.arguments == '{"city":"BJ"}'
    assert resp.choices[0].finish_reason == "tool_calls"


@respx.mock
def test_openai_stream_normalizes():
    sse = (
        'data: {"id":"1","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"Hel"}}]}\n'
        'data: {"id":"1","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}\n'
        "data: [DONE]\n"
    )
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, text=sse)
    )
    client = SyncChatClient(model="openai/gpt-4o", api_key="sk-test")
    chunks = list(
        client.chat_stream({"model": "openai/gpt-4o", "messages": [{"role": "user", "content": "hi"}], "stream": True})
    )
    content = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert content == "Hello"


@respx.mock
def test_deepseek_via_compatible_adapter():
    route = respx.post("https://api.deepseek.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "d1",
                "model": "deepseek-chat",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "你好"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    client = SyncChatClient(model="deepseek/deepseek-chat", api_key="sk-test")
    resp = client.chat({"model": "deepseek/deepseek-chat", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.choices[0].message.content == "你好"
    assert route.called
