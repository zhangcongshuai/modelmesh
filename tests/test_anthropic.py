import httpx
import respx

from modelmesh import SyncChatClient


@respx.mock
def test_anthropic_chat_normalizes():
    route = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet-latest",
                "content": [{"type": "text", "text": "hi there"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "output_tokens": 4},
            },
        )
    )
    client = SyncChatClient(model="anthropic/claude-3-5-sonnet-latest", api_key="sk-test")
    resp = client.chat(
        {
            "model": "anthropic/claude-3-5-sonnet-latest",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hi"},
            ],
        }
    )
    assert resp.choices[0].message.content == "hi there"
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage.prompt_tokens == 3
    # system prompt sent as top-level param, not inline message
    body = route.calls.last.request.content.decode()
    assert '"system"' in body
    assert '"role": "system"' not in body
    assert route.called


@respx.mock
def test_anthropic_tool_use_normalizes():
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_2",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet-latest",
                "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"city": "BJ"}}
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )
    client = SyncChatClient(model="anthropic/claude-3-5-sonnet-latest", api_key="sk-test")
    resp = client.chat({"model": "anthropic/claude-3-5-sonnet-latest", "messages": [{"role": "user", "content": "weather"}]})
    tc = resp.choices[0].message.tool_calls[0]
    assert tc.function.name == "get_weather"
    assert tc.function.arguments == '{"city": "BJ"}'
    assert resp.choices[0].finish_reason == "tool_calls"
