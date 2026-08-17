import httpx
import pytest
import respx

from modelmesh import ChatClient, ConfigurationError, SyncChatClient
from modelmesh.errors import AuthenticationError, ProviderUnavailableError, RateLimitError


@respx.mock
def test_fallback_to_domestic_model():
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": "boom"})
    )
    respx.post("https://api.deepseek.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "d1",
                "model": "deepseek-chat",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "fallback-ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    client = SyncChatClient(model="openai/gpt-4o", fallback=["deepseek/deepseek-chat"], api_key="sk")
    resp = client.chat({"model": "openai/gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.choices[0].message.content == "fallback-ok"


def test_unknown_provider_raises():
    client = SyncChatClient(model="openai/gpt-4o")
    with pytest.raises(ConfigurationError):
        client.chat({"model": "nope/foo", "messages": [{"role": "user", "content": "hi"}]})


@respx.mock
@pytest.mark.parametrize(
    "status,exc",
    [
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, ProviderUnavailableError),
    ],
)
def test_error_mapping(status, exc):
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(status, json={"error": "x"})
    )
    client = SyncChatClient(model="openai/gpt-4o", api_key="sk")
    with pytest.raises(exc):
        client.chat({"model": "openai/gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
