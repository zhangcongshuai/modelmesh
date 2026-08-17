import httpx
import respx

from modelmesh import SyncChatClient

OAUTH_URL = "https://aip.baidubce.com/oauth/2.0/token"
CHAT_URL = "https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop/chat/completions"


@respx.mock
def test_ernie_chat_normalizes_and_fetches_token():
    respx.post(OAUTH_URL).mock(
        return_value=httpx.Response(200, json={"access_token": "TOK123", "expires_in": 3600})
    )
    route = respx.post(url__startswith=CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": 1,
                "result": "你好",
                "finish_reason": "normal",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    client = SyncChatClient(model="ernie/ernie-3.5-8k", api_key="ak", secret_key="sk")
    resp = client.chat({"model": "ernie/ernie-3.5-8k", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.choices[0].message.content == "你好"
    assert resp.choices[0].finish_reason == "stop"
    assert "access_token=TOK123" in str(route.calls.last.request.url)


@respx.mock
def test_ernie_requires_secret_key():
    from modelmesh import ConfigurationError

    client = SyncChatClient(model="ernie/ernie-3.5-8k", api_key="ak")
    try:
        client.chat({"model": "ernie/ernie-3.5-8k", "messages": [{"role": "user", "content": "hi"}]})
        assert False, "expected ConfigurationError"
    except ConfigurationError:
        pass
