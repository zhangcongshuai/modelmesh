import httpx
import respx

from modelmesh import SyncChatClient, register
from modelmesh.providers.openai_compat import OpenAICompatibleAdapter


def test_custom_provider_registration():
    @register("mygateway", default_base_url="https://gw.local/v1", display_name="My Gateway")
    class MyGatewayAdapter(OpenAICompatibleAdapter):
        pass

    client = SyncChatClient(model="mygateway/foo")
    assert "mygateway" in client.list_providers()


@respx.mock
def test_custom_provider_reuses_compatible_adapter():
    @register("mygateway2", default_base_url="https://gw.local/v1", display_name="My Gateway 2")
    class MyGatewayAdapter2(OpenAICompatibleAdapter):
        pass

    respx.post("https://gw.local/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "x",
                "model": "foo",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
        )
    )
    client = SyncChatClient(model="mygateway2/foo")
    resp = client.chat({"model": "mygateway2/foo", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.choices[0].message.content == "ok"
