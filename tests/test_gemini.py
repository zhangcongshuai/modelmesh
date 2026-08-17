import httpx
import respx

from modelmesh import SyncChatClient

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-pro:generateContent"


@respx.mock
def test_gemini_chat_normalizes():
    route = respx.post(url__startswith=GEMINI_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "hello"}], "role": "model"},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3},
            },
        )
    )
    client = SyncChatClient(model="gemini/gemini-1.5-pro", api_key="key-test")
    resp = client.chat({"model": "gemini/gemini-1.5-pro", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.choices[0].message.content == "hello"
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage.completion_tokens == 3
    # API key is passed as a query parameter for Gemini
    assert "key=key-test" in str(route.calls.last.request.url)
