"""Register a custom provider — no forking required.

Any OpenAI-compatible endpoint (self-hosted vLLM, LocalAI, Ollama with the
OpenAI shim, an internal gateway) can be plugged in with one decorator. For
fully custom protocols, subclass ``ModelAdapter`` and implement ``chat`` /
``chat_stream``.
"""
from modelmesh import ChatClient, Registry, register
from modelmesh.providers.openai_compat import OpenAICompatibleAdapter


@register("mygateway", default_base_url="https://llm.internal.example.com/v1", display_name="Internal Gateway")
class MyGatewayAdapter(OpenAICompatibleAdapter):
    """Reuses all OpenAI-compatible logic; only the registration differs."""


# Or, point an existing provider at a custom endpoint at call time:
client = ChatClient(
    model="mygateway/my-model",
    provider_configs={"mygateway": {"base_url": "https://llm.internal.example.com/v1"}},
)

print("providers now include:", "mygateway" in client.list_providers())
