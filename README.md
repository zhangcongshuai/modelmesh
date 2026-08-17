# modelmesh

> One interface. Every model. Seamless switching between domestic and international LLMs.

**modelmesh** is a tiny, dependency-light, open-source adapter that unifies
calls to OpenAI, Anthropic, Google Gemini, 百度文心 (ERNIE), 通义千问 (Qwen),
DeepSeek, Kimi (Moonshot), 豆包 (Doubao), 混元 (Hunyuan), 百川 (Baichuan),
智谱 (GLM) and any OpenAI-compatible endpoint — behind a single, normalized API.

Switching providers is a **one-word change**:

```python
# from
client.chat({"model": "openai/gpt-4o", ...})
# to
client.chat({"model": "deepseek/deepseek-chat", ...})   # identical response shape
```

---

## Why modelmesh

- **Zero lock-in.** Your business code never imports a vendor SDK or learns a
  vendor schema. Swap `openai/gpt-4o` for `ernie/ernie-4.0` with no other edits.
- **Truly unified types.** Requests and responses are normalized into a single
  `ChatRequest` / `ChatResponse` / `StreamChunk` (OpenAI-flavored), including
  tool calls and streaming deltas.
- **Seamless fallback.** Declare a fallback chain; if the primary model errors,
  modelmesh transparently retries the next provider with the same normalized call.
- **Extensible by design.** A decorator-based registry means adding a provider
  (or pointing at a custom OpenAI-compatible gateway) is a few lines — no forking.
- **Uniform errors.** Every transport/API failure maps to one of
  `AuthenticationError` / `RateLimitError` / `InvalidRequestError` /
  `ProviderUnavailableError` / `ModelNotFoundError`.

## Install

```bash
pip install modelmesh
```

## Quick start

```python
import asyncio
from modelmesh import ChatClient

client = ChatClient(
    model="openai/gpt-4o",
    fallback=["deepseek/deepseek-chat", "moonshot/moonshot-v1-8k"],
    api_key="sk-...",  # or set OPENAI_API_KEY etc. via env
)

async def main():
    resp = await client.chat({
        "model": "openai/gpt-4o",
        "messages": [{"role": "user", "content": "用一句话解释向量数据库。"}],
        "temperature": 0.7,
    })
    print(resp.choices[0].message.content)
    print("tokens:", resp.usage.total_tokens)

asyncio.run(main())
```

Prefer synchronous code? Use `SyncChatClient` (identical API, streaming bridged
from async via a background event loop):

```python
from modelmesh import SyncChatClient

client = SyncChatClient(model="anthropic/claude-3-5-sonnet-latest")
resp = client.chat({"model": "anthropic/claude-3-5-sonnet-latest",
                    "messages": [{"role": "user", "content": "Hi"}]})
print(resp.choices[0].message.content)
```

## Supported providers

| Reference prefix        | Provider            | Endpoint style              | Notes                              |
|------------------------|---------------------|-----------------------------|------------------------------------|
| `openai/...`           | OpenAI              | OpenAI-compatible           | GPT-4o / 4 / 3.5                   |
| `deepseek/...`         | DeepSeek            | OpenAI-compatible           | DeepSeek-Chat / Reasoner           |
| `moonshot/...`         | Moonshot (Kimi)     | OpenAI-compatible           |                                    |
| `qwen/...`             | 通义千问 (DashScope) | OpenAI-compatible           | compatible-mode                    |
| `doubao/...`           | 豆包 (Volcano Ark)  | OpenAI-compatible           |                                    |
| `hunyuan/...`          | 腾讯混元            | OpenAI-compatible           |                                    |
| `baichuan/...`         | 百川                | OpenAI-compatible           |                                    |
| `zhipu/...`            | 智谱 GLM            | OpenAI-compatible           |                                    |
| `anthropic/...`        | Anthropic Claude   | Native Messages API         | system split, tool_use blocks      |
| `gemini/...`           | Google Gemini      | Native Generative Language  | key as query param                 |
| `ernie/...`            | 百度文心 ERNIE      | Native (OAuth token)        | auto fetches access_token          |

Any other OpenAI-compatible server (vLLM, Ollama, LocalAI, an internal gateway)
is supported by passing `provider_configs={"myprovider": {"base_url": "..."}}`
and registering it — see below.

## Architecture

```
        ┌─────────────────────────────────────────────┐
        │                 ChatClient                   │
        │   model ref "provider/model"  ·  fallback    │
        └───────────────┬─────────────────────────────┘
                        │ resolve + normalize errors
        ┌───────────────┴─────────────────────────────┐
        │               Registry (decorator)           │
        │   provider ──► Adapter class                 │
        └───────────────┬─────────────────────────────┘
                        │
   ┌────────────────────┼───────────────────────────────────────┐
   │                    │                                        │
┌──▼──────────┐  ┌─────▼─────────┐  ┌─────────────┐  ┌─────────▼────┐
│ OpenAICompat│  │  Anthropic    │  │   Gemini    │  │    ERNIE     │
│  Adapter    │  │   Adapter     │  │  Adapter    │  │   Adapter    │
│ (covers 8+) │  │ (native)      │  │ (native)    │  │ (OAuth+SSER) │
└──────┬──────┘  └──────┬────────┘  └──────┬──────┘  └──────┬────────┘
       │                │                 │                │
       └────────────────┴────────┬────────┴────────────────┘
                                │  normalize to
                        ┌───────▼────────┐
                        │ ChatResponse / │
                        │ StreamChunk    │
                        └────────────────┘
```

Every adapter implements the same `ModelAdapter` contract
(`chat`, `chat_stream`) and returns the **same normalized types** — that is what
makes switching invisible to your code.

## Extensibility — add a provider in 3 lines

For any OpenAI-compatible endpoint, reuse the existing adapter and just
register it:

```python
from modelmesh import register
from modelmesh.providers.openai_compat import OpenAICompatibleAdapter

@register("mygateway", default_base_url="https://llm.internal/v1", display_name="My Gateway")
class MyGatewayAdapter(OpenAICompatibleAdapter):
    pass
```

For fully custom protocols, subclass `ModelAdapter`, implement `chat` /
`chat_stream`, and register. See `examples/custom_provider.py`.

## CLI

```bash
modelmesh providers                              # list registered providers
modelmesh chat --model openai/gpt-4o --message "Hello!"
modelmesh chat --model deepseek/deepseek-chat --message "Hi" --stream
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest
```

All provider behavior is covered by `pytest` + `respx` mocked HTTP tests
(no real API keys required).

## License

[MIT](LICENSE)
