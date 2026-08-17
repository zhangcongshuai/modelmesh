"""High-level client: model resolution, fallback routing, and sync/async APIs.

``ChatClient`` is the single entry point. You give it a model reference such as
``"openai/gpt-4o"`` or ``"deepseek/deepseek-chat"`` and it transparently builds
the right adapter, resolves credentials, and returns a normalized response — so
swapping providers is a one-word change.
"""
from __future__ import annotations

import asyncio
import queue
import threading
from typing import Any, AsyncIterator, Dict, Iterable, List, Optional, Union

from .config import ProviderConfig, resolve_config
from .errors import ConfigurationError, ModelAdapterError
from .registry import Registry
from .types import ChatRequest, ChatResponse, Message, StreamChunk


def _split_ref(model_ref: str) -> tuple:
    if "/" not in model_ref:
        raise ConfigurationError(
            f"Model reference must be 'provider/model', got '{model_ref}'. "
            f"Example: 'openai/gpt-4o', 'deepseek/deepseek-chat'."
        )
    provider, _, model = model_ref.partition("/")
    return provider, model


class ChatClient:
    """Async-first client. Use :class:`SyncChatClient` for synchronous code."""

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        fallback: Optional[List[str]] = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        default_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.default_model = model
        self.fallback_models = fallback or []
        self.provider_configs = provider_configs or {}
        self.timeout = timeout
        self.max_retries = max_retries
        self.default_headers = default_headers or {}
        self._api_key = api_key
        self._secret_key = secret_key
        self._base_url = base_url
        self._adapter_cache: Dict[str, Any] = {}

    # -- resolution ------------------------------------------------------
    def _resolve(self, model_ref: str):
        provider, model = _split_ref(model_ref)
        defaults = Registry.defaults(provider)
        overrides = dict(self.provider_configs.get(provider, {}))
        # Client-level globals are convenience overrides for the default provider.
        if self._api_key and "api_key" not in overrides:
            overrides["api_key"] = self._api_key
        if self._secret_key and "secret_key" not in overrides:
            overrides["secret_key"] = self._secret_key
        if self._base_url and "base_url" not in overrides:
            overrides["base_url"] = self._base_url
        cfg = resolve_config(
            provider,
            model=model,
            default_base_url=defaults.get("base_url"),
            timeout=overrides.get("timeout", self.timeout),
            max_retries=overrides.get("max_retries", self.max_retries),
            overrides=overrides,
        )
        cfg.extra.setdefault("headers", {}).update(self.default_headers)
        cache_key = f"{provider}/{model}"
        if cache_key not in self._adapter_cache:
            self._adapter_cache[cache_key] = Registry.create(provider, model, cfg)
        return self._adapter_cache[cache_key]

    # -- API -------------------------------------------------------------
    async def chat(self, request: Union[ChatRequest, Dict[str, Any]]) -> ChatResponse:
        req = self._coerce(request, stream=False)
        models = [req.model or self.default_model] + self.fallback_models
        last_err: Optional[Exception] = None
        for m in models:
            try:
                adapter = self._resolve(m)
                return await adapter.chat(req)
            except ModelAdapterError as e:
                last_err = e
                continue
        assert last_err is not None
        raise last_err

    async def chat_stream(self, request: Union[ChatRequest, Dict[str, Any]]) -> AsyncIterator[StreamChunk]:
        req = self._coerce(request, stream=True)
        models = [req.model or self.default_model] + self.fallback_models
        last_err: Optional[Exception] = None
        for m in models:
            try:
                adapter = self._resolve(m)
                async for chunk in adapter.chat_stream(req):
                    yield chunk
                return
            except ModelAdapterError as e:
                last_err = e
                continue
        if last_err is not None:
            raise last_err

    async def embed(self, texts: List[str], model: Optional[str] = None) -> List[List[float]]:
        ref = model or self.default_model
        if not ref:
            raise ConfigurationError("embed requires an explicit model reference")
        adapter = self._resolve(ref)
        return await adapter.embed(texts)

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _coerce(request: Union[ChatRequest, Dict[str, Any]], *, stream: bool) -> ChatRequest:
        if isinstance(request, dict):
            request = dict(request)
            request["stream"] = stream
            return ChatRequest(**request)
        # already a ChatRequest; clone with stream flag forced
        return ChatRequest(**{**request.model_dump(), "stream": stream})

    def list_providers(self) -> List[str]:
        return Registry.list_providers()


class SyncChatClient:
    """Synchronous facade over :class:`ChatClient`.

    Streaming is bridged from the async generator into a synchronous generator
    via a dedicated event loop running on a background thread.
    """

    def __init__(self, *args, **kwargs) -> None:
        self._async = ChatClient(*args, **kwargs)

    def chat(self, request: Union[ChatRequest, Dict[str, Any]]) -> ChatResponse:
        return asyncio.run(self._async.chat(request))

    def chat_stream(self, request: Union[ChatRequest, Dict[str, Any]]) -> Iterable[StreamChunk]:
        return _sync_stream(lambda: self._async.chat_stream(request))

    def embed(self, texts: List[str], model: Optional[str] = None) -> List[List[float]]:
        return asyncio.run(self._async.embed(texts, model=model))

    def list_providers(self) -> List[str]:
        return self._async.list_providers()


def _sync_stream(agen_factory) -> Iterable[StreamChunk]:
    """Bridge an async generator into a sync generator using a background loop."""
    q: "queue.Queue" = queue.Queue()
    sentinel = object()

    def runner() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def consume() -> None:
            try:
                async for item in agen_factory():
                    q.put(item)
            except Exception as exc:  # surface to the consumer
                q.put(exc)
            finally:
                q.put(sentinel)

        try:
            loop.run_until_complete(consume())
        finally:
            loop.close()

    t = threading.Thread(target=runner, daemon=True)
    t.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        if isinstance(item, Exception):
            raise item
        yield item
