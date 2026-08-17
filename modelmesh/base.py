"""Abstract base class every model adapter must implement."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator, Dict, List, Optional, Type

from .config import ProviderConfig
from .types import ChatRequest, ChatResponse, StreamChunk


class ModelAdapter(ABC):
    """Contract implemented by every provider adapter.

    Adapters are instantiated by the registry with ``(model, config)`` where
    ``model`` is the bare model id (the part after ``provider/``) and ``config``
    is a :class:`ProviderConfig` with resolved credentials and base URL.
    """

    #: Provider key this adapter is registered under (set by the registry).
    provider: str = "base"

    def __init__(self, model: str, config: ProviderConfig) -> None:
        self.model = model
        self.config = config

    @property
    def base_url(self) -> Optional[str]:
        return self.config.base_url

    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Run a non-streaming chat completion and return a normalized response."""
        raise NotImplementedError

    @abstractmethod
    async def chat_stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """Run a streaming chat completion, yielding normalized chunks."""
        raise NotImplementedError

    async def embed(self, texts: List[str], **kwargs) -> List[List[float]]:
        """Optional: compute embeddings. Raises NotImplementedError by default."""
        raise NotImplementedError(
            f"Provider '{self.provider}' does not support embeddings via this adapter"
        )

    async def aclose(self) -> None:  # pragma: no cover - opt-in cleanup hook
        """Optional lifecycle hook for releasing resources (e.g. HTTP clients)."""
        return None

    # ------------------------------------------------------------------
    # Shared HTTP helpers (thin wrappers over httpx with unified errors)
    # ------------------------------------------------------------------
    async def _request_json(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        json: Optional[Dict] = None,
        data: Optional[bytes] = None,
    ) -> Dict:
        import httpx

        from .errors import from_http_status

        try:
            async with httpx.AsyncClient(timeout=self.config.timeout) as client:
                resp = await client.request(method, url, headers=headers, json=json, content=data)
        except httpx.TimeoutException as exc:
            from .errors import ProviderUnavailableError

            raise ProviderUnavailableError(
                f"Request to {self.provider} timed out", provider=self.provider, model=self.model, cause=exc
            )
        except httpx.HTTPError as exc:
            from .errors import ProviderUnavailableError

            raise ProviderUnavailableError(
                f"Transport error contacting {self.provider}: {exc}",
                provider=self.provider,
                model=self.model,
                cause=exc,
            )

        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json()
            except Exception:
                pass
            raise from_http_status(
                resp.status_code,
                f"{self.provider} error: {detail}",
                provider=self.provider,
                model=self.model,
            )
        try:
            return resp.json()
        except Exception as exc:  # pragma: no cover - defensive
            from .errors import ProviderUnavailableError

            raise ProviderUnavailableError(
                f"Invalid JSON from {self.provider}: {exc}",
                provider=self.provider,
                model=self.model,
                cause=exc,
            )

    async def _stream_lines(
        self, url: str, *, headers: Dict[str, str], json: Dict
    ) -> AsyncIterator[str]:
        """Yield SSE payloads (strings after the ``data:`` prefix) from a stream."""
        import httpx

        from .errors import from_http_status, ProviderUnavailableError

        try:
            async with httpx.AsyncClient(timeout=self.config.timeout) as client:
                async with client.stream("POST", url, headers=headers, json=json) as resp:
                    if resp.status_code >= 400:
                        detail = await resp.aread()
                        try:
                            detail = detail.decode()
                        except Exception:
                            pass
                        raise from_http_status(
                            resp.status_code,
                            f"{self.provider} stream error: {detail}",
                            provider=self.provider,
                            model=self.model,
                        )
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("data:"):
                            yield line[5:].lstrip()
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                f"Transport error during {self.provider} stream: {exc}",
                provider=self.provider,
                model=self.model,
                cause=exc,
            )
