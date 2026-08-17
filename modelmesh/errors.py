"""Unified error hierarchy.

Every provider adapter catches its transport / API errors and re-raises them as
one of these so that callers can handle failures uniformly regardless of which
model is currently selected.
"""
from __future__ import annotations

from typing import Optional


class ModelAdapterError(Exception):
    """Base class for all modelmesh errors."""

    def __init__(
        self,
        message: str,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        status_code: Optional[int] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.cause = cause
        super().__init__(message)


class AuthenticationError(ModelAdapterError):
    """Invalid or missing API key / token (HTTP 401)."""


class RateLimitError(ModelAdapterError):
    """Provider rate limit or quota exceeded (HTTP 429)."""


class InvalidRequestError(ModelAdapterError):
    """Malformed request, unsupported parameter, or content policy (HTTP 400/422/403)."""


class ProviderUnavailableError(ModelAdapterError):
    """Upstream provider is down or returned 5xx."""


class ModelNotFoundError(ModelAdapterError):
    """The requested model does not exist or is not accessible."""


class ConfigurationError(ModelAdapterError):
    """Local misconfiguration (missing API key, unknown provider, etc.)."""


def from_http_status(
    status_code: int,
    message: str,
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> ModelAdapterError:
    """Map an HTTP status code to the appropriate unified error type."""
    if status_code == 401:
        return AuthenticationError(message, provider=provider, model=model, status_code=status_code)
    if status_code == 404:
        return ModelNotFoundError(message, provider=provider, model=model, status_code=status_code)
    if status_code == 429:
        return RateLimitError(message, provider=provider, model=model, status_code=status_code)
    if 400 <= status_code < 500:
        return InvalidRequestError(message, provider=provider, model=model, status_code=status_code)
    if status_code >= 500:
        return ProviderUnavailableError(message, provider=provider, model=model, status_code=status_code)
    return ModelAdapterError(message, provider=provider, model=model, status_code=status_code)
