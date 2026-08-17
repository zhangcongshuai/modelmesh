"""Configuration resolution for providers.

Each adapter is constructed with a :class:`ProviderConfig`. API keys are
resolved with the precedence: explicit argument > provider-level override >
environment variable. ``base_url`` falls back to the provider's registered
default (see ``modelmesh/providers``).
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field

# Per-provider environment variable names. ``secret_key`` is only needed by
# providers that use a separate secret (e.g. Baidu ERNIE OAuth).
ENV_MAP: Dict[str, Dict[str, str]] = {
    "openai": {"api_key": "OPENAI_API_KEY"},
    "anthropic": {"api_key": "ANTHROPIC_API_KEY"},
    "gemini": {"api_key": "GOOGLE_API_KEY"},
    "deepseek": {"api_key": "DEEPSEEK_API_KEY"},
    "moonshot": {"api_key": "MOONSHOT_API_KEY"},
    "qwen": {"api_key": "DASHSCOPE_API_KEY"},
    "doubao": {"api_key": "DOUBAO_API_KEY"},
    "hunyuan": {"api_key": "HUNYUAN_API_KEY"},
    "baichuan": {"api_key": "BAICHUAN_API_KEY"},
    "zhipu": {"api_key": "ZHIPU_API_KEY"},
    "ernie": {"api_key": "ERNIE_API_KEY", "secret_key": "ERNIE_SECRET_KEY"},
}


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    api_key: Optional[str] = None
    secret_key: Optional[str] = None
    base_url: Optional[str] = None
    api_version: Optional[str] = None
    timeout: float = 60.0
    max_retries: int = 2
    extra: Dict[str, Any] = Field(default_factory=dict)

    @property
    def headers(self) -> Dict[str, str]:
        return dict(self.extra.get("headers", {}) or {})


def resolve_config(
    provider: str,
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    secret_key: Optional[str] = None,
    base_url: Optional[str] = None,
    default_base_url: Optional[str] = None,
    timeout: float = 60.0,
    max_retries: int = 2,
    overrides: Optional[Dict[str, Any]] = None,
) -> ProviderConfig:
    """Build a ProviderConfig, resolving API keys from overrides then env."""
    env = ENV_MAP.get(provider, {})
    resolved_key = api_key or (overrides or {}).get("api_key") or _env(env.get("api_key"))
    resolved_secret = secret_key or (overrides or {}).get("secret_key") or _env(env.get("secret_key"))
    resolved_base = base_url or (overrides or {}).get("base_url") or default_base_url

    cfg = ProviderConfig(
        api_key=resolved_key,
        secret_key=resolved_secret,
        base_url=resolved_base,
        timeout=timeout,
        max_retries=max_retries,
    )
    if overrides:
        for k, v in overrides.items():
            if k not in ("api_key", "secret_key", "base_url") and v is not None:
                cfg.extra[k] = v
    if not cfg.api_key and provider not in ("ollama",):
        # Some local providers may not need a key; only surface as a soft note.
        pass
    return cfg


def _env(name: Optional[str]) -> Optional[str]:
    return os.environ.get(name) if name else None
