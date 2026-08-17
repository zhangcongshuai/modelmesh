"""Provider registry using a decorator-based plugin pattern.

Built-in adapters self-register when their modules are imported. External code
can register custom providers via :func:`register` or the :meth:`Registry.register`
decorator, enabling first-class extensibility without forking the library.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Type

from .base import ModelAdapter
from .config import ProviderConfig

# Metadata kept per provider key.
_PROVIDERS: Dict[str, Type[ModelAdapter]] = {}
_DEFAULTS: Dict[str, Dict] = {}
_METADATA: Dict[str, Dict] = {}


class Registry:
    @classmethod
    def register(
        cls,
        provider: str,
        *,
        default_base_url: Optional[str] = None,
        display_name: Optional[str] = None,
        description: str = "",
        supports_stream: bool = True,
        supports_tools: bool = True,
    ):
        """Class decorator that registers an adapter under ``provider``."""

        def decorator(adapter_cls: Type[ModelAdapter]) -> Type[ModelAdapter]:
            _PROVIDERS[provider] = adapter_cls
            _DEFAULTS[provider] = {"base_url": default_base_url}
            _METADATA[provider] = {
                "display_name": display_name or provider,
                "description": description,
                "supports_stream": supports_stream,
                "supports_tools": supports_tools,
            }
            return adapter_cls

        return decorator

    @classmethod
    def ensure_builtins(cls) -> None:
        """Import built-in provider modules so their decorators run (idempotent)."""
        if _PROVIDERS:
            return
        from . import providers  # noqa: F401  (triggers registrations)

    @classmethod
    def create(cls, provider: str, model: str, config: ProviderConfig) -> ModelAdapter:
        cls.ensure_builtins()
        adapter_cls = _PROVIDERS.get(provider)
        if adapter_cls is None:
            from .errors import ConfigurationError

            raise ConfigurationError(
                f"Unknown provider '{provider}'. Register it with Registry.register "
                f"or use an OpenAI-compatible base URL.",
                provider=provider,
                model=model,
            )
        adapter = adapter_cls(model=model, config=config)
        adapter.provider = provider
        return adapter

    @classmethod
    def defaults(cls, provider: str) -> Dict:
        cls.ensure_builtins()
        return _DEFAULTS.get(provider, {})

    @classmethod
    def list_providers(cls) -> List[str]:
        cls.ensure_builtins()
        return sorted(_PROVIDERS.keys())

    @classmethod
    def metadata(cls, provider: str) -> Dict:
        cls.ensure_builtins()
        return _METADATA.get(provider, {})

    @classmethod
    def unregister(cls, provider: str) -> None:
        _PROVIDERS.pop(provider, None)
        _DEFAULTS.pop(provider, None)
        _METADATA.pop(provider, None)


# Public alias so users can do ``from modelmesh import register``.
register = Registry.register
