"""Built-in provider adapters.

Importing this package triggers all ``@Registry.register`` decorators defined in
the adapter modules below, which populates the global provider registry.
"""
from __future__ import annotations

from . import anthropic, ernie, gemini, openai_compat  # noqa: F401

__all__ = ["openai_compat", "anthropic", "gemini", "ernie"]
