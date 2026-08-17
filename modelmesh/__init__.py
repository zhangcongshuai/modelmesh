"""modelmesh — a unified multi-model adapter for domestic & international LLMs.

One interface, seamless switching:

    from modelmesh import ChatClient

    client = ChatClient("openai/gpt-4o",
                        fallback=["deepseek/deepseek-chat"])
    resp = await client.chat({
        "model": "openai/gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
    })
"""
from __future__ import annotations

from .base import ModelAdapter
from .client import ChatClient, SyncChatClient
from .config import ProviderConfig, resolve_config
from .errors import (
    AuthenticationError,
    ConfigurationError,
    InvalidRequestError,
    ModelAdapterError,
    ModelNotFoundError,
    ProviderUnavailableError,
    RateLimitError,
)
from .registry import Registry, register
from .types import (
    ChatRequest,
    ChatResponse,
    Message,
    Role,
    StreamChunk,
    Tool,
    ToolCall,
    Usage,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ChatClient",
    "SyncChatClient",
    "ModelAdapter",
    "Registry",
    "register",
    "ProviderConfig",
    "resolve_config",
    "ChatRequest",
    "ChatResponse",
    "StreamChunk",
    "Message",
    "Role",
    "Tool",
    "ToolCall",
    "Usage",
    "ModelAdapterError",
    "AuthenticationError",
    "RateLimitError",
    "InvalidRequestError",
    "ProviderUnavailableError",
    "ModelNotFoundError",
    "ConfigurationError",
]
