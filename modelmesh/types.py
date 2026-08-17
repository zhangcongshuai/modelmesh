"""Unified, provider-agnostic data types for modelmesh.

All adapters normalize their vendor-specific payloads into these types so that
callers can switch between domestic and international models without changing
a single line of business code.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class FunctionCall(BaseModel):
    name: str
    arguments: str  # JSON string, kept as string to match OpenAI semantics


class ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: FunctionCall


class Message(BaseModel):
    """A single chat message in the unified format (OpenAI-flavored)."""

    model_config = ConfigDict(extra="allow")

    role: Role
    content: Optional[str] = None
    name: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None


class FunctionDef(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None


class Tool(BaseModel):
    type: str = "function"
    function: FunctionDef


class ResponseFormat(BaseModel):
    type: str = "text"  # "text" | "json_object"

    model_config = ConfigDict(extra="allow")


class ChatRequest(BaseModel):
    """Unified chat completion request.

    Extra fields (e.g. ``frequency_penalty``, vendor-specific knobs) are kept
    thanks to ``extra="allow"`` and forwarded verbatim to the underlying API.
    """

    model_config = ConfigDict(extra="allow")

    model: str  # full reference, e.g. "openai/gpt-4o" or "deepseek/deepseek-chat"
    messages: List[Message]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    n: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[Any] = None
    response_format: Optional[ResponseFormat] = None
    seed: Optional[int] = None
    user: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(exclude_none=True, by_alias=True)


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    extra: Dict[str, Any] = Field(default_factory=dict)


class Choice(BaseModel):
    index: int = 0
    message: Optional[Message] = None  # for non-streaming responses
    delta: Optional[Message] = None  # for streaming chunks
    finish_reason: Optional[str] = None


class ChatResponse(BaseModel):
    id: str = ""
    model: str = ""
    created: int = 0
    object: str = "chat.completion"
    choices: List[Choice] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    raw: Optional[Dict[str, Any]] = None  # original provider payload


class StreamChunk(BaseModel):
    id: str = ""
    model: str = ""
    created: int = 0
    object: str = "chat.completion.chunk"
    choices: List[Choice] = Field(default_factory=list)
    usage: Optional[Usage] = None
    raw: Optional[Dict[str, Any]] = None
