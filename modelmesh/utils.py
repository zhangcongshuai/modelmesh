"""Shared conversion helpers used across adapters."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from .types import Message, Role, Usage


def now_ts() -> int:
    return int(time.time())


def to_openai_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    """Convert to OpenAI-style message dicts (keeps tool_calls / tool_call_id)."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        d: Dict[str, Any] = {"role": m.role.value, "content": m.content}
        if m.name is not None:
            d["name"] = m.name
        if m.tool_calls is not None:
            d["tool_calls"] = [tc.model_dump() for tc in m.tool_calls]
        if m.tool_call_id is not None:
            d["tool_call_id"] = m.tool_call_id
        # forward any provider-agnostic extras
        for k, v in m.model_extra.items():
            d.setdefault(k, v)
        out.append({k: v for k, v in d.items() if v is not None or k == "content"})
    return out


def split_system(messages: List[Message]) -> Tuple[Optional[str], List[Message]]:
    """Pull out system messages (concatenated) so they can be sent as a top-level
    parameter for APIs (Anthropic/Gemini) that do not accept role=system inline."""
    system_parts: List[str] = []
    rest: List[Message] = []
    for m in messages:
        if m.role == Role.SYSTEM and m.content:
            system_parts.append(m.content)
        else:
            rest.append(m)
    system = "\n\n".join(system_parts) if system_parts else None
    return system, rest


def normalize_usage(
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> Usage:
    if total_tokens == 0:
        total_tokens = prompt_tokens + completion_tokens
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        extra=extra or {},
    )


def normalize_finish_reason(reason: Optional[str]) -> Optional[str]:
    """Map vendor finish reasons into a small OpenAI-like vocabulary."""
    if not reason:
        return None
    r = reason.lower()
    mapping = {
        "stop": "stop",
        "end_turn": "stop",
        "normal": "stop",
        "tool_calls": "tool_calls",
        "tool_use": "tool_calls",
        "function_call": "tool_calls",
        "length": "length",
        "max_tokens": "length",
        "max_output_tokens": "length",
        "content_filter": "content_filter",
        "sensitive": "content_filter",
    }
    return mapping.get(r, r)
