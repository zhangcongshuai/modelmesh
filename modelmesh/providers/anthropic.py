"""Anthropic (Claude) native adapter.

Anthropic's Messages API differs from OpenAI in three important ways: the
``system`` prompt is a top-level parameter, tool calls are modeled as
``tool_use`` content blocks, and streaming uses typed SSE events. This adapter
normalizes all of that back into the unified modelmesh types.
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List, Optional

from ..base import ModelAdapter
from ..errors import ModelAdapterError
from ..registry import Registry
from ..types import (
    ChatRequest,
    ChatResponse,
    Choice,
    Message,
    Role,
    StreamChunk,
    Tool,
    ToolCall,
)
from ..utils import normalize_finish_reason, normalize_usage, now_ts, split_system


def _to_anthropic_messages(messages: List[Message]):
    """Return (system_str, anthropic_messages)."""
    system, rest = split_system(messages)
    out: List[Dict[str, Any]] = []
    for m in rest:
        blocks: List[Dict[str, Any]] = []
        if m.role == Role.ASSISTANT and m.tool_calls:
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                blocks.append(
                    {"type": "tool_use", "id": tc.id, "name": tc.function.name, "input": args}
                )
        elif m.role == Role.TOOL or (m.role == Role.USER and m.tool_call_id):
            blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id or "",
                    "content": m.content or "",
                }
            )
        else:
            blocks.append({"type": "text", "text": m.content or ""})
        out.append({"role": "assistant" if m.role == Role.ASSISTANT else "user", "content": blocks})
    return system, out


def _tool_to_anthropic(tools: List[Tool]) -> List[Dict[str, Any]]:
    return [
        {
            "name": t.function.name,
            "description": t.function.description or "",
            "input_schema": t.function.parameters or {"type": "object", "properties": {}},
        }
        for t in tools
    ]


class AnthropicAdapter(ModelAdapter):
    provider = "anthropic"

    async def chat(self, request: ChatRequest) -> ChatResponse:
        url = f"{(self.base_url or 'https://api.anthropic.com').rstrip('/')}/v1/messages"
        headers = {
            "x-api-key": self.config.api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        headers.update(self.config.headers)
        system, msgs = _to_anthropic_messages(request.messages)
        body: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_tokens or 1024,
            "messages": msgs,
        }
        if system:
            body["system"] = system
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        if request.stop:
            body["stop_sequences"] = [request.stop] if isinstance(request.stop, str) else request.stop
        if request.tools:
            body["tools"] = _tool_to_anthropic(request.tools)
        if request.response_format and request.response_format.type == "json_object":
            # Claude supports JSON mode via tool/forced output; best-effort hint.
            body["extra_body"] = {"response_format": {"type": "json_object"}}

        data = await self._request_json("POST", url, headers=headers, json=body)
        return self._parse_response(data)

    async def chat_stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        url = f"{(self.base_url or 'https://api.anthropic.com').rstrip('/')}/v1/messages"
        headers = {
            "x-api-key": self.config.api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "accept": "text/event-stream",
        }
        headers.update(self.config.headers)
        system, msgs = _to_anthropic_messages(request.messages)
        body: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_tokens or 1024,
            "messages": msgs,
            "stream": True,
        }
        if system:
            body["system"] = system
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        if request.tools:
            body["tools"] = _tool_to_anthropic(request.tools)

        openai_id = ""
        finish_reason = None
        usage = None
        async for raw in self._stream_lines(url, headers=headers, json=body):
            if not raw:
                continue
            try:
                evt = json.loads(raw)
            except json.JSONDecodeError:
                continue
            etype = evt.get("type")
            if etype == "message_start":
                openai_id = evt.get("message", {}).get("id", "")
            elif etype == "content_block_delta":
                delta = evt.get("delta", {})
                if delta.get("type") == "text_delta":
                    yield StreamChunk(
                        id=openai_id,
                        model=self.model,
                        created=now_ts(),
                        choices=[Choice(index=0, delta=Message(role=Role.ASSISTANT, content=delta.get("text", "")))],
                    )
                elif delta.get("type") == "input_json_delta":
                    # partial tool argument json; emitted as it accumulates
                    yield StreamChunk(
                        id=openai_id,
                        model=self.model,
                        created=now_ts(),
                        choices=[Choice(index=0, delta=Message(role=Role.ASSISTANT))],
                        raw={"partial_tool_json": delta.get("partial_json", "")},
                    )
            elif etype == "message_delta":
                finish_reason = normalize_finish_reason(evt.get("delta", {}).get("stop_reason"))
                u = evt.get("usage", {})
                if "output_tokens" in u:
                    usage = normalize_usage(completion_tokens=u["output_tokens"])
            elif etype == "message_stop":
                yield StreamChunk(
                    id=openai_id,
                    model=self.model,
                    created=now_ts(),
                    choices=[Choice(index=0, finish_reason=finish_reason)],
                    usage=usage,
                )

    # -- parsing ---------------------------------------------------------
    def _parse_response(self, data: Dict[str, Any]) -> ChatResponse:
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.get("id", ""),
                        type="function",
                        function={"name": block.get("name", ""), "arguments": json.dumps(block.get("input", {}), ensure_ascii=False)},
                    )
                )
        msg = Message(role=Role.ASSISTANT, content="".join(text_parts) or None, tool_calls=tool_calls or None)
        usage = data.get("usage", {})
        return ChatResponse(
            id=data.get("id", ""),
            model=data.get("model", self.model),
            created=now_ts(),
            choices=[Choice(index=0, message=msg, finish_reason=normalize_finish_reason(data.get("stop_reason")))],
            usage=normalize_usage(
                prompt_tokens=usage.get("input_tokens", 0),
                completion_tokens=usage.get("output_tokens", 0),
            ),
            raw=data,
        )


Registry.register(
    "anthropic",
    default_base_url="https://api.anthropic.com",
    display_name="Anthropic",
    description="Claude 系列大模型",
)(AnthropicAdapter)
