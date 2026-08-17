"""Google Gemini native adapter.

Gemini uses a content/parts model and the API key is passed as a query
parameter. This adapter normalizes messages into Gemini's ``contents`` schema
and maps ``functionCall`` / ``functionResponse`` blocks to the unified
``tool_calls`` representation.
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


def _to_gemini_contents(messages: List[Message]):
    system, rest = split_system(messages)
    contents: List[Dict[str, Any]] = []
    for m in rest:
        parts: List[Dict[str, Any]] = []
        if m.role == Role.ASSISTANT and m.tool_calls:
            if m.content:
                parts.append({"text": m.content})
            for tc in m.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                parts.append({"functionCall": {"name": tc.function.name, "args": args}})
        elif m.role == Role.TOOL or (m.role == Role.USER and m.tool_call_id):
            parts.append(
                {
                    "functionResponse": {
                        "name": m.tool_call_id or "tool",
                        "response": {"result": m.content or ""},
                    }
                }
            )
        else:
            parts.append({"text": m.content or ""})
        contents.append({"role": "model" if m.role == Role.ASSISTANT else "user", "parts": parts})
    return system, contents


def _tools_to_gemini(tools: List[Tool]) -> List[Dict[str, Any]]:
    return [
        {
            "functionDeclarations": [
                {
                    "name": t.function.name,
                    "description": t.function.description or "",
                    "parameters": t.function.parameters or {"type": "object", "properties": {}},
                }
                for t in tools
            ]
        }
    ]


class GeminiAdapter(ModelAdapter):
    provider = "gemini"

    def _url(self, suffix: str) -> str:
        base = (self.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        key = self.config.api_key or ""
        return f"{base}/models/{self.model}:{suffix}?key={key}"

    def _generation_config(self, request: ChatRequest) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {}
        if request.temperature is not None:
            cfg["temperature"] = request.temperature
        if request.top_p is not None:
            cfg["topP"] = request.top_p
        if request.max_tokens is not None:
            cfg["maxOutputTokens"] = request.max_tokens
        if request.n is not None:
            cfg["candidateCount"] = request.n
        if request.stop:
            cfg["stopSequences"] = [request.stop] if isinstance(request.stop, str) else request.stop
        return cfg

    def _body(self, request: ChatRequest, stream: bool) -> Dict[str, Any]:
        system, contents = _to_gemini_contents(request.messages)
        body: Dict[str, Any] = {"contents": contents}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        gcfg = self._generation_config(request)
        if gcfg:
            body["generationConfig"] = gcfg
        if request.tools:
            body["tools"] = _tools_to_gemini(request.tools)
        if stream:
            body["generationConfig"] = {**gcfg, "stream": True}
        return body

    async def chat(self, request: ChatRequest) -> ChatResponse:
        url = self._url("generateContent")
        headers = {"content-type": "application/json"}
        headers.update(self.config.headers)
        data = await self._request_json("POST", url, headers=headers, json=self._body(request, False))
        return self._parse_response(data)

    async def chat_stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        url = self._url("streamGenerateContent") + "&alt=sse"
        headers = {"content-type": "application/json", "accept": "text/event-stream"}
        headers.update(self.config.headers)
        async for raw in self._stream_lines(url, headers=headers, json=self._body(request, True)):
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            # Gemini SSE emits full candidate snapshots per chunk; emit as a delta.
            for cand in data.get("candidates", []):
                text_parts, tool_calls = self._extract_parts(cand.get("content", {}))
                delta = Message(
                    role=Role.ASSISTANT,
                    content="".join(text_parts) or None,
                    tool_calls=tool_calls or None,
                )
                yield StreamChunk(
                    model=self.model,
                    created=now_ts(),
                    choices=[Choice(index=0, delta=delta, finish_reason=normalize_finish_reason(cand.get("finishReason")))],
                )
            if data.get("usageMetadata"):
                u = data["usageMetadata"]
                yield StreamChunk(
                    model=self.model,
                    created=now_ts(),
                    choices=[],
                    usage=normalize_usage(
                        prompt_tokens=u.get("promptTokenCount", 0),
                        completion_tokens=u.get("candidatesTokenCount", 0),
                    ),
                )

    # -- parsing ---------------------------------------------------------
    def _extract_parts(self, content: Dict[str, Any]):
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []
        for part in content.get("parts", []):
            if "text" in part:
                text_parts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    ToolCall(
                        id=fc.get("name", ""),
                        type="function",
                        function={"name": fc.get("name", ""), "arguments": json.dumps(fc.get("args", {}), ensure_ascii=False)},
                    )
                )
        return text_parts, tool_calls

    def _parse_response(self, data: Dict[str, Any]) -> ChatResponse:
        candidates = data.get("candidates", [])
        if not candidates:
            return ChatResponse(
                model=self.model,
                created=now_ts(),
                choices=[Choice(index=0, message=Message(role=Role.ASSISTANT, content=None))],
                usage=self._usage(data),
                raw=data,
            )
        cand = candidates[0]
        text_parts, tool_calls = self._extract_parts(cand.get("content", {}))
        msg = Message(role=Role.ASSISTANT, content="".join(text_parts) or None, tool_calls=tool_calls or None)
        return ChatResponse(
            model=self.model,
            created=now_ts(),
            choices=[Choice(index=0, message=msg, finish_reason=normalize_finish_reason(cand.get("finishReason")))],
            usage=self._usage(data),
            raw=data,
        )

    def _usage(self, data: Dict[str, Any]) -> Usage:
        u = data.get("usageMetadata", {})
        return normalize_usage(
            prompt_tokens=u.get("promptTokenCount", 0),
            completion_tokens=u.get("candidatesTokenCount", 0),
        )


Registry.register(
    "gemini",
    default_base_url="https://generativelanguage.googleapis.com/v1beta",
    display_name="Google Gemini",
    description="Gemini 系列大模型",
)(GeminiAdapter)
