"""OpenAI-compatible adapter.

A single implementation that, through configuration only, serves every vendor
exposing an OpenAI-compatible Chat Completions endpoint: OpenAI, DeepSeek,
Moonshot (Kimi), Qwen (DashScope compatible-mode), Doubao (Volcano Ark),
Tencent Hunyuan, Baichuan, Zhipu GLM, and any self-hosted gateway. This is the
primary extensibility path — point ``base_url`` at an OpenAI-compatible server
and it just works.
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
    ToolCall,
    Usage,
)
from ..utils import now_ts, normalize_finish_reason, normalize_usage, to_openai_messages


def _base_endpoint(base_url: Optional[str]) -> str:
    if not base_url:
        raise ModelAdapterError(
            "base_url is required for OpenAI-compatible providers",
            provider="openai-compatible",
            model="",
        )
    return base_url.rstrip("/")


def _message_from_dict(d: Dict[str, Any]) -> Message:
    role = Role(d.get("role", "assistant"))
    tool_calls = None
    if d.get("tool_calls"):
        tool_calls = [
            ToolCall(
                id=tc.get("id", ""),
                type=tc.get("type", "function"),
                function={
                    "name": tc.get("function", {}).get("name", ""),
                    "arguments": tc.get("function", {}).get("arguments", "{}"),
                },
            )
            for tc in d["tool_calls"]
        ]
    return Message(role=role, content=d.get("content"), tool_calls=tool_calls)


class OpenAICompatibleAdapter(ModelAdapter):
    provider = "openai-compatible"

    # -- non-streaming ---------------------------------------------------
    async def chat(self, request: ChatRequest) -> ChatResponse:
        url = f"{_base_endpoint(self.base_url)}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key or ''}",
            "Content-Type": "application/json",
        }
        headers.update(self.config.headers)
        payload = request.to_dict()
        payload["model"] = self.model
        payload["messages"] = to_openai_messages(request.messages)
        if "stream" in payload:
            payload["stream"] = False

        data = await self._request_json("POST", url, headers=headers, json=payload)
        return self._parse_response(data)

    # -- streaming -------------------------------------------------------
    async def chat_stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        url = f"{_base_endpoint(self.base_url)}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key or ''}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        headers.update(self.config.headers)
        payload = request.to_dict()
        payload["model"] = self.model
        payload["messages"] = to_openai_messages(request.messages)
        payload["stream"] = True

        async for raw in self._stream_lines(url, headers=headers, json=payload):
            if raw == "[DONE]":
                return
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            yield self._parse_chunk(data)

    # -- embeddings (optional) ------------------------------------------
    async def embed(self, texts: List[str], **kwargs) -> List[List[float]]:
        url = f"{_base_endpoint(self.base_url)}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.config.api_key or ''}",
            "Content-Type": "application/json",
        }
        headers.update(self.config.headers)
        payload = {"model": self.model, "input": texts, **kwargs}
        data = await self._request_json("POST", url, headers=headers, json=payload)
        return [item["embedding"] for item in data["data"]]

    # -- parsing ---------------------------------------------------------
    def _parse_response(self, data: Dict[str, Any]) -> ChatResponse:
        choices = [
            Choice(
                index=c.get("index", i),
                message=_message_from_dict(c.get("message", {})),
                finish_reason=normalize_finish_reason(c.get("finish_reason")),
            )
            for i, c in enumerate(data.get("choices", []))
        ]
        return ChatResponse(
            id=data.get("id", ""),
            model=data.get("model", self.model),
            created=data.get("created", now_ts()),
            choices=choices,
            usage=self._parse_usage(data.get("usage")),
            raw=data,
        )

    def _parse_chunk(self, data: Dict[str, Any]) -> StreamChunk:
        choices = []
        for i, c in enumerate(data.get("choices", [])):
            delta = c.get("delta", {})
            tool_calls = None
            if delta.get("tool_calls"):
                tool_calls = [
                    ToolCall(
                        id=tc.get("id", ""),
                        type=tc.get("type", "function"),
                        function={
                            "name": (tc.get("function") or {}).get("name", ""),
                            "arguments": (tc.get("function") or {}).get("arguments", ""),
                        },
                    )
                    for tc in delta["tool_calls"]
                ]
            msg = Message(
                role=Role(delta["role"]) if delta.get("role") else Role.ASSISTANT,
                content=delta.get("content"),
                tool_calls=tool_calls,
            )
            choices.append(
                Choice(
                    index=c.get("index", i),
                    delta=msg,
                    finish_reason=normalize_finish_reason(c.get("finish_reason")),
                )
            )
        return StreamChunk(
            id=data.get("id", ""),
            model=data.get("model", self.model),
            created=data.get("created", now_ts()),
            choices=choices,
            usage=self._parse_usage(data.get("usage")) if data.get("usage") else None,
            raw=data,
        )

    @staticmethod
    def _parse_usage(u: Optional[Dict[str, Any]]) -> Usage:
        if not u:
            return Usage()
        return normalize_usage(
            prompt_tokens=u.get("prompt_tokens", 0),
            completion_tokens=u.get("completion_tokens", 0),
            total_tokens=u.get("total_tokens", 0),
            extra={k: v for k, v in u.items() if k not in ("prompt_tokens", "completion_tokens", "total_tokens")},
        )


# Register the adapter under every provider that exposes an OpenAI-compatible
# endpoint. Adding a new compatible vendor is a one-line registration.
_REGISTRATIONS = [
    ("openai", "https://api.openai.com/v1", "OpenAI", "GPT-4o / 4 / 3.5 etc."),
    ("deepseek", "https://api.deepseek.com/v1", "DeepSeek", "DeepSeek-Chat / Reasoner"),
    ("moonshot", "https://api.moonshot.cn/v1", "Moonshot AI", "Kimi 系列大模型"),
    ("qwen", "https://dashscope.aliyuncs.com/compatible-mode/v1", "阿里云百炼", "通义千问 Qwen 系列"),
    ("doubao", "https://ark.cn-beijing.volces.com/api/v3", "火山方舟", "字节豆包 Doubao 系列"),
    ("hunyuan", "https://api.hunyuan.cloud.tencent.com/v1", "腾讯混元", "Hunyuan 系列"),
    ("baichuan", "https://api.baichuan-ai.com/v1", "百川智能", "Baichuan 系列"),
    ("zhipu", "https://open.bigmodel.cn/api/paas/v4", "智谱 AI", "GLM 系列（兼容模式）"),
]

for _prov, _url, _disp, _desc in _REGISTRATIONS:
    Registry.register(
        _prov,
        default_base_url=_url,
        display_name=_disp,
        description=_desc,
    )(OpenAICompatibleAdapter)
