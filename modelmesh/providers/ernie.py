"""Baidu ERNIE (文心一言) native adapter.

ERNIE requires a short-lived ``access_token`` obtained via OAuth from an API key
+ secret key pair. It streams newline-delimited JSON rather than SSE. This
adapter hides both quirks behind the unified interface.
"""
from __future__ import annotations

import json
import time
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from ..base import ModelAdapter
from ..errors import ModelAdapterError, from_http_status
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
from ..utils import normalize_finish_reason, normalize_usage, now_ts

_OAUTH_URL = "https://aip.baidubce.com/oauth/2.0/token"


def _endpoint_for_model(model: str) -> str:
    m = (model or "").lower()
    if "speed" in m:
        return "ernie_speed"
    if "lite" in m:
        return "ernie-lite-8k"
    if "tiny" in m:
        return "ernie-tiny-8k"
    if "char" in m:
        return "ernie-char-8k"
    if "4.0" in m or "bot-4" in m:
        return "completions_pro"
    return "completions"


def _to_ernie_messages(messages: List[Message]):
    out: List[Dict[str, Any]] = []
    for m in messages:
        if m.role == Role.ASSISTANT and m.tool_calls:
            item: Dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                tc = m.tool_calls[0]
                item["function_call"] = {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}
            out.append(item)
        elif m.role == Role.TOOL or (m.role == Role.USER and m.tool_call_id):
            out.append({"role": "tool", "name": m.tool_call_id or "tool", "content": m.content or ""})
        else:
            out.append({"role": m.role.value, "content": m.content or ""})
    return out


def _tools_to_ernie(tools: List[Tool]) -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.function.name,
                "description": t.function.description or "",
                "parameters": t.function.parameters or {},
            },
        }
        for t in tools
    ]


class ErnieAdapter(ModelAdapter):
    provider = "ernie"

    def __init__(self, model: str, config) -> None:
        super().__init__(model, config)
        self._token: Optional[str] = None
        self._token_exp: float = 0.0

    async def _get_token(self) -> str:
        if self._token and time.time() < self._token_exp - 30:
            return self._token
        if not self.config.api_key or not self.config.secret_key:
            from ..errors import ConfigurationError

            raise ConfigurationError(
                "ERNIE requires both ERNIE_API_KEY and ERNIE_SECRET_KEY",
                provider="ernie",
                model=self.model,
            )
        resp = await self._request_json(
            "POST",
            f"{_OAUTH_URL}?grant_type=client_credentials"
            f"&client_id={self.config.api_key}&client_secret={self.config.secret_key}",
        )
        self._token = resp.get("access_token")
        self._token_exp = time.time() + float(resp.get("expires_in", 3600))
        if not self._token:
            from ..errors import AuthenticationError

            raise AuthenticationError("Failed to obtain ERNIE access_token", provider="ernie", model=self.model)
        return self._token

    def _url(self, token: str) -> str:
        endpoint = _endpoint_for_model(self.model)
        return (
            f"https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop/chat/{endpoint}"
            f"?access_token={token}"
        )

    def _body(self, request: ChatRequest, stream: bool) -> Dict[str, Any]:
        body: Dict[str, Any] = {"messages": _to_ernie_messages(request.messages)}
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        if request.max_tokens is not None:
            body["max_tokens"] = request.max_tokens
        if request.stop:
            body["stop"] = [request.stop] if isinstance(request.stop, str) else request.stop
        if request.tools:
            body["tools"] = _tools_to_ernie(request.tools)
        if stream:
            body["stream"] = True
        return body

    async def chat(self, request: ChatRequest) -> ChatResponse:
        token = await self._get_token()
        url = self._url(token)
        headers = {"content-type": "application/json"}
        headers.update(self.config.headers)
        data = await self._request_json("POST", url, headers=headers, json=self._body(request, False))
        return self._parse_response(data)

    async def chat_stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        token = await self._get_token()
        url = self._url(token)
        headers = {"content-type": "application/json", "accept": "text/event-stream"}
        headers.update(self.config.headers)
        body = self._body(request, True)
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            async with client.stream("POST", url, headers=headers, json=body) as resp:
                if resp.status_code >= 400:
                    detail = await resp.aread()
                    raise from_http_status(resp.status_code, f"ERNIE error: {detail.decode()}", provider="ernie", model=self.model)
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if data.get("is_end"):
                        yield StreamChunk(
                            id=str(data.get("id", "")),
                            model=self.model,
                            created=now_ts(),
                            choices=[Choice(index=0, delta=Message(role=Role.ASSISTANT, content=data.get("result")), finish_reason=normalize_finish_reason(data.get("finish_reason")))],
                            usage=self._usage(data),
                        )
                    else:
                        yield StreamChunk(
                            id=str(data.get("id", "")),
                            model=self.model,
                            created=now_ts(),
                            choices=[Choice(index=0, delta=Message(role=Role.ASSISTANT, content=data.get("result")))],
                        )

    # -- parsing ---------------------------------------------------------
    def _usage(self, data: Dict[str, Any]) -> Usage:
        u = data.get("usage", {})
        return normalize_usage(
            prompt_tokens=u.get("prompt_tokens", 0),
            completion_tokens=u.get("completion_tokens", 0),
            total_tokens=u.get("total_tokens", 0),
        )

    def _parse_response(self, data: Dict[str, Any]) -> ChatResponse:
        if data.get("error_code"):
            from ..errors import InvalidRequestError

            raise InvalidRequestError(
                f"ERNIE error {data.get('error_code')}: {data.get('error_msg')}",
                provider="ernie",
                model=self.model,
            )
        tool_calls = None
        if data.get("function_call"):
            fc = data["function_call"]
            tool_calls = [
                ToolCall(
                    id=fc.get("name", ""),
                    type="function",
                    function={"name": fc.get("name", ""), "arguments": fc.get("arguments", "{}")},
                )
            ]
        msg = Message(role=Role.ASSISTANT, content=data.get("result"), tool_calls=tool_calls)
        return ChatResponse(
            id=str(data.get("id", "")),
            model=self.model,
            created=now_ts(),
            choices=[Choice(index=0, message=msg, finish_reason=normalize_finish_reason(data.get("finish_reason")))],
            usage=self._usage(data),
            raw=data,
        )


Registry.register(
    "ernie",
    default_base_url="https://aip.baidubce.com",
    display_name="百度文心",
    description="ERNIE 文心一言系列",
)(ErnieAdapter)
