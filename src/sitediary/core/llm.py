"""LLMClient protocol and OllamaClient. (Phase 1)

The rest of the code only talks to `LLMClient`, so swapping the model (or the
provider) never touches extraction, evals or the agent loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import httpx

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: Role
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)  # set on assistant messages
    tool_name: str | None = None  # set on role="tool" messages (the result of a call)

    def to_ollama(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"function": {"name": c.name, "arguments": c.arguments}} for c in self.tool_calls
            ]
        if self.tool_name:
            msg["tool_name"] = self.tool_name
        return msg


@dataclass
class Response:
    text: str
    tool_calls: list[ToolCall]
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float  # wall-clock, measured on our side
    thinking: str | None = None  # reasoning text, for models that emit it
    raw: dict[str, Any] = field(default_factory=dict, repr=False)  # full provider payload


class LLMClient(Protocol):
    model: str

    def chat(
        self,
        messages: list[Message],
        *,
        schema: dict | None = None,  # JSON schema for structured output
        tools: list[dict] | None = None,  # tool specs (JSON schema per tool)
        temperature: float = 0.0,
    ) -> Response: ...


class LLMError(RuntimeError):
    """The provider returned an error (model missing, server down, bad request...)."""


class OllamaClient:
    """Talks to Ollama's `/api/chat` endpoint. No streaming."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434",
        num_ctx: int = 8192,  # Ollama's default is small and truncates silently
        think: bool | None = None,  # None = model default; False turns off thinking
        timeout: float = 300.0,  # local models can be slow, especially on first load
        http_client: httpx.Client | None = None,  # injectable for tests
    ) -> None:
        self.model = model
        self.num_ctx = num_ctx
        self.think = think
        self._http = http_client or httpx.Client(base_url=base_url, timeout=timeout)

    def chat(
        self,
        messages: list[Message],
        *,
        schema: dict | None = None,
        tools: list[dict] | None = None,
        temperature: float = 0.0,
    ) -> Response:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_ollama() for m in messages],
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": self.num_ctx},
        }
        if schema is not None:
            payload["format"] = schema  # Ollama constrains decoding to this JSON schema
        if tools:
            payload["tools"] = tools
        if self.think is not None:
            payload["think"] = self.think

        start = time.perf_counter()
        try:
            r = self._http.post("/api/chat", json=payload)
        except httpx.ConnectError as e:
            raise LLMError("Cannot reach Ollama. Is it running? (`ollama serve`)") from e
        latency_ms = (time.perf_counter() - start) * 1000

        if r.status_code != 200:
            try:
                detail = r.json().get("error", r.text)
            except ValueError:
                detail = r.text
            raise LLMError(f"Ollama error {r.status_code}: {detail}")

        data = r.json()
        msg = data.get("message", {})
        return Response(
            text=msg.get("content", ""),
            tool_calls=[
                ToolCall(name=c["function"]["name"], arguments=c["function"].get("arguments", {}))
                for c in msg.get("tool_calls") or []
            ],
            model=data.get("model", self.model),
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            latency_ms=latency_ms,
            thinking=msg.get("thinking"),
            raw=data,
        )
