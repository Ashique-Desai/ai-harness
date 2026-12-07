import json

import httpx
import pytest

from sitediary.core.llm import LLMError, Message, OllamaClient


def make_client(handler) -> OllamaClient:
    http = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    return OllamaClient("test-model", num_ctx=4096, http_client=http)


def test_chat_sends_payload_and_parses_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "message": {"role": "assistant", "content": '{"a": 1}'},
                "prompt_eval_count": 12,
                "eval_count": 5,
            },
        )

    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    resp = make_client(handler).chat([Message(role="user", content="hi")], schema=schema)

    assert seen["path"] == "/api/chat"
    body = seen["body"]
    assert body["stream"] is False
    assert body["format"] == schema
    assert body["options"] == {"temperature": 0.0, "num_ctx": 4096}
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert "tools" not in body
    assert resp.text == '{"a": 1}'
    assert (resp.prompt_tokens, resp.completion_tokens) == (12, 5)
    assert resp.latency_ms >= 0


def test_chat_parses_tool_calls():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "list_people", "arguments": {"site": "Baner"}}}
                    ],
                },
            },
        )

    resp = make_client(handler).chat([Message(role="user", content="who?")], tools=[{"x": 1}])
    assert resp.tool_calls[0].name == "list_people"
    assert resp.tool_calls[0].arguments == {"site": "Baner"}


def test_chat_raises_on_error_status():
    def handler(request):
        return httpx.Response(404, json={"error": "model 'test-model' not found"})

    with pytest.raises(LLMError, match="not found"):
        make_client(handler).chat([Message(role="user", content="hi")])
