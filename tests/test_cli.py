"""Tests for `sitediary chat`. No running Ollama: the HTTP layer is faked.

The CLI builds its own `OllamaClient`, so we swap `sitediary.cli.OllamaClient` for
a version whose HTTP client uses `httpx.MockTransport` (a function standing in for
the Ollama server).
"""

import json
from functools import partial
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

from sitediary import cli
from sitediary.core.llm import OllamaClient
from sitediary.core.trace import read_trace

runner = CliRunner()


@pytest.fixture
def fake_ollama(monkeypatch):
    """Patch the CLI to talk to a fake server. Returns the list of request bodies seen."""
    seen: list[dict] = []
    state = {"status": 200}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        if state["status"] != 200:
            return httpx.Response(state["status"], json={"error": "model 'nope' not found"})
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "message": {"role": "assistant", "content": "Hello [there]"},
                "prompt_eval_count": 18,
                "eval_count": 2,
            },
        )

    http = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(cli, "OllamaClient", partial(OllamaClient, http_client=http))
    return SimpleNamespace(requests=seen, state=state)


def test_chat_prints_reply_and_writes_trace(fake_ollama, tmp_path):
    result = runner.invoke(cli.app, ["chat", "say hello", "--trace-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "Hello [there]" in result.output  # brackets printed as-is, not eaten by rich
    assert "18 in / 2 out" in result.output

    (trace_file,) = tmp_path.rglob("*.jsonl")
    (entry,) = read_trace(trace_file)
    assert entry["output"] == "Hello [there]"
    assert entry["messages"] == [
        {"role": "user", "content": "say hello", "tool_calls": [], "tool_name": None}
    ]


def test_options_reach_the_request(fake_ollama, tmp_path):
    args = ["chat", "hi", "--system", "Be terse.", "--num-ctx", "2048"]
    args += ["--temperature", "0.5", "--no-think", "--model", "m2", "--trace-dir", str(tmp_path)]
    result = runner.invoke(cli.app, args)

    assert result.exit_code == 0, result.output
    (body,) = fake_ollama.requests
    assert body["model"] == "m2"
    assert body["options"] == {"temperature": 0.5, "num_ctx": 2048}
    assert body["think"] is False
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_think_not_sent_by_default(fake_ollama, tmp_path):
    runner.invoke(cli.app, ["chat", "hi", "--trace-dir", str(tmp_path)])
    assert "think" not in fake_ollama.requests[0]


def test_ollama_error_exits_1_and_is_traced(fake_ollama, tmp_path):
    fake_ollama.state["status"] = 404
    result = runner.invoke(cli.app, ["chat", "hi", "--model", "nope", "--trace-dir", str(tmp_path)])

    assert result.exit_code == 1
    assert "not found" in result.output
    assert "Traceback" not in result.output
    (trace_file,) = tmp_path.rglob("*.jsonl")
    assert "not found" in read_trace(trace_file)[0]["error"]
