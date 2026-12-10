from datetime import datetime

import pytest
from pydantic import BaseModel

from sitediary.core.llm import LLMError, Message, Response, ToolCall
from sitediary.core.structured import extract
from sitediary.core.trace import TracingClient, read_trace


class FakeLLM:
    """Returns canned replies in order; raises if a reply is an exception."""

    model = "fake"
    num_ctx = 4096

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, *, schema=None, tools=None, temperature=0.0) -> Response:
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Response(reply, [], self.model, 12, 3, 45.67)


def test_writes_one_line_per_call(tmp_path):
    llm = TracingClient(FakeLLM(["hi", "there"]), prompt_version="v1", trace_dir=tmp_path)
    llm.chat([Message("user", "hello")])
    llm.chat([Message("user", "again")], temperature=0.7)

    entries = read_trace(llm.path)
    assert [e["seq"] for e in entries] == [1, 2]
    first = entries[0]
    assert first["run_id"] == llm.run_id
    assert first["prompt_version"] == "v1"
    assert first["model"] == "fake"
    assert first["num_ctx"] == 4096
    assert first["messages"][0]["content"] == "hello"
    assert first["output"] == "hi"
    assert (first["prompt_tokens"], first["completion_tokens"]) == (12, 3)
    assert first["latency_ms"] == 45.7
    assert first["error"] is None
    assert entries[1]["temperature"] == 0.7


def test_timestamp_is_ist_and_tz_aware(tmp_path):
    llm = TracingClient(FakeLLM(["ok"]), trace_dir=tmp_path)
    llm.chat([Message("user", "x")])
    ts = datetime.fromisoformat(read_trace(llm.path)[0]["ts"])
    assert ts.tzinfo is not None
    assert ts.utcoffset().total_seconds() == 5.5 * 3600


def test_error_is_traced_and_reraised(tmp_path):
    llm = TracingClient(FakeLLM([LLMError("model not found")]), trace_dir=tmp_path)
    with pytest.raises(LLMError):
        llm.chat([Message("user", "x")])
    (entry,) = read_trace(llm.path)
    assert entry["error"] == "LLMError: model not found"
    assert "output" not in entry


def test_tool_calls_and_unicode_are_kept(tmp_path):
    class ToolLLM(FakeLLM):
        def chat(self, messages, **kw):
            return Response("", [ToolCall("list_sites", {"active": True})], "fake", 0, 0, 1.0)

    llm = TracingClient(ToolLLM([]), trace_dir=tmp_path)
    llm.chat([Message("user", "रमेश आज आया")], tools=[{"name": "list_sites"}])
    raw = llm.path.read_text(encoding="utf-8")
    assert "रमेश" in raw  # not \u-escaped
    entry = read_trace(llm.path)[0]
    assert entry["tool_calls"] == [{"name": "list_sites", "arguments": {"active": True}}]
    assert entry["tools"] == [{"name": "list_sites"}]


def test_extract_repairs_share_the_run(tmp_path):
    class Out(BaseModel):
        n: int

    llm = TracingClient(FakeLLM(['{"n": "x"}', '{"n": 3}']), trace_dir=tmp_path)
    r = extract(llm, Out, "Return n.", "three")
    assert r.ok and r.attempts == 2

    entries = read_trace(llm.path)
    assert [e["seq"] for e in entries] == [1, 2]
    assert {e["run_id"] for e in entries} == {llm.run_id}
    assert entries[0]["schema"] == Out.model_json_schema()
    # The repair call carries the bad answer and the validation error back to the model.
    assert entries[1]["messages"][-2]["content"] == '{"n": "x"}'
