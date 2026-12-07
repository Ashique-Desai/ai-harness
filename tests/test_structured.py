from datetime import time
from typing import Literal

from pydantic import BaseModel

from sitediary.core.llm import Message, Response
from sitediary.core.structured import extract


class PunchEvent(BaseModel):
    event: Literal["in", "out"]
    stated_time: time | None
    person: str | None


class PunchExtraction(BaseModel):
    events: list[PunchEvent]


class FakeLLM:
    """Returns canned replies in order and records what it was sent."""

    model = "fake"

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[list[Message]] = []

    def chat(self, messages, *, schema=None, tools=None, temperature=0.0) -> Response:
        self.calls.append(list(messages))
        return Response(self.replies.pop(0), [], self.model, 0, 0, 0.0)


GOOD = '{"events": [{"event": "in", "stated_time": "09:05:00", "person": null}]}'
BAD = '{"events": [{"event": "arrived", "stated_time": "9", "person": null}]}'


def test_valid_first_try():
    llm = FakeLLM([GOOD])
    r = extract(llm, PunchExtraction, "Extract punches.", "in 9.05")
    assert r.ok and r.attempts == 1 and not r.needed_repair
    assert r.value.events[0].stated_time == time(9, 5)


def test_repair_sends_error_back():
    llm = FakeLLM([BAD, GOOD])
    r = extract(llm, PunchExtraction, "Extract punches.", "in 9.05")
    assert r.ok and r.attempts == 2 and r.needed_repair
    second_call = llm.calls[1]
    assert second_call[-2].role == "assistant" and second_call[-2].content == BAD
    assert "events.0.event" in second_call[-1].content


def test_gives_up_after_max_retries():
    llm = FakeLLM([BAD, BAD, BAD])
    r = extract(llm, PunchExtraction, "Extract punches.", "in 9.05", max_retries=2)
    assert not r.ok and r.attempts == 3 and len(r.errors) == 3
