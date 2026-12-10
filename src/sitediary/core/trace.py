"""JSONL tracing of every model call. (Phase 1)

`TracingClient` wraps any `LLMClient` and has the same `chat()` signature, so
code that takes an `LLMClient` (extract(), evals, the agent loop) gets tracing
without knowing it exists:

    llm = TracingClient(OllamaClient("qwen3.5:4b"), prompt_version="attendance_v1")
    extract(llm, PunchExtraction, instructions, text)   # every call is traced

Each call appends one JSON line to `traces/<IST date>/<run_id>.jsonl`. A run
is one logical job (one CLI command, one eval run); every model call in it,
including extract()'s repair retries, shares the run id and gets an increasing
`seq` number so you can read the calls back in order.

Traces contain real message text: `traces/` is git-ignored and must stay local.
Replay (re-running a saved trace against another model) is Phase 8.
"""

from __future__ import annotations

import json
import secrets
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from sitediary.core.llm import LLMClient, Message, Response

IST = ZoneInfo("Asia/Kolkata")


def new_run_id() -> str:
    """Sortable and unique: IST timestamp + random suffix, e.g. `20261210-143005-a1b2c3`."""
    return f"{datetime.now(IST):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


class TracingClient:
    """An `LLMClient` that forwards to `inner` and writes one trace line per call."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        run_id: str | None = None,
        prompt_version: str | None = None,  # e.g. "attendance_v1"; None for ad-hoc chat
        trace_dir: Path | str = "traces",
    ) -> None:
        self.inner = inner
        self.run_id = run_id or new_run_id()
        self.prompt_version = prompt_version
        # The folder is fixed when the run starts, so a run that crosses midnight
        # stays in one file.
        day = datetime.now(IST).strftime("%Y-%m-%d")
        self.path = Path(trace_dir) / day / f"{self.run_id}.jsonl"
        self.seq = 0

    @property
    def model(self) -> str:
        return self.inner.model

    def chat(
        self,
        messages: list[Message],
        *,
        schema: dict | None = None,
        tools: list[dict] | None = None,
        temperature: float = 0.0,
    ) -> Response:
        self.seq += 1
        entry: dict[str, Any] = {
            "ts": datetime.now(IST).isoformat(),  # e.g. 2026-12-10T14:30:05.123+05:30
            "run_id": self.run_id,
            "seq": self.seq,
            "prompt_version": self.prompt_version,
            "model": self.inner.model,
            "temperature": temperature,
            # num_ctx is an Ollama setting, not part of LLMClient, so read it if present.
            "num_ctx": getattr(self.inner, "num_ctx", None),
            "messages": [asdict(m) for m in messages],
            "schema": schema,
            "tools": tools,
        }
        try:
            resp = self.inner.chat(messages, schema=schema, tools=tools, temperature=temperature)
        except Exception as e:
            # A failed call is exactly what you want to see in a trace: log it, then
            # re-raise so the caller still handles the error as before.
            entry["error"] = f"{type(e).__name__}: {e}"
            self._write(entry)
            raise

        entry.update(
            {
                "model": resp.model,  # what the provider actually ran (may add a tag)
                "output": resp.text,
                "thinking": resp.thinking,
                "tool_calls": [asdict(c) for c in resp.tool_calls],
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "latency_ms": round(resp.latency_ms, 1),
                "error": None,
            }
        )
        self._write(entry)
        return resp

    def _write(self, entry: dict[str, Any]) -> None:
        # Open, append, close on every call: slower than keeping the file open, but
        # a crash mid-run never loses lines that were already written.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            # ensure_ascii=False keeps Devanagari etc. readable in the file.
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_trace(path: Path | str) -> list[dict[str, Any]]:
    """Load a trace file back as a list of entries, in call order."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
