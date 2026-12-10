# Example traces

These traces come from runs on **made-up input only**. Traces from real WhatsApp
data stay in `traces/<date>/`, which is git-ignored. Before adding a file here,
check that it has no real names, phone numbers or message text.

Each file is JSONL: one line per model call, written by
`sitediary.core.trace.TracingClient`. Load one with `read_trace(path)`.

| File | What it shows |
| --- | --- |
| `hello.jsonl` | The simplest call: one user message, plain-text reply. |
| `extract_punch.jsonl` | `extract()` with a JSON schema on a made-up punch-in message. The model wrote `"09:15:00.000Z"`, and the `Z` (UTC) made Pydantic attach a UTC timezone to the time. Something to handle when the attendance schemas are built. |

Fields per line: `ts` (IST), `run_id`, `seq` (call order within the run),
`prompt_version`, `model`, `temperature`, `num_ctx`, `messages`, `schema`,
`tools`, then either `output`, `thinking`, `tool_calls`, `prompt_tokens`,
`completion_tokens`, `latency_ms`, plus `error: null`, or, if the call failed,
only `error`.
