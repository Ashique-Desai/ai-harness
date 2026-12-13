# CLAUDE.md

`sitediary` turns construction-site WhatsApp messages into structured records (attendance first). It runs on a small agent harness written from scratch in Python, using local models through Ollama.

**`PLAN.md` is the source of truth** for scope, design and progress. Read the relevant phase before starting work.

## How we work

- **One phase at a time,** in the order `PLAN.md` gives. Don't start work from a later phase unless asked.
- **The interfaces belong to the user:** `LLMClient`, the `extract()` signature, and the Pydantic schemas (`ChatMessage`, `Person`, `Site`, `PunchEvent`, `Record`, ...). Propose changes to them and wait for agreement. Fill in the implementations and tests.
- **This is a learning project.** Explain any non-obvious code or concept as you write it, and explain anything the user asks about before they accept it. Don't hide logic behind clever abstractions.
- **Keep `PLAN.md` in sync.** Tick an item (`- [x]`) once its code and tests exist. Tick a phase in section 7 only when its "Done when" line is true. Use the `sync-plan` skill to check this.

## Privacy (hard rules)

`data/`, `traces/` and `*.db` contain real names, phone numbers and photos.

- Never commit them, and never send their contents to any external service.
- The exception is `traces/examples/`: traces of runs on made-up or anonymized input only. It is committed to show what traces look like (the repo is public). Before adding a trace there, check it contains no real names, numbers or message text. Traces from real data never go there.
- Read files in `data/` only when the task needs it, for example to learn the export format, and read as little as you need.
- Never copy real names, phone numbers or message text into code, tests, prompts, gold sets or commit messages. Anonymize first: fake names, fake numbers, fake site names.

## Design rules

- **No frameworks** for LLMs or agents (LangChain, LlamaIndex, smolagents, PydanticAI, ...). The point is to build them from first principles.
- **Use code wherever code works:** parsing, pairing in/out punches, hours, name resolution, flags. The model only reads message bodies. Never ask it for something code already knows (sender, date, sent time).
- **Times are in IST and timezone-aware** (`Asia/Kolkata`). Never use naive datetimes. The parser attaches the timezone.
- **Message ids are stable:** a hash of group + sender + sent_at + kind + text hash + occurrence number `n` (for identical messages in the same minute), never the export line number. Ingest is an upsert.
- **Names and sites are resolved through the `people` / `sites` tables and their aliases,** never by on-the-fly string matching. Unknown or ambiguous names get flagged and go to review.
- **Every record keeps its `source_message_ids`,** plus its model, prompt version and run id.
- **Prompts are versioned files** in `prompts/` (`attendance_v1.md`, ...). Record the version in every trace and every record.
- **Ollama:** always set `num_ctx`; use `temperature=0` for extraction.
- **Nothing uncertain goes silently into an output.** It gets flagged and goes to the review queue.

## Commands

```bash
uv sync                    # install dependencies
uv run pytest              # tests (must pass before ticking anything)
uv run ruff check . && uv run ruff format .
uv run sitediary --help
```

Tests must not need a running Ollama. Use `httpx.MockTransport` or a fake `LLMClient` (see `tests/test_llm.py` and `tests/test_structured.py`).

## Layout

The harness core is in `src/sitediary/core/` (`llm`, `structured`, `trace`, `tools`, `agent`, `evals`) and stays free of site-diary specifics. The domain code (`whatsapp`, `people`, `store`, `attendance`, ...) is in `src/sitediary/`. Gold sets go in `evals/datasets/` as JSONL.
