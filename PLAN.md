# Site Diary Agent + Harness Core — Build Plan

_Version 2, 13 Nov 2026. Keep this in the repo root and tick items off as per the progress._

---

## 1. Goal & scope

Build a tool that reads the WhatsApp messages a construction company already sends (text, photos, voice notes) and turns them into structured records the owner can use. Build it on a small **agent harness core** written from scratch in Python, running on **local open models**.

**First feature:** attendance from punch-in/punch-out text messages.

**Learning goals**

1. Understand LLM calls, structured output, tool calling and an agent loop from first principles, with no framework hiding them.
2. Make small local models reliable on messy, multilingual, real-world text.
3. Measure quality with evals from the first week, not at the end.

**Product principle:** supervisors change nothing. They keep using WhatsApp exactly as they do today.

**Engineering principle:** use plain code wherever plain code works, and the model only for what's left. Parsing the chat export, pairing in/out times and adding up hours are code. Understanding a messy message is the model's job.

**Data principle:** every figure traces back to the messages it came from. Wages, disputes and RA bills all depend on being able to show the source.

**In scope:** WhatsApp export parser, LLM client, structured extraction with validation and retries, SQLite storage, evals, tracing, a CLI, a review step for uncertain records, and later an agent loop with tools, photos and voice notes.

**Out of scope for now:** live WhatsApp integration, web UI, user accounts, deployment, fine-tuning. Work from manually exported chats until the extraction has proven useful. The data model below is built so live intake and billing can be added later without schema changes.

---

## 2. Tech stack & setup

| Concern                  | Choice                                                                                             | Why                                                                            |
| ------------------------ | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| Language                 | Python 3.12+                                                                                       | Best AI library ecosystem                                                      |
| Package manager          | `uv`                                                                                               | Fast, handles virtual environments                                             |
| Local models             | Ollama                                                                                             | Easy model management; supports JSON-schema structured output and tool calling |
| Text models              | Two current instruct models of different sizes (roughly 7B and 14B)                                | Check the Ollama library for what's current; test them on your own data        |
| Vision model (Phase 6)   | A current vision-capable model in Ollama                                                           | For material and delivery-note photos                                          |
| Speech to text (Phase 7) | `faster-whisper` first; compare an Indian-language model (e.g. from AI4Bharat) if accuracy is poor | Voice-note quality in Hindi and regional languages varies a lot by model       |
| HTTP                     | `httpx`                                                                                            | Clean API                                                                      |
| Schemas                  | `pydantic` v2                                                                                      | Validation plus JSON Schema generation                                         |
| Storage                  | SQLite (built-in `sqlite3`)                                                                        | Zero setup                                                                     |
| CLI                      | `typer` + `rich`                                                                                   | Readable terminal output                                                       |
| Tests                    | `pytest`                                                                                           | Unit tests and eval runner                                                     |
| Spreadsheet output       | `openpyxl`                                                                                         | Attendance sheet your brother can open in Excel                                |

**VS Code extensions:** Python, Pylance, Ruff, SQLite Viewer, Markdown Preview Mermaid Support.

**Setup**

```bash
# Install uv (see https://docs.astral.sh/uv/ for the Windows command)
curl -LsSf https://astral.sh/uv/install.sh | sh
# Install Ollama from https://ollama.com, then:
ollama pull <small-model>  # qwen3.5:9b, a recent multilingual model.
ollama pull <medium-model> # gemma4:12b, from a different model family, so the comparison tells you more

uv init --package sitediary && cd sitediary
uv add httpx pydantic typer rich openpyxl
uv add --dev pytest ruff
```

**Ollama gotcha:** the default context window is small. Set `num_ctx` on every request (e.g. 8192). Otherwise long prompts are silently cut off and you get bad output with no error.

### Repo layout

```
sitediary/
├── PLAN.md
├── pyproject.toml
├── .gitignore                  # data/, traces/, *.db
├── src/sitediary/
│   ├── core/                   # the reusable harness
│   │   ├── llm.py              # LLMClient protocol + OllamaClient
│   │   ├── structured.py       # extract(): schema, validate, repair
│   │   ├── trace.py            # JSONL tracing, replay
│   │   ├── tools.py            # @tool decorator + registry   (Phase 5)
│   │   ├── agent.py            # agent loop                   (Phase 5)
│   │   └── evals.py            # runner + scorers
│   ├── whatsapp.py             # export parser (no LLM)
│   ├── store.py                # SQLite schema + helpers
│   ├── people.py               # people + sites, name/phone resolution (no LLM)
│   ├── attendance.py           # classify, extract, pair, report
│   ├── materials.py            # Phase 6
│   ├── diary.py                # Phase 7
│   └── cli.py
├── prompts/                    # versioned: attendance_v1.md, ...
├── evals/datasets/             # hand-labelled gold examples
├── data/                       # raw exports (never commit)
├── traces/                     # never commit, except traces/examples/ (anonymized runs only)
└── tests/
```

**Privacy:** the exports contain real names, phone numbers and photos. Keep `data/`, `traces/` and the database out of git, and keep everything on your machine. The one exception is `traces/examples/`: traces of runs on made-up or anonymized messages, committed to show what a trace looks like. Your brother should tell his supervisors what the data is being used for.

---

## 3. Architecture

```mermaid
flowchart LR
    EX[WhatsApp export<br/>chat.txt + media] --> PA[Parser<br/>plain code]
    PA --> DB[(SQLite<br/>messages)]
    DB --> CL[Classify message<br/>attendance / material /<br/>progress / issue / other]
    CL --> EXT[Extract<br/>schema + validate + repair]
    EXT <--> LLM[Local model<br/>via Ollama]
    EXT --> RULES[Rules in code<br/>resolve people + sites,<br/>pair in/out, hours, flags]
    PS[(SQLite<br/>people + sites)] --> RULES
    RULES --> REC[(SQLite<br/>records)]
    REC --> REV[Review queue<br/>uncertain records]
    REC --> OUT[Reports<br/>attendance sheet,<br/>daily summary]
    REC --> AG[Query agent<br/>tools over the DB]
    EXT -. every call .-> TR[Traces]
    REC --> EV[Evals<br/>vs gold labels]
```

### Core pieces

**LLM client**: one interface, so the rest of the code doesn't care which model is behind it.

```python
class LLMClient(Protocol):
    def chat(self, messages: list[Message], *,
             schema: dict | None = None,       # JSON schema for structured output
             tools: list[dict] | None = None,
             temperature: float = 0.0) -> Response: ...   # text, tool_calls, tokens, latency
```

**Structured extraction**: the most important piece for small models.

```python
def extract(llm, schema: type[T], instructions: str, text: str,
            max_retries: int = 2) -> ExtractResult[T]:
    # 1. Prompt = instructions + 2-3 examples + text
    # 2. Call the model with the JSON schema (Ollama constrains the output)
    # 3. Validate with Pydantic
    # 4. On failure, send the error back and ask for a fix
    # 5. Return value, attempts, and whether it needed repair
```

**Tracing**: one JSON line per model call: run id, prompt version, model, input, output, tokens, latency, retries. This is what you read when something goes wrong.

**Evals**: a dataset is a JSONL file of inputs and hand-labelled expected outputs. The runner prints accuracy per field, schema validity rate and retries, per model and prompt version.

**Agent loop (Phase 5)**: used for the owner's questions, where the steps aren't known in advance.

```
messages = [system, question]
for step in range(max_steps):
    resp = llm.chat(messages, tools=registry.specs())
    if not resp.tool_calls:
        return resp.text
    for call in resp.tool_calls:
        result = registry.run(call)      # errors go back to the model as text
        messages.append(tool_result(call, result))
```

### Data model

**Times:** store every timestamp in IST with the timezone attached (`Asia/Kolkata`), never as a naive datetime. Exports have no timezone in them; attach it in the parser.

```python
# Produced by the parser, no LLM involved
class ChatMessage(BaseModel):
    id: str                         # stable: hash(group + sender + sent_at + kind + text hash + n), NOT the export line number
    source: Literal["export", "live"]
    group: str                      # the WhatsApp group name
    sender: str                     # phone number if the export shows it, else display name
    sender_person_id: str | None    # resolved by code from the people table
    sent_at: datetime               # WhatsApp's own timestamp, IST, timezone-aware
    kind: Literal["text", "image", "audio", "other", "system"]
    status: Literal["normal", "edited", "deleted"]
    text: str | None                # visible text without WhatsApp's markers; caption for media; None if deleted
    media_path: str | None
```

`n` counts earlier identical messages (same sender, minute, kind and text), so two "in" messages sent in the same minute get different ids instead of merging. The stable id means the same message gets the same id whether it arrives from an export or, later, from live intake. Re-importing an overlapping export, or a live message that later shows up in an export, never creates a duplicate.

```python
# People and sites: plain tables, maintained by hand and through the review step
class Person(BaseModel):
    id: str
    name: str
    aliases: list[str]              # spellings seen in messages: "Ramesh", "ramesh bhai", "रमेश"
    phone: str | None               # None for workers without a phone, punched in by a supervisor
    trade: str | None               # mason, carpenter, helper, supervisor, ...
    active: bool

class Site(BaseModel):
    id: str
    name: str
    aliases: list[str]

class GroupSite(BaseModel):         # many-to-many: one site can have several groups,
    group: str                      # one group can cover several sites
    site_id: str
    is_default: bool                # the site to assume when a message doesn't name one
```

```python
# Step 1 of the LLM work: what is this message about?
class MessageLabel(BaseModel):
    category: Literal["attendance", "material", "progress", "issue", "other"]

# Step 2: the model extracts ONLY what code can't know
class PunchEvent(BaseModel):
    event: Literal["in", "out"]
    stated_time: time | None        # the time written in the message, if any
    person: str | None              # name as written, only if the message names someone other than the sender
    site: str | None                # only if the message names a site

class PunchExtraction(BaseModel):
    events: list[PunchEvent]        # one message can contain both in and out
```

The model returns names and sites as written. Code resolves them to `person_id` and `site_id` using the aliases. A name that matches no one, or more than one person, goes to the review queue, and the confirmed spelling is added as an alias.

```python
# One generic table for everything derived from messages
class Record(BaseModel):
    id: str
    type: Literal["attendance_day", "material_receipt", "progress", "issue"]
    site_id: str | None
    person_id: str | None
    date: date
    payload: dict                   # type-specific fields, validated by that type's Pydantic model
    source_message_ids: list[str]   # always filled: every figure points back to its messages
    model: str | None               # None if produced by code alone
    prompt_version: str | None
    run_id: str | None
    review_status: Literal["auto", "needs_review", "confirmed", "corrected", "rejected"]
    flags: list[str]
    # Billing hooks, nullable until Phase 7 / Later
    boq_item_id: str | None
    location: str | None            # block / floor / area, e.g. "B-wing, 3rd floor, slab"
    quantity: float | None
    unit: str | None

# Payload for type="attendance_day", built by code from PunchEvents + message metadata
class AttendanceDay(BaseModel):
    time_in: time | None
    time_out: time | None
    hours: float | None
```

New record types (materials, progress, issues, BOQ items) add a payload model, not a table. `boq_item_id`, `location`, `quantity` and `unit` sit on the record itself so that progress and materials can be summed per BOQ item later, which is what links the site diary to billing.

**Flags set by code:** `missing_out`, `missing_in`, `duplicate_punch`, `stated_time_differs_from_sent_time` (e.g. the message says 9:00 but was sent at 10:40), `edited_or_deleted`, `extraction_needed_repair`, `unknown_person`, `ambiguous_person`, `unknown_site`. Flagged records go to the review queue instead of straight into the sheet.

Never ask the model for something code already knows. Sender, date and message time come from the export. The model only reads the message body.

---

## 4. Phased build plan

Each phase is roughly a weekend, some more. Don't move on until "done when" is true.

### Phase 0: Setup and data (an evening)

- [x] Install uv, Ollama, VS Code extensions; pull two models
- [x] Create the repo with the layout above and a `.gitignore`
- [x] Get a chat export **with media** from one site group, about a month long
- [x] Ask your brother: why didn't the software he tried fit? What happens to attendance messages today, who adds them up, how long does it take, are there disputes?
- [x] Ask your brother for a list of workers (name, phone if any, trade) and sites, and which groups cover which sites. Note who gets punched in by someone else
- **Done when:** `uv run pytest` passes, Ollama answers, and the export is in `data/`.

### Phase 1: LLM client + tracing (weekend 1)

- [x] `LLMClient` protocol and `OllamaClient` (`/api/chat`, `num_ctx`, temperature, no streaming)
- [x] JSONL tracer on every call
- [x] `sitediary chat "<prompt>"` CLI command
- **Done when:** you can chat from the CLI and read a clean trace of each call.
- **Learn:** message formats, tokens, context windows, speed on your hardware.

### Phase 2: WhatsApp parser + storage (weekend 1–2)

No LLM in this phase.

- [x] Parse the export into `ChatMessage` rows. Write the parser against your actual file: the line format differs between Android and iPhone and by phone language settings
- [x] Handle multi-line messages, system messages, deleted messages, and media references (match them to the files in the export)
- [x] Stable message ids from group + sender + timestamp + kind + text hash + occurrence number; `source = "export"`; timestamps in IST, timezone-aware
- [x] SQLite tables: `messages`, `people`, `sites`, `group_sites`, `records`, `runs`
- [ ] Load people and sites from your brother's list (a CSV is fine); resolve each message's sender to a `person_id` by phone or alias
- [ ] `sitediary ingest <export-folder>`; make it safe to run twice on overlapping exports (the stable id makes this an upsert)
- [ ] Unit tests with a small anonymized sample, including a re-import of an overlapping export
- **Done when:** every message in the export is a row with the right sender, time and kind, the count matches the chat, and importing the same export twice changes nothing.
- **Learn:** how messy the real data is. Read a few hundred messages yourself and note the patterns: languages, Roman-script Hindi, abbreviations, how in/out times are written, how names are spelled.

### Phase 3: Extraction + evals (weekend 2–3)

- [ ] Hand-label about 100 messages with their category, and about 50 attendance messages with the expected `PunchExtraction`. This is your gold set; commit it (anonymized if the repo is ever shared)
- [x] `extract()` with schema-constrained output and the repair loop
- [ ] Eval runner and scorers: category accuracy, per-field match for events, validity rate, retries
- [ ] `sitediary eval attendance --model X --prompt v1`
- [ ] Try a regex baseline for obvious patterns ("in 9:05", "out 6pm") and compare it with the model
- [ ] Compare both models; iterate on the prompt; version each prompt file
- **Done when:** you have an accuracy table for regex vs. small model vs. medium model, and can see within minutes whether a prompt change helped.
- **Learn:** constrained output, few-shot examples, why evals come before features.

### Phase 4: Attendance, end to end (weekend 3–4)

- [ ] Pipeline: classify → extract → resolve person and site (code) → pair in/out per person per day (code) → hours → flags
- [ ] Save each day as a `records` row of type `attendance_day`, with source message ids, model, prompt version and review status
- [ ] Review queue: `sitediary review` shows flagged records with the original messages; you confirm or correct, including picking the right person for unknown or ambiguous names
- [ ] Save corrections as new gold examples, and confirmed name spellings as aliases
- [ ] `sitediary attendance --month 2026-10` writes an Excel sheet: one row per person per day, plus monthly totals, with trade
- [ ] Give the sheet to your brother and compare it with how attendance was actually tallied that month
- **Done when:** your brother has looked at a real month's sheet and told you what's wrong or missing.
- **Learn:** human review as part of the system, and what a real user actually cares about.

### Phase 5: Tools + agent loop (weekend 5)

The first place a real agent is useful: the owner asks questions in plain language.

- [ ] `@tool` decorator that builds a JSON schema from type hints and docstring; registry with argument validation
- [ ] Tools: `query_attendance(person, site, from_date, to_date)`, `list_people(site, trade)`, `list_sites()`, `search_messages(text, from_date, to_date)`, `get_messages(ids)`, `get_record_sources(record_id)`
- [ ] Agent loop with max steps, tool errors returned as text, full tracing
- [ ] Fallback for models with weak tool calling: ask for `{"tool": ..., "args": ...}` through `extract()`
- [ ] `sitediary ask "How many days did Ramesh work at the Baner site in October?"`
- [ ] A small eval set of 20 questions with known answers
- **Done when:** the agent answers most of the 20 questions correctly and cites the source messages.
- **Learn:** how tool calling works, how models pick (or misuse) tools, when a loop is needed and when a fixed pipeline is better.

### Phase 6: Materials received (weekends 6–7)

- [ ] Extract from text messages: material, quantity, unit, supplier, date, and location if mentioned
- [ ] Store as `records` of type `material_receipt`, with `quantity`, `unit` and `location` on the record; leave `boq_item_id` empty for now
- [ ] Add a vision model for photos of delivery notes and materials; link each photo to nearby text from the same sender
- [ ] Gold set of 30–50 examples; evals per field
- [ ] Materials log per site, with the photo as evidence
- **Done when:** a month's material receipts for one site are in a table your brother recognizes as right.
- **Learn:** multimodal extraction and its failure modes (handwriting, blurry photos).

### Phase 7: Voice notes and the daily diary (weekends 8–9)

- [ ] Transcribe voice notes; measure transcription quality on 20 notes you check by ear
- [ ] Extract progress and issues from transcripts and text. For progress, extract location (block/floor/area), quantity and unit where stated
- [ ] Store as `records` of type `progress` and `issue`; fill `boq_item_id` only once a BOQ has been imported (see Later)
- [ ] Daily summary per site: work done, attendance, materials in, issues, with links back to messages
- **Done when:** your brother reads a week of daily summaries and finds them accurate enough to rely on.
- **Learn:** speech-to-text on Indian languages, chaining steps without compounding errors.

### Phase 8: Replay and model cascade (when needed)

- [ ] `sitediary replay <run_id> --model Y` re-runs saved inputs and diffs the outputs
- [ ] Cascade: small model first; escalate to the bigger model when validation fails, a rule flags the result, or the message is long. Don't rely on the model's own stated confidence
- [ ] Compare small-only, big-only and cascade on accuracy and speed
- **Done when:** you have numbers for the trade-off.

### Later

- **Live WhatsApp intake** instead of manual exports. Live messages come in with `source = "live"` and the same stable ids, so a later export of the same chat matches them instead of duplicating them. Keep the export importer for backfill and for groups that aren't connected
- **BOQ and RA billing:** import the BOQ as records (or a small `boq_items` table), link progress records to BOQ items, and draft RA bill quantities per item and period, each figure with its source messages
- **Escalation:** alert the owner when an issue stays open, attendance or materials look off, or a site goes quiet
- **Semantic search, only if evals show the need:** add it when the Phase 5 questions or the Phase 7 progress and issue searches fail because keyword search misses messages worded differently ("seepage", "leakage", "paani aa raha hai"). Try SQLite FTS5 first, then local embeddings from an Ollama embedding model stored in SQLite (`sqlite-vec`, or plain vectors and a loop at this scale). No separate vector database. The same embeddings could also pick the most similar gold examples as few-shot examples in Phase 3. Never use it for name resolution or for counting: those stay in SQL and the `people` aliases
- A simple web view for your brother
- Material used vs. work done (leakage checks), delay tracking
- Productivity per trade and per person, from attendance plus progress quantities
- A second contractor as a test of whether this generalizes

---

## 5. Tips and pitfalls

**Small models**

- Set `num_ctx` explicitly; use `temperature=0` for extraction.
- One job per call: classify first, then extract. Don't combine.
- Short prompts with 2–3 real examples from your own data beat long instructions.
- Use enums and `Literal[...]` instead of free text; allow `null` so the model doesn't invent values.
- Give the model one message (plus a little surrounding context if needed), not a whole day's chat.

**This data in particular**

- Expect Hindi or a regional language in Roman script, mixed with English, with inconsistent spelling. Put real examples in the prompt.
- Times are written many ways: "9", "9.05", "905", "9 baje", "6pm". Normalize in code after extraction.
- The written time and the sent time can disagree. Keep both.
- Store all times in IST with the timezone attached. Naive datetimes cause off-by-a-day bugs the moment anything runs in UTC.
- The same worker shows up under several spellings, and some workers have no phone. Resolve names through the `people` table and its aliases, never by string match on the fly.
- People forget to punch out, punch twice, or correct themselves in a follow-up message. Rules and the review queue handle these, not the model.
- Wages depend on this output. Anything uncertain goes to review; nothing uncertain goes silently into the sheet.

**Engineering**

- Don't add a framework until you've felt the problem it solves.
- Version prompts and record the version in every trace and every record.
- Cache model responses by (model, prompt version, input) during development.
- Keep raw exports untouched; always reprocess instead of editing records by hand outside the review step.
- Message ids come from message content, never from the export's line order.

**Working with an AI coding assistant in VS Code**

- Give it this file and ask for one phase at a time.
- Write the interfaces yourself (`LLMClient`, `extract()` signature, the schemas); let the assistant fill in implementations and tests.
- Ask it to explain anything you don't understand before accepting it.

**Reading (search for current versions)**

- Anthropic, "Building effective agents"
- Ollama docs: structured outputs and tool calling
- Hamel Husain's writing on LLM evals
- After Phase 5, read the source of a small framework (smolagents or PydanticAI) and compare it with yours

---

## 6. Parked: business research agent

Still a good second project on the same core: earnings call transcripts into a table of management's forward-looking claims, later matched against results. The core (`llm`, `structured`, `trace`, `evals`, `tools`, `agent`) carries over unchanged; only the parser, schemas and tools are new.

---

## 7. Progress checklist

- [ ] Phase 0: Setup and data
- [x] Phase 1: LLM client + tracing
- [ ] Phase 2: WhatsApp parser + storage
- [ ] Phase 3: Extraction + evals
- [ ] Phase 4: Attendance end to end, shown to brother
- [ ] Phase 5: Tools + agent loop
- [ ] Phase 6: Materials received
- [ ] Phase 7: Voice notes and daily diary
- [ ] Phase 8: Replay and cascade
