# sitediary

Turns construction-site WhatsApp messages into structured records, on a small
from-scratch agent harness running local models. See `PLAN.md`.

## Setup

```bash
brew install uv ollama
brew services start ollama
ollama pull qwen3.5:9b     # small model
ollama pull gemma4:12b     # medium model
uv sync
uv run pytest
```

## Data

Put WhatsApp exports (exported **with media**) under `data/`, one folder per
export, e.g. `data/baner-2026-10/`. `data/`, `traces/` and `*.db` are
git-ignored: they contain real names, numbers and photos.
