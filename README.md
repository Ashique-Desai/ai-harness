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
git-ignored: they contain real names, numbers and photos. The exception is
`traces/examples/`, which holds example traces from runs on made-up messages
(see its README).

# Run and stop Ollama locally

Start it again later:
sudo systemctl start ollama

Stop the Ollama server:
sudo systemctl stop ollama

Note:
Stop it from starting at boot: useful on this laptop if you want the memory back when you're not using Ollama.
sudo systemctl disable ollama # undo with: sudo systemctl enable ollama

To confirm everything is freed, run nvidia-smi. No ollama process should be listed, and Memory-Usage should be back near 126 MiB.

## Run a local model - Test

ollama run qwen3.5:4b "who is Sheldon Cooper?"
