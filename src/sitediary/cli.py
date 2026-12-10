"""Command-line interface: `uv run sitediary --help`.

Typer turns each `@app.command()` function into a subcommand. It reads the
function's parameters to build the command line:

- a parameter with no default (like `prompt`) becomes a required positional argument;
- a parameter with a default becomes an option: `num_ctx` -> `--num-ctx`;
- a `bool` option gets an on/off pair: `--think/--no-think`;
- `Annotated[..., typer.Option(help=...)]` adds help text without changing the type.

The docstring becomes the command's help text in `--help`.
"""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from sitediary.core.llm import LLMError, Message, OllamaClient
from sitediary.core.trace import TracingClient

app = typer.Typer(no_args_is_help=True)
console = Console()

DEFAULT_MODEL = "qwen3.5:4b"


@app.callback()
def main() -> None:
    """Site diary: turn WhatsApp site messages into structured records."""


@app.command()
def version() -> None:
    """Print the installed version."""
    from importlib.metadata import version as pkg_version

    print(pkg_version("sitediary"))


@app.command()
def chat(
    prompt: Annotated[str, typer.Argument(help="What to send to the model.")],
    model: Annotated[str, typer.Option(help="Ollama model name.")] = DEFAULT_MODEL,
    system: Annotated[str | None, typer.Option(help="Optional system prompt.")] = None,
    temperature: Annotated[float, typer.Option(help="0 = most deterministic.")] = 0.0,
    num_ctx: Annotated[int, typer.Option(help="Context window in tokens.")] = 8192,
    think: Annotated[
        bool | None,
        typer.Option("--think/--no-think", help="Turn the model's reasoning on/off."),
    ] = None,  # None (neither flag given) = the model's own default
    trace_dir: Annotated[Path, typer.Option(help="Where trace files go.")] = Path("traces"),
) -> None:
    """Send one prompt to a local model, print the reply, and trace the call."""
    llm = TracingClient(
        OllamaClient(model, num_ctx=num_ctx, think=think),
        trace_dir=trace_dir,
    )

    messages = []
    if system:
        messages.append(Message(role="system", content=system))
    messages.append(Message(role="user", content=prompt))

    try:
        resp = llm.chat(messages, temperature=temperature)
    except LLMError as e:
        # The tracer has already written the failed call; show a short message, not
        # a traceback, and exit non-zero so scripts can tell it failed.
        console.print(f"[red]Error:[/red] {e}", highlight=False)
        console.print(f"[dim]trace: {llm.path}[/dim]", highlight=False)
        raise typer.Exit(code=1) from None

    # markup=False: model output may contain [brackets] that rich would otherwise
    # treat as its own style tags.
    if resp.thinking:
        console.print(resp.thinking, style="dim italic", markup=False, highlight=False)
        console.print()
    console.print(resp.text, markup=False, highlight=False)
    console.print(
        f"[dim]{resp.model} · {resp.prompt_tokens} in / {resp.completion_tokens} out"
        f" · {resp.latency_ms / 1000:.1f}s · trace: {llm.path}[/dim]",
        highlight=False,
    )


if __name__ == "__main__":
    app()
