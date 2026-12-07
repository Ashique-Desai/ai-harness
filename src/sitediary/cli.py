"""Command-line interface: `uv run sitediary --help`."""

import typer

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Site diary: turn WhatsApp site messages into structured records."""


@app.command()
def version() -> None:
    """Print the installed version."""
    from importlib.metadata import version as pkg_version

    print(pkg_version("sitediary"))


if __name__ == "__main__":
    app()
