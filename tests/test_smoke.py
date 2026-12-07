import importlib

from typer.testing import CliRunner

from sitediary.cli import app


def test_package_imports():
    for name in ["sitediary.core.llm", "sitediary.whatsapp", "sitediary.store"]:
        importlib.import_module(name)


def test_cli_version():
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == "0.1.0"
