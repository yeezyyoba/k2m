"""Tests for the root `k2m` command and `python -m k2m`."""

import subprocess
import sys

from click import unstyle
from typer.testing import CliRunner

import k2m
from k2m.cli.app import app

# Rich forces colour on CI runners (GITHUB_ACTIONS is set), which inserts ANSI
# codes into the text. `unstyle` strips them so assertions see plain text.
runner = CliRunner()


def test_version_flag_prints_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert unstyle(result.stdout).strip() == f"k2m {k2m.__version__}"


def test_short_version_flag() -> None:
    result = runner.invoke(app, ["-V"])
    assert result.exit_code == 0
    assert k2m.__version__ in unstyle(result.stdout)


def test_help_lists_version_option() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "--version" in unstyle(result.stdout)


def test_python_dash_m_runs_the_cli() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "k2m", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert unstyle(result.stdout).strip() == f"k2m {k2m.__version__}"
