"""Tests for `k2m validate`."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from k2m.cli.app import app
from k2m.exitcodes import ExitCode

runner = CliRunner()

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "k2m.example.yaml"


def test_valid_config_prints_summary() -> None:
    result = runner.invoke(app, ["validate", "--config", str(EXAMPLE)])
    assert result.exit_code == 0, result.output
    assert "mnist-demo" in result.stdout
    assert "Modal Volume 'k2m-checkpoints'" in result.stdout
    assert "is valid" in result.stdout


def test_missing_config_exits_with_k2m_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["validate", "-c", str(tmp_path / "missing.yaml")])
    assert result.exit_code == ExitCode.K2M_ERROR
    assert "not found" in result.stderr
    assert "Hint:" in result.stderr


def test_invalid_config_lists_problems_on_stderr(tmp_path: Path) -> None:
    bad = tmp_path / "k2m.yaml"
    bad.write_text("run_name: BAD\nscript: train.py\n", encoding="utf-8")
    result = runner.invoke(app, ["validate", "-c", str(bad)])
    assert result.exit_code == ExitCode.K2M_ERROR
    assert "run_name" in result.stderr
    assert "storage" in result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize(
    ("storage", "expected"),
    [
        ("backend: hf_hub\n  repo_id: yeezyyoba/ckpts", "Hugging Face repo 'yeezyyoba/ckpts'"),
        ("backend: local\n  path: ./ckpts", "local folder"),
    ],
)
def test_summary_describes_each_backend(tmp_path: Path, storage: str, expected: str) -> None:
    cfg = tmp_path / "k2m.yaml"
    cfg.write_text(
        f"run_name: demo\nscript: train.py\nstorage:\n  {storage}\nkaggle:\n  enabled: false\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["validate", "-c", str(cfg)], terminal_width=200)
    assert result.exit_code == 0, result.output
    assert expected in result.stdout
    assert "disabled (start on Modal)" in result.stdout
