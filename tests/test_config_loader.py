"""Tests for reading k2m.yaml files with k2m.config.loader."""

from pathlib import Path

import pytest

from k2m.config.loader import load_config
from k2m.errors import ConfigError

VALID = """\
run_name: mnist-demo
script: train.py
requirements: requirements.txt
data:
  local_path: ./data
storage:
  backend: local
  path: ./ckpts
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "k2m.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_valid_file(tmp_path: Path) -> None:
    cfg = load_config(write(tmp_path, VALID))
    assert cfg.run_name == "mnist-demo"


def test_relative_paths_resolve_against_config_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write(tmp_path, VALID)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # running k2m from another folder must not matter

    cfg = load_config(path)
    base = tmp_path.resolve()
    assert cfg.script == base / "train.py"
    assert cfg.requirements == base / "requirements.txt"
    assert cfg.data.local_path == base / "data"
    assert cfg.storage.path == base / "ckpts"


def test_absolute_paths_are_kept(tmp_path: Path) -> None:
    script = tmp_path / "abs" / "train.py"
    cfg = load_config(write(tmp_path, VALID.replace("script: train.py", f"script: {script}")))
    assert cfg.script == script


def test_missing_file_raises_with_hint(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found") as info:
        load_config(tmp_path / "nope.yaml")
    assert info.value.hint is not None


def test_invalid_yaml_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(write(tmp_path, "run_name: [unclosed"))


@pytest.mark.parametrize("text", ["", "- a\n- list\n", "just a string\n"])
def test_top_level_must_be_mapping(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError, match="mapping"):
        load_config(write(tmp_path, text))


def test_validation_errors_are_listed_by_field(tmp_path: Path) -> None:
    text = "run_name: BAD NAME\nscript: train.ipynb\n"
    with pytest.raises(ConfigError) as info:
        load_config(write(tmp_path, text))
    message = info.value.message
    assert "3 problem(s)" in message
    assert "  - run_name:" in message
    assert "  - script:" in message
    assert "  - storage:" in message


def test_messages_drop_pydantic_value_error_prefix(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as info:
        load_config(write(tmp_path, "run_name: BAD\nscript: train.py\nstorage: {volume: v}\n"))
    assert "Value error" not in info.value.message
    assert "  - run_name: use 1-50 lowercase letters" in info.value.message
