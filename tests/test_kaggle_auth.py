"""Tests for k2m.kaggle.auth."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from k2m.errors import KaggleError
from k2m.kaggle.auth import check_access, config_dir, find_credentials, find_username
from tests.kaggle_fakes import FakeKaggle


def write(path: Path, text: str, mode: int = 0o600) -> Path:
    """Create a file with the given permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)
    return path


def test_token_in_environment_wins(tmp_path: Path) -> None:
    write(tmp_path / ".kaggle" / "access_token", "x")
    creds = find_credentials({"KAGGLE_API_TOKEN": "t"}, tmp_path)
    assert creds.source == "KAGGLE_API_TOKEN"
    assert creds.path is None


def test_access_token_file(tmp_path: Path) -> None:
    token = write(tmp_path / ".kaggle" / "access_token", "x")
    assert find_credentials({}, tmp_path).path == token


def test_legacy_key_in_environment(tmp_path: Path) -> None:
    env = {"KAGGLE_USERNAME": "me", "KAGGLE_KEY": "k"}
    assert find_credentials(env, tmp_path).source == "KAGGLE_KEY"


def test_legacy_kaggle_json(tmp_path: Path) -> None:
    write(tmp_path / ".kaggle" / "kaggle.json", "{}")
    assert find_credentials({}, tmp_path).source == "kaggle.json"


def test_config_dir_override(tmp_path: Path) -> None:
    custom = tmp_path / "elsewhere"
    write(custom / "access_token", "x")
    env = {"KAGGLE_CONFIG_DIR": str(custom)}
    assert config_dir(env, tmp_path) == custom
    assert find_credentials(env, tmp_path).path == custom / "access_token"


def test_no_credentials(tmp_path: Path) -> None:
    with pytest.raises(KaggleError) as info:
        find_credentials({}, tmp_path)
    assert info.value.kind == "auth"
    assert "access_token" in (info.value.hint or "")


def test_readable_token_file_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    write(tmp_path / ".kaggle" / "access_token", "x", mode=0o644)
    with caplog.at_level(logging.WARNING):
        find_credentials({}, tmp_path)
    assert "chmod 600" in caplog.text


def test_username_sources_in_order(tmp_path: Path) -> None:
    write(tmp_path / ".kaggle" / "kaggle.json", json.dumps({"username": "from-file"}))
    assert find_username("configured", {"KAGGLE_USERNAME": "env"}, tmp_path) == "configured"
    assert find_username(None, {"KAGGLE_USERNAME": "env"}, tmp_path) == "env"
    assert find_username(None, {}, tmp_path) == "from-file"


def test_username_missing(tmp_path: Path) -> None:
    with pytest.raises(KaggleError) as info:
        find_username(None, {}, tmp_path)
    assert "kaggle:\n    username:" in (info.value.hint or "")


def test_username_unreadable_kaggle_json(tmp_path: Path) -> None:
    write(tmp_path / ".kaggle" / "kaggle.json", "{broken")
    with pytest.raises(KaggleError, match="cannot read"):
        find_username(None, {}, tmp_path)


def test_kaggle_json_without_username(tmp_path: Path) -> None:
    write(tmp_path / ".kaggle" / "kaggle.json", json.dumps({"key": "k"}))
    with pytest.raises(KaggleError):
        find_username(None, {}, tmp_path)


def test_check_access_makes_one_call() -> None:
    fake = FakeKaggle().on("datasets", "list", output="ref,title")
    check_access(fake.cli())
    assert len(fake.calls) == 1


def test_check_access_reports_a_bad_token() -> None:
    fake = FakeKaggle().on("datasets", "list", output="401 - Unauthorized", code=1)
    with pytest.raises(KaggleError) as info:
        check_access(fake.cli())
    assert info.value.kind == "auth"
