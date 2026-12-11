"""Tests for k2m.runtime.marker."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from k2m.errors import CheckpointError
from k2m.exitcodes import ExitCode
from k2m.runtime.marker import (
    MARKER_NAME,
    RunMarker,
    clear_marker,
    marker_key,
    read_marker,
    write_marker,
)
from k2m.storage.memory import MemoryStorage


def test_written_marker_reads_back_from_storage() -> None:
    storage = MemoryStorage()
    marker = RunMarker(exit_code=75, reason="budget_reached", step=1500, platform="kaggle")
    assert write_marker(marker, storage=storage, prefix="run") == []
    assert read_marker(storage, "run") == marker
    assert storage.commits == 1


def test_marker_is_also_written_to_a_local_folder(tmp_path: Path) -> None:
    marker = RunMarker(exit_code=0, reason="finished", step=10)
    write_marker(marker, local_dir=tmp_path / "working")
    data = json.loads((tmp_path / "working" / MARKER_NAME).read_text(encoding="utf-8"))
    assert data["exit_code"] == 0
    assert data["reason"] == "finished"


def test_missing_marker_reads_as_none() -> None:
    assert read_marker(MemoryStorage(), "run") is None


def test_broken_marker_is_an_error() -> None:
    storage = MemoryStorage()
    storage.files[marker_key("run")] = b"not json"
    with pytest.raises(CheckpointError, match="cannot read run marker"):
        read_marker(storage, "run")


def test_write_failures_are_returned_not_raised(tmp_path: Path) -> None:
    storage = MemoryStorage()
    storage.fail_next = 1
    blocker = tmp_path / "file"
    blocker.write_text("x")  # a file where the folder should be
    failures = write_marker(
        RunMarker(exit_code=1, reason="error"), storage=storage, local_dir=blocker / "sub"
    )
    assert len(failures) == 2
    assert failures[0].startswith("local")
    assert failures[1].startswith("storage")


def test_clear_marker() -> None:
    storage = MemoryStorage()
    write_marker(RunMarker(exit_code=75, reason="budget_reached"), storage=storage, prefix="run")
    clear_marker(storage, "run")
    assert read_marker(storage, "run") is None


@pytest.mark.parametrize(
    ("code", "resume", "finished"),
    [
        (ExitCode.SUCCESS, False, True),
        (ExitCode.USER_ERROR, False, False),
        (ExitCode.K2M_ERROR, False, False),
        (ExitCode.BUDGET_REACHED, True, False),
        (ExitCode.INTERRUPTED, True, False),
        (137, False, False),  # not a k2m exit code (e.g. killed by the system)
    ],
)
def test_what_the_controller_should_do(code: int, resume: bool, finished: bool) -> None:
    marker = RunMarker(exit_code=int(code), reason="x")
    assert marker.should_resume is resume
    assert marker.finished is finished


def test_marker_key_without_prefix() -> None:
    assert marker_key("") == MARKER_NAME
    assert marker_key("mnist-demo") == "mnist-demo/k2m_exit.json"
