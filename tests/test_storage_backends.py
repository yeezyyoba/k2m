"""Backend-specific tests and key validation (the shared rules are in test_storage_contract)."""

from __future__ import annotations

from pathlib import Path

import pytest

from k2m.errors import StorageError
from k2m.storage.base import under_prefix, validate_key
from k2m.storage.local import LocalStorage
from k2m.storage.memory import MemoryStorage


@pytest.mark.parametrize(
    ("key", "expected"),
    [("a/b", "a/b"), ("a//b/", "a/b"), ("run/step-1/state.pt", "run/step-1/state.pt")],
)
def test_validate_key_normalises(key: str, expected: str) -> None:
    assert validate_key(key) == expected


def test_validate_key_allows_empty_only_when_asked() -> None:
    assert validate_key("", allow_empty=True) == ""
    with pytest.raises(StorageError, match="empty"):
        validate_key("")


def test_under_prefix() -> None:
    assert under_prefix("run/a", "run")
    assert under_prefix("run", "run")
    assert under_prefix("anything", "")
    assert not under_prefix("runner/a", "run")


def test_local_storage_leaves_no_temporary_files(tmp_path: Path) -> None:
    blob = tmp_path / "blob"
    blob.write_bytes(b"x")
    storage = LocalStorage(tmp_path / "store")
    storage.put_file(blob, "run/a.pt")
    names = [p.name for p in (tmp_path / "store").rglob("*")]
    assert not [n for n in names if ".tmp-" in n]


def test_local_storage_removes_empty_folders_after_delete(tmp_path: Path) -> None:
    blob = tmp_path / "blob"
    blob.write_bytes(b"x")
    storage = LocalStorage(tmp_path / "store")
    storage.put_file(blob, "run/step-1/state.pt")
    storage.delete("run/step-1/state.pt")
    assert list((tmp_path / "store").iterdir()) == []


def test_local_storage_runs_the_commit_callback(tmp_path: Path) -> None:
    calls: list[int] = []
    LocalStorage(tmp_path, on_commit=lambda: calls.append(1)).commit()
    assert calls == [1]


def test_local_storage_ignores_temporary_files_when_listing(tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / ".state.pt.tmp-123").write_bytes(b"partial")
    assert LocalStorage(tmp_path).list("run") == []


def test_local_storage_reports_write_failures(tmp_path: Path) -> None:
    with pytest.raises(StorageError, match="could not store"):
        LocalStorage(tmp_path).put_file(tmp_path / "does-not-exist", "a")


def test_memory_storage_can_simulate_failures(tmp_path: Path) -> None:
    blob = tmp_path / "blob"
    blob.write_bytes(b"x")
    storage = MemoryStorage()
    storage.fail_next = 1
    with pytest.raises(OSError, match="simulated"):
        storage.put_file(blob, "a")
    storage.put_file(blob, "a")
    assert storage.exists("a")


def test_memory_storage_counts_commits() -> None:
    storage = MemoryStorage()
    storage.commit()
    storage.commit()
    assert storage.commits == 2
