"""Tests for k2m.ckpt.io: crash-safe saving and safe loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from k2m.ckpt.io import load_checkpoint, save_checkpoint
from k2m.errors import CheckpointError
from k2m.utils.files import atomic_write_bytes, file_sha256


def leftovers(folder: Path) -> list[str]:
    """Names of temporary files left in a folder."""
    return [p.name for p in folder.iterdir() if ".tmp-" in p.name]


def test_save_then_load_round_trips(tmp_path: Path) -> None:
    state = {"model": {"w": torch.arange(4.0)}, "step": 7}
    info = save_checkpoint(state, tmp_path / "state.pt")
    loaded = load_checkpoint(tmp_path / "state.pt", expected_sha256=info.sha256)
    assert torch.equal(loaded["model"]["w"], torch.arange(4.0))
    assert loaded["step"] == 7


def test_file_info_matches_the_file(tmp_path: Path) -> None:
    path = tmp_path / "state.pt"
    info = save_checkpoint({"x": torch.ones(10)}, path)
    assert info.size_bytes == path.stat().st_size
    assert info.sha256 == file_sha256(path)


def test_creates_parent_folders(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "state.pt"
    save_checkpoint({"x": 1}, path)
    assert path.is_file()


def test_no_temporary_files_are_left_behind(tmp_path: Path) -> None:
    save_checkpoint({"x": 1}, tmp_path / "state.pt")
    assert leftovers(tmp_path) == []


def test_failed_save_keeps_the_previous_file_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state.pt"
    save_checkpoint({"version": "old"}, path)
    before = file_sha256(path)

    def crash_half_way(obj: Any, handle: Any) -> None:
        handle.write(b"partial data")  # some bytes reach the temp file...
        raise RuntimeError("killed mid-save")  # ...then the process "dies"

    monkeypatch.setattr(torch, "save", crash_half_way)
    with pytest.raises(CheckpointError, match="could not save"):
        save_checkpoint({"version": "new"}, path)

    assert file_sha256(path) == before  # the old checkpoint is untouched
    assert leftovers(tmp_path) == []


def test_unserialisable_state_gives_a_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError) as info:
        save_checkpoint({"extra": {"callback": lambda: None}}, tmp_path / "state.pt")
    assert info.value.hint is not None
    assert "extra" in info.value.hint


def test_checksum_mismatch_is_reported_as_corruption(tmp_path: Path) -> None:
    path = tmp_path / "state.pt"
    save_checkpoint({"x": 1}, path)
    with pytest.raises(CheckpointError, match="corrupted"):
        load_checkpoint(path, expected_sha256="0" * 64)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "nope.pt")


def test_unsafe_objects_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "state.pt"
    torch.save({"path": Path("/etc")}, path)  # arbitrary objects need full unpickling
    with pytest.raises(CheckpointError, match="not safe to load"):
        load_checkpoint(path)


def test_garbage_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "state.pt"
    path.write_bytes(b"definitely not a checkpoint")
    with pytest.raises(CheckpointError):
        load_checkpoint(path)


def test_non_dict_content_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "state.pt"
    torch.save(torch.zeros(2), path)
    with pytest.raises(CheckpointError, match="does not contain a state dict"):
        load_checkpoint(path)


def test_atomic_write_bytes(tmp_path: Path) -> None:
    path = tmp_path / "note.txt"
    atomic_write_bytes(path, b"first")
    atomic_write_bytes(path, b"second")
    assert path.read_bytes() == b"second"
    assert leftovers(tmp_path) == []
