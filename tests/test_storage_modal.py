"""Tests specific to the Modal Volume backend, using the fake Volume."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from k2m.errors import StorageError
from k2m.storage import modal_volume
from k2m.storage.modal_volume import ModalVolumeStorage
from tests.fake_modal import FakeVolume


def make(root: str = "run") -> tuple[ModalVolumeStorage, FakeVolume, list[float]]:
    """A backend over a fresh fake Volume, recording retry waits instead of sleeping."""
    volume = FakeVolume()
    waits: list[float] = []
    return ModalVolumeStorage(volume, root=root, sleep=waits.append), volume, waits


@pytest.fixture
def blob(tmp_path: Path) -> Path:
    """A small file to upload."""
    path = tmp_path / "blob"
    path.write_bytes(b"0123456789")
    return path


def test_keys_live_under_the_root_folder(blob: Path) -> None:
    storage, volume, _ = make(root="mnist-demo")
    storage.put_file(blob, "step-1/state.pt")
    assert list(volume.files) == ["mnist-demo/step-1/state.pt"]
    assert storage.list() == ["step-1/state.pt"]


def test_without_a_root_keys_are_volume_paths(blob: Path) -> None:
    storage, volume, _ = make(root="")
    storage.put_file(blob, "a/b.pt")
    assert list(volume.files) == ["a/b.pt"]
    assert storage.exists("a/b.pt")


def test_temporary_failures_are_retried(blob: Path) -> None:
    storage, volume, waits = make()
    volume.fail_next = 2
    storage.put_file(blob, "k")
    assert storage.exists("k")
    assert len(waits) == 2


def test_persistent_failures_become_storage_errors(blob: Path) -> None:
    storage, volume, waits = make()
    volume.fail_next = 10
    with pytest.raises(StorageError, match="upload k failed"):
        storage.put_file(blob, "k")
    assert len(waits) == 3  # 4 attempts, 3 waits


def test_interrupted_download_leaves_no_partial_file(blob: Path, tmp_path: Path) -> None:
    storage, volume, _ = make()
    storage.put_file(blob, "k")
    out = tmp_path / "out.pt"

    def broken_read(path: str):  # type: ignore[no-untyped-def]
        yield b"part"
        raise RuntimeError("stream cut")

    volume.read_file = broken_read  # type: ignore[method-assign]
    with pytest.raises(StorageError, match="download k failed"):
        storage.get_file("k", out)
    assert not out.exists()
    assert not [p for p in tmp_path.iterdir() if ".tmp-" in p.name]


def test_uploading_a_missing_local_file_is_a_clear_error(tmp_path: Path) -> None:
    storage, _, _ = make()
    with pytest.raises(StorageError, match="is not a file"):
        storage.put_file(tmp_path / "missing", "k")


def test_exists_is_false_for_folders_and_missing_parents(blob: Path) -> None:
    storage, _, _ = make()
    storage.put_file(blob, "a/b/c.pt")
    assert not storage.exists("a/b")  # a folder, not a file
    assert not storage.exists("x/y.pt")  # parent does not exist


def test_errors_other_than_not_found_propagate_from_exists(blob: Path) -> None:
    storage, volume, _ = make()
    for call in (lambda: storage.exists("k"), storage.list, lambda: storage.delete("k")):
        volume.fail_next = 10  # more failures than retries, for each call
        with pytest.raises(StorageError):
            call()


def test_commit_is_a_no_op() -> None:
    storage, volume, _ = make()
    storage.commit()
    assert volume.calls == 0


def test_from_name_without_modal_installed_explains_the_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "modal", None)
    with pytest.raises(StorageError) as info:
        ModalVolumeStorage.from_name("vol")
    assert info.value.hint == 'install it with: pip install "k2m[modal]"'


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (OSError("connection reset"), True),
        (type("ConnectionError", (Exception,), {})("x"), True),
        (type("InternalError", (Exception,), {})("x"), True),
        (FileNotFoundError("gone"), False),  # an OSError, but not temporary
        (ValueError("bug"), False),
    ],
)
def test_temporary_error_detection(exc: BaseException, expected: bool) -> None:
    assert modal_volume._is_temporary(exc) is expected


def test_a_missing_file_is_not_retried(tmp_path: Path) -> None:
    storage, volume, waits = make()
    with pytest.raises(StorageError, match="no file stored at nope"):
        storage.get_file("nope", tmp_path / "out")
    assert waits == []  # FileNotFoundError is an OSError, but must not be retried
    assert volume.calls == 1


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (FileNotFoundError("gone"), True),
        (type("NotFoundError", (Exception,), {})("x"), True),
        (type("InvalidError", (Exception,), {})("No such file or directory."), True),
        (type("InvalidError", (Exception,), {})("Read-only Volume"), False),
        (OSError("connection reset"), False),
    ],
)
def test_not_found_detection(exc: BaseException, expected: bool) -> None:
    assert modal_volume._is_not_found(exc) is expected


def test_signing_in_is_suggested() -> None:
    class AuthError(Exception):
        """Same name as Modal's."""

    class SignedOut:
        """A Volume nobody may read."""

        def listdir(self, path: str, recursive: bool = False) -> None:
            """Refuse."""
            raise AuthError("Token missing")

    with pytest.raises(StorageError) as info:
        ModalVolumeStorage(SignedOut()).list("demo")
    assert "modal setup" in (info.value.hint or "")
