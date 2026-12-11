"""Contract tests: every storage backend must pass all of these.

A new backend is added to the ``storage`` fixture's parameters. Remote
backends (Modal Volume, Hugging Face Hub) are added with the ``integration``
marker, so they run only where credentials are available.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from k2m.errors import StorageError
from k2m.storage.base import Storage
from k2m.storage.hf_hub import HfHubStorage
from k2m.storage.local import LocalStorage
from k2m.storage.memory import MemoryStorage
from k2m.storage.modal_volume import ModalVolumeStorage
from tests.fake_hf import FakeHfApi
from tests.fake_modal import FakeVolume

#: Set this to the name of a Modal Volume to run the contract against real Modal:
#:     K2M_TEST_MODAL_VOLUME=k2m-test pytest -m integration
REAL_MODAL_VOLUME = os.environ.get("K2M_TEST_MODAL_VOLUME")

#: Set this to a Hugging Face repository you own ("owner/name") to run the
#: contract against the real Hub (it is created private if missing):
#:     K2M_TEST_HF_REPO=yourname/k2m-test pytest -m integration
REAL_HF_REPO = os.environ.get("K2M_TEST_HF_REPO")


@pytest.fixture(
    params=[
        "local",
        "memory",
        "modal-fake",
        "hf-fake",
        pytest.param("modal-real", marks=pytest.mark.integration),
        pytest.param("hf-real", marks=pytest.mark.integration),
    ]
)
def storage(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Storage]:
    """Each backend under test, freshly created and empty."""
    if request.param == "local":
        yield LocalStorage(tmp_path / "store")
    elif request.param == "memory":
        yield MemoryStorage()
    elif request.param == "modal-fake":
        yield ModalVolumeStorage(FakeVolume(), root="k2m-test", sleep=lambda _: None)
    elif request.param == "hf-fake":
        api = FakeHfApi()
        api.create_repo("me/test", private=True, exist_ok=True, repo_type="model")
        yield HfHubStorage(api, "me/test", root="k2m-test", sleep=lambda _: None)
    elif request.param == "hf-real":
        if not REAL_HF_REPO:
            pytest.skip("set K2M_TEST_HF_REPO to run against the real Hugging Face Hub")
        hub = HfHubStorage.from_repo(REAL_HF_REPO, root=f"contract-{uuid.uuid4().hex}")
        yield hub
        for key in hub.list():
            hub.delete(key)
    else:
        if not REAL_MODAL_VOLUME:
            pytest.skip("set K2M_TEST_MODAL_VOLUME to run against a real Modal Volume")
        # A unique folder per test, removed afterwards, so runs never interfere.
        real = ModalVolumeStorage.from_name(REAL_MODAL_VOLUME, root=f"contract-{uuid.uuid4().hex}")
        yield real
        for key in real.list():
            real.delete(key)


@pytest.fixture
def blob(tmp_path: Path) -> Path:
    """A small local file to upload."""
    path = tmp_path / "blob.bin"
    path.write_bytes(b"checkpoint bytes \x00\x01\x02")
    return path


def test_backend_implements_the_interface(storage: Storage) -> None:
    assert isinstance(storage, Storage)


def test_put_then_get_returns_the_same_bytes(storage: Storage, blob: Path, tmp_path: Path) -> None:
    storage.put_file(blob, "run/step-1/state.pt")
    out = tmp_path / "out" / "state.pt"
    storage.get_file("run/step-1/state.pt", out)
    assert out.read_bytes() == blob.read_bytes()


def test_put_replaces_an_existing_file(storage: Storage, tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    storage.put_file(first, "k")
    storage.put_file(second, "k")
    out = tmp_path / "out"
    storage.get_file("k", out)
    assert out.read_bytes() == b"second"


def test_exists(storage: Storage, blob: Path) -> None:
    assert not storage.exists("run/a.pt")
    storage.put_file(blob, "run/a.pt")
    assert storage.exists("run/a.pt")


def test_getting_a_missing_key_raises(storage: Storage, tmp_path: Path) -> None:
    with pytest.raises(StorageError, match="no file stored"):
        storage.get_file("nope", tmp_path / "out")


def test_list_is_sorted_and_respects_folder_prefixes(storage: Storage, blob: Path) -> None:
    for key in ("run/b.pt", "run/a.pt", "runner/c.pt", "other/d.pt"):
        storage.put_file(blob, key)
    assert storage.list("run") == ["run/a.pt", "run/b.pt"]  # not runner/
    assert storage.list("") == ["other/d.pt", "run/a.pt", "run/b.pt", "runner/c.pt"]
    assert storage.list("missing") == []


def test_delete_removes_a_file_and_ignores_missing_keys(storage: Storage, blob: Path) -> None:
    storage.put_file(blob, "run/a.pt")
    storage.delete("run/a.pt")
    storage.delete("run/a.pt")
    assert not storage.exists("run/a.pt")
    assert storage.list("run") == []


def test_commit_can_always_be_called(storage: Storage) -> None:
    storage.commit()


@pytest.mark.parametrize("bad", ["../escape", "/abs/path", "a/../b", "a\\b", ""])
def test_unsafe_keys_are_rejected(storage: Storage, blob: Path, bad: str) -> None:
    with pytest.raises(StorageError):
        storage.put_file(blob, bad)
