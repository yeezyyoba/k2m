"""Tests specific to the Hugging Face Hub backend, using the fake API."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from k2m.errors import StorageError
from k2m.storage import hf_hub
from k2m.storage.hf_hub import HfHubStorage
from tests.fake_hf import FakeHfApi

REPO = "yeezyyoba/k2m-checkpoints"


def make(root: str = "run") -> tuple[HfHubStorage, FakeHfApi, list[float]]:
    """A backend over a fresh fake Hub with one repository."""
    api = FakeHfApi()
    api.create_repo(REPO, private=True, exist_ok=True, repo_type="model")
    waits: list[float] = []
    return HfHubStorage(api, REPO, root=root, sleep=waits.append), api, waits


@pytest.fixture
def blob(tmp_path: Path) -> Path:
    """A small file to upload."""
    path = tmp_path / "blob"
    path.write_bytes(b"weights")
    return path


def test_files_go_under_the_root_folder(blob: Path) -> None:
    storage, api, _ = make(root="mnist-demo")
    storage.put_file(blob, "step-1/state.pt")
    assert list(api.repos[REPO]) == ["mnist-demo/step-1/state.pt"]
    assert storage.list() == ["step-1/state.pt"]


@pytest.mark.parametrize("root", ["", "run"])
def test_the_hubs_own_gitattributes_is_never_listed(root: str) -> None:
    storage, _, _ = make(root=root)
    assert storage.list() == []


def test_each_upload_and_delete_is_one_commit(blob: Path) -> None:
    storage, api, _ = make()
    storage.put_file(blob, "a")
    storage.delete("a")
    assert api.commits == 2


def test_server_errors_are_retried(blob: Path) -> None:
    storage, api, waits = make()
    api.fail_next = 2
    storage.put_file(blob, "a")
    assert storage.exists("a")
    assert len(waits) == 2


def test_missing_files_are_not_retried(tmp_path: Path) -> None:
    storage, _, waits = make()
    with pytest.raises(StorageError, match="no file stored at nope"):
        storage.get_file("nope", tmp_path / "out")
    assert waits == []
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".k2m-hf-")]


def test_uploading_a_missing_local_file_is_a_clear_error(tmp_path: Path) -> None:
    storage, _, _ = make()
    with pytest.raises(StorageError, match="is not a file"):
        storage.put_file(tmp_path / "missing", "a")


def test_from_repo_creates_a_private_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeHfApi()
    fake_module = SimpleNamespace(HfApi=lambda token=None: api)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_module)
    storage = HfHubStorage.from_repo(REPO, root="run")
    assert api.private[REPO] is True
    assert storage.repo_id == REPO


def test_from_repo_without_the_package_explains_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(StorageError) as info:
        HfHubStorage.from_repo(REPO)
    assert info.value.hint == 'install it with: pip install "k2m[hf]"'


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (OSError("reset"), True),
        (type("ConnectError", (Exception,), {})("x"), True),
        (type("ReadTimeout", (Exception,), {})("x"), True),
        (
            type("HfHubHTTPError", (Exception,), {"response": SimpleNamespace(status_code=429)})(),
            True,
        ),
        (
            type("HfHubHTTPError", (Exception,), {"response": SimpleNamespace(status_code=403)})(),
            False,
        ),
        (ValueError("bug"), False),
    ],
)
def test_temporary_error_detection(exc: BaseException, expected: bool) -> None:
    assert hf_hub._is_temporary(exc) is expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("EntryNotFoundError", True),
        ("RemoteEntryNotFoundError", True),
        ("RepositoryNotFoundError", False),
    ],
)
def test_not_found_detection(name: str, expected: bool) -> None:
    assert hf_hub._is_not_found(type(name, (Exception,), {})()) is expected


def test_a_refused_token_is_explained(blob: Path) -> None:
    class RefusedError(Exception):
        """What the Hub raises for a bad token."""

        response = SimpleNamespace(status_code=401)

    class Refusing:
        """An API that accepts nothing."""

        def upload_file(self, **kwargs: object) -> None:
            """Refuse."""
            raise RefusedError("Unauthorized")

    with pytest.raises(StorageError) as info:
        HfHubStorage(Refusing(), "me/repo").put_file(blob, "a.pt")
    assert "HF_TOKEN" in (info.value.hint or "")
