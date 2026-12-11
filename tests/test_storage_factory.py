"""Tests for k2m.storage.factory.make_storage."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from k2m.config.models import StorageConfig
from k2m.storage import factory
from k2m.storage.factory import MODAL_MOUNT_ENV, make_storage
from k2m.storage.hf_hub import HfHubStorage
from k2m.storage.local import LocalStorage
from k2m.storage.modal_volume import ModalVolumeStorage
from tests.fake_modal import FakeVolume


def test_local_backend(tmp_path: Path) -> None:
    storage = make_storage(StorageConfig(backend="local", path=tmp_path / "ckpts"))
    assert isinstance(storage, LocalStorage)
    assert storage.root == tmp_path / "ckpts"


def test_modal_volume_outside_modal_uses_the_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    looked_up: list[str] = []

    def from_name(name: str) -> ModalVolumeStorage:
        looked_up.append(name)
        return ModalVolumeStorage(FakeVolume())

    monkeypatch.setattr(ModalVolumeStorage, "from_name", staticmethod(from_name))
    storage = make_storage(StorageConfig(volume="k2m-ckpts"), environ={})
    assert isinstance(storage, ModalVolumeStorage)
    assert looked_up == ["k2m-ckpts"]


def test_modal_volume_inside_modal_uses_the_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commits: list[str] = []
    fake_volume = SimpleNamespace(commit=lambda: commits.append("committed"))
    fake_modal = SimpleNamespace(Volume=SimpleNamespace(from_name=lambda name: fake_volume))
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    storage = make_storage(
        StorageConfig(volume="k2m-ckpts"), environ={MODAL_MOUNT_ENV: str(tmp_path)}
    )
    assert isinstance(storage, LocalStorage)
    assert storage.root == tmp_path
    storage.commit()
    assert commits == ["committed"]  # writes become visible to other machines


def test_hf_hub_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []

    def from_repo(repo_id: str) -> HfHubStorage:
        opened.append(repo_id)
        return HfHubStorage(object(), repo_id)

    monkeypatch.setattr(HfHubStorage, "from_repo", staticmethod(from_repo))
    storage = make_storage(StorageConfig(backend="hf_hub", repo_id="me/ckpts"))
    assert isinstance(storage, HfHubStorage)
    assert opened == ["me/ckpts"]


def test_mount_variable_name_is_stable() -> None:
    # The Modal runner (Phase 7) sets this variable; renaming it would break handoffs.
    assert factory.MODAL_MOUNT_ENV == "K2M_MODAL_VOLUME_MOUNT"
