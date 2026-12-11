"""The Checkpointer over remote-style storage: handoffs, interrupted uploads, outages."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch
from torch import nn

from k2m.ckpt.manager import Checkpointer
from k2m.ckpt.manifest import MANIFEST_NAME, STATE_NAME
from k2m.errors import StorageError
from k2m.storage.memory import MemoryStorage
from k2m.storage.modal_volume import ModalVolumeStorage
from tests.fake_modal import FakeVolume


def model_and_optimizer(seed: int = 0) -> tuple[nn.Module, torch.optim.Optimizer]:
    """A small model and its optimizer."""
    torch.manual_seed(seed)
    model = nn.Linear(4, 2)
    return model, torch.optim.Adam(model.parameters(), lr=0.1)


def take_steps(model: nn.Module, optimizer: torch.optim.Optimizer, steps: int) -> None:
    """Change the weights so checkpoints differ."""
    for _ in range(steps):
        loss = model(torch.randn(3, 4)).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def test_handoff_between_machines_through_a_modal_volume(tmp_path: Path) -> None:
    volume = FakeVolume()  # the shared Volume both "machines" reach over the network

    # "Kaggle": trains and saves into the Volume.
    model, optimizer = model_and_optimizer()
    kaggle = Checkpointer(
        ModalVolumeStorage(volume, root="k2m"),
        prefix="mnist-demo",
        platform="kaggle",
        scratch=tmp_path / "kaggle-scratch",
    )
    kaggle.resume_or_start(model=model, optimizer=optimizer)
    take_steps(model, optimizer, 5)
    kaggle.save(step=5, metrics={"loss": 0.3})
    assert sorted(volume.files) == [
        "k2m/mnist-demo/step-0000000005/manifest.json",
        "k2m/mnist-demo/step-0000000005/state.pt",
    ]

    # "Modal": a different machine with its own scratch folder resumes from it.
    model2, optimizer2 = model_and_optimizer(seed=1)
    modal = Checkpointer(
        ModalVolumeStorage(volume, root="k2m"),
        prefix="mnist-demo",
        platform="modal",
        scratch=tmp_path / "modal-scratch",
    )
    info = modal.resume_or_start(model=model2, optimizer=optimizer2)
    assert info.resumed
    assert info.checkpoint == "mnist-demo/step-0000000005"
    for a, b in zip(model.parameters(), model2.parameters(), strict=True):
        assert torch.equal(a, b)
    latest = modal.latest()
    assert latest is not None
    assert latest[0].platform == "kaggle"


def test_runs_under_different_prefixes_do_not_see_each_other() -> None:
    storage = MemoryStorage()
    model, optimizer = model_and_optimizer()
    first = Checkpointer(storage, prefix="run-a")
    first.resume_or_start(model=model, optimizer=optimizer)
    first.save(step=3)
    assert Checkpointer(storage, prefix="run-b").latest() is None
    assert Checkpointer(storage, prefix="run-a").latest() is not None


def test_upload_interrupted_before_the_manifest_falls_back(tmp_path: Path) -> None:
    storage = MemoryStorage()
    model, optimizer = model_and_optimizer()
    ckpt = Checkpointer(storage, prefix="run", keep_last=5)
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    ckpt.save(step=3)

    original_put = storage.put_file

    def network_dies_before_the_manifest(local: Path, key: str) -> None:
        if key.endswith(MANIFEST_NAME):
            raise StorageError("connection lost")
        original_put(local, key)

    storage.put_file = network_dies_before_the_manifest  # type: ignore[method-assign]
    with pytest.raises(StorageError, match="connection lost"):
        ckpt.save(step=6)
    assert storage.exists(f"run/step-0000000006/{STATE_NAME}")  # state got there...
    assert not storage.exists(f"run/step-0000000006/{MANIFEST_NAME}")  # ...the manifest did not

    model2, optimizer2 = model_and_optimizer(seed=1)
    info = Checkpointer(storage, prefix="run").resume_or_start(model=model2, optimizer=optimizer2)
    assert info.step == 3  # the half-uploaded checkpoint is ignored


def test_leftover_from_an_interrupted_upload_is_pruned_later() -> None:
    storage = MemoryStorage()
    storage.files["run/step-0000000002/state.pt"] = b"partial upload"
    model, optimizer = model_and_optimizer()
    ckpt = Checkpointer(storage, prefix="run")
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    ckpt.save(step=3)
    assert not any(key.startswith("run/step-0000000002") for key in storage.files)


def test_unreadable_manifest_is_ignored_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    storage = MemoryStorage()
    model, optimizer = model_and_optimizer()
    ckpt = Checkpointer(storage, prefix="run", keep_last=5)
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    ckpt.save(step=3)
    ckpt.save(step=6)
    storage.files[f"run/step-0000000006/{MANIFEST_NAME}"] = b"{ broken json"

    with caplog.at_level(logging.WARNING, logger="k2m.ckpt.manager"):
        latest = Checkpointer(storage, prefix="run").latest()
    assert latest is not None
    assert latest[0].step == 3
    assert "ignoring checkpoint run/step-0000000006" in caplog.text


def test_every_save_commits_the_storage() -> None:
    storage = MemoryStorage()
    model, optimizer = model_and_optimizer()
    ckpt = Checkpointer(storage, keep_last=1)
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    ckpt.save(step=1)
    assert storage.commits == 1
    ckpt.save(step=2)  # also prunes step 1, which commits again
    assert storage.commits == 3


def test_scratch_folder_is_emptied_after_saving_and_resuming(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    storage = MemoryStorage()
    model, optimizer = model_and_optimizer()
    ckpt = Checkpointer(storage, scratch=scratch)
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    ckpt.save(step=1)
    Checkpointer(storage, scratch=scratch).resume_or_start(model=model, optimizer=optimizer)
    assert not list(scratch.rglob(STATE_NAME))  # big files never linger on local disk


def test_files_outside_checkpoint_folders_are_ignored() -> None:
    storage = MemoryStorage()
    storage.files["run/notes.txt"] = b"hello"
    storage.files["run/step-0000000001/nested/deeper.pt"] = b"?"
    model, optimizer = model_and_optimizer()
    ckpt = Checkpointer(storage, prefix="run")
    assert ckpt.latest() is None
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    ckpt.save(step=2)
    assert storage.exists("run/notes.txt")
