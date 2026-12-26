"""Tests for k2m.ckpt.manager.Checkpointer, including a simulated crash and resume."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from k2m.ckpt.catalog import folder_name, parse_step
from k2m.ckpt.manager import Checkpointer, check_loader
from k2m.ckpt.manifest import MANIFEST_NAME, STATE_NAME, read_manifest
from k2m.ckpt.sampler import ResumableSampler
from k2m.errors import CheckpointError

BATCH = 4
DATA = TensorDataset(torch.randn(32, 6, generator=torch.Generator().manual_seed(0)))


Run = tuple[
    nn.Module, torch.optim.Optimizer, ResumableSampler, DataLoader[tuple[torch.Tensor, ...]]
]


def build(seed: int = 0) -> Run:
    """Fresh model, optimizer, sampler and loader, as a new process would create them."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(6, 8), nn.Dropout(0.2), nn.Linear(8, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    sampler = ResumableSampler(len(DATA), seed=11)
    # Its own generator keeps the loader off the global RNG (see check_loader).
    loader = DataLoader(DATA, batch_size=BATCH, sampler=sampler, generator=torch.Generator())
    return model, optimizer, sampler, loader


def run(
    directory: Path, *, epochs: int, crash_after: int | None = None, seed: int = 0
) -> dict[int, float]:
    """A complete training script using the Checkpointer; returns {step: loss}.

    With ``crash_after``, the "process dies" right after that step, before any
    further save, like a run killed between checkpoints.
    """
    model, optimizer, sampler, loader = build(seed)
    ckpt = Checkpointer(directory, every_steps=3, keep_last=2)
    info = ckpt.resume_or_start(model=model, optimizer=optimizer, sampler=sampler, loader=loader)

    losses: dict[int, float] = {}
    step = info.step
    for epoch in range(info.epoch, epochs):
        sampler.set_epoch(epoch)
        consumed = info.samples_in_epoch if epoch == info.epoch else 0
        for (x,) in loader:
            loss = model(x).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            consumed += len(x)
            losses[step] = loss.item()
            if ckpt.should_save(step):
                ckpt.save(
                    step=step, epoch=epoch, samples_in_epoch=consumed, metrics={"loss": loss.item()}
                )
            if crash_after is not None and step == crash_after:
                return losses
    return losses


def test_crash_and_resume_reproduces_the_uninterrupted_run(tmp_path: Path) -> None:
    uninterrupted = run(tmp_path / "a", epochs=3)

    before_crash = run(tmp_path / "b", epochs=3, crash_after=13)  # last save was at step 12
    after_resume = run(tmp_path / "b", epochs=3, seed=999)  # new process, other seed

    assert min(after_resume) == 13  # resumed from the step-12 checkpoint
    assert after_resume == {s: uninterrupted[s] for s in after_resume}  # exact match
    assert {**before_crash, **after_resume} == uninterrupted


def test_fresh_start_when_there_is_nothing_to_resume(tmp_path: Path) -> None:
    model, optimizer, _, _ = build()
    info = Checkpointer(tmp_path).resume_or_start(model=model, optimizer=optimizer)
    assert not info.resumed
    assert (info.step, info.epoch, info.checkpoint) == (0, 0, None)


def test_save_writes_state_and_manifest(tmp_path: Path) -> None:
    model, optimizer, _, _ = build()
    ckpt = Checkpointer(tmp_path)
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    key = ckpt.save(step=500, epoch=1, samples_in_epoch=64, metrics={"loss": 0.4})

    assert key == "step-0000000500"
    folder = tmp_path / key  # a path is stored in a LocalStorage with the same layout
    assert (folder / STATE_NAME).is_file()
    manifest = read_manifest(folder)
    assert (manifest.step, manifest.epoch, manifest.samples_in_epoch) == (500, 1, 64)
    assert manifest.metrics == {"loss": 0.4}


def test_resume_returns_metrics_extra_and_position(tmp_path: Path) -> None:
    model, optimizer, _, _ = build()
    ckpt = Checkpointer(tmp_path)
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    ckpt.save(step=9, epoch=2, samples_in_epoch=12, metrics={"loss": 0.1}, extra={"best": 0.05})

    model2, optimizer2, sampler2, _ = build(seed=4)
    info = Checkpointer(tmp_path).resume_or_start(
        model=model2, optimizer=optimizer2, sampler=sampler2
    )
    assert info.resumed
    assert (info.step, info.epoch, info.samples_in_epoch) == (9, 2, 12)
    assert info.metrics == {"loss": 0.1}
    assert info.extra == {"best": 0.05}
    assert (sampler2.epoch, len(sampler2)) == (2, len(DATA) - 12)


def test_damaged_latest_checkpoint_falls_back_to_the_previous_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model, optimizer, _, _ = build()
    ckpt = Checkpointer(tmp_path, keep_last=5)
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    ckpt.save(step=3)
    newest = ckpt.save(step=6)
    state = tmp_path / newest / STATE_NAME
    data = bytearray(state.read_bytes())
    data[len(data) // 2] ^= 0xFF  # flip one byte: same size, wrong checksum
    state.write_bytes(bytes(data))

    with caplog.at_level(logging.WARNING, logger="k2m.ckpt.manager"):
        info = Checkpointer(tmp_path).resume_or_start(model=model, optimizer=optimizer)
    assert info.step == 3
    assert "skipping checkpoint step-0000000006" in caplog.text
    assert "corrupted" in caplog.text


def test_incomplete_checkpoint_is_ignored(tmp_path: Path) -> None:
    model, optimizer, _, _ = build()
    ckpt = Checkpointer(tmp_path, keep_last=5)
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    ckpt.save(step=3)
    unfinished = ckpt.save(step=6)
    (tmp_path / unfinished / MANIFEST_NAME).unlink()  # as if the process died before the manifest

    latest = Checkpointer(tmp_path).latest()
    assert latest is not None
    assert latest[0].step == 3


def test_checkpoint_without_its_state_file_is_not_complete(tmp_path: Path) -> None:
    model, optimizer, _, _ = build()
    ckpt = Checkpointer(tmp_path, keep_last=5)
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    ckpt.save(step=3)
    key = ckpt.save(step=6)
    (tmp_path / key / STATE_NAME).unlink()  # manifest present, state file missing
    assert [m.step for m, _ in Checkpointer(tmp_path).complete_checkpoints()] == [3]


def test_keeps_only_the_newest_checkpoints_and_removes_leftovers(tmp_path: Path) -> None:
    leftover = tmp_path / folder_name(1)  # an interrupted save: state but no manifest
    leftover.mkdir()
    (leftover / STATE_NAME).write_bytes(b"partial")
    (tmp_path / "notes").mkdir()  # unrelated folders are left alone
    model, optimizer, _, _ = build()
    ckpt = Checkpointer(tmp_path, keep_last=2)
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    for step in (3, 6, 9, 12):
        ckpt.save(step=step)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "notes",
        "step-0000000009",
        "step-0000000012",
    ]


def test_resaving_the_same_step_replaces_it(tmp_path: Path) -> None:
    model, optimizer, _, _ = build()
    ckpt = Checkpointer(tmp_path)
    ckpt.resume_or_start(model=model, optimizer=optimizer)
    ckpt.save(step=5, metrics={"loss": 1.0})
    ckpt.save(step=5, metrics={"loss": 0.5})
    assert read_manifest(tmp_path / folder_name(5)).metrics == {"loss": 0.5}


def test_save_before_resume_or_start_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="before resume_or_start") as info:
        Checkpointer(tmp_path).save(step=1)
    assert info.value.hint is not None


def test_should_save_schedule(tmp_path: Path) -> None:
    ckpt = Checkpointer(tmp_path, every_steps=500)
    assert [s for s in (0, 1, 499, 500, 1000, 1001) if ckpt.should_save(s)] == [500, 1000]


def test_invalid_settings(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="every_steps"):
        Checkpointer(tmp_path, every_steps=0)
    with pytest.raises(ValueError, match="keep_last"):
        Checkpointer(tmp_path, keep_last=0)


def test_loader_without_its_own_generator_triggers_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model, optimizer, sampler, _ = build()
    plain = DataLoader(DATA, batch_size=BATCH, sampler=sampler)
    with caplog.at_level(logging.WARNING, logger="k2m.ckpt.manager"):
        Checkpointer(tmp_path).resume_or_start(model=model, optimizer=optimizer, loader=plain)
    assert "generator=torch.Generator()" in caplog.text


def test_check_loader_accepts_a_loader_with_its_own_generator() -> None:
    *_, loader = build()
    assert check_loader(loader)


def test_folder_names_round_trip() -> None:
    assert folder_name(1500) == "step-0000001500"
    assert parse_step("step-0000001500") == 1500
    assert parse_step("step-abc") is None
    assert parse_step("notes") is None
