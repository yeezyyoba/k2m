"""What k2m does when things go wrong at a bad moment.

Empty storage, damaged checkpoints, a changed model, and storage that cannot be
reached at the start, in the middle or at the end of training. The rule they all
check: work that was done is never given up silently.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from torch import nn

from k2m.ckpt.manager import Checkpointer
from k2m.errors import CheckpointError, StorageError
from k2m.exitcodes import ExitCode
from k2m.runtime.guard import TimeGuard
from k2m.runtime.marker import read_marker
from k2m.session import SAVE_OUTAGE_SECONDS, Session
from k2m.storage.memory import MemoryStorage


class Outage(MemoryStorage):
    """Storage that is unreachable while ``down`` is true."""

    def __init__(self) -> None:
        """Start reachable."""
        super().__init__()
        self.down = False
        self.no_delete = False

    def _maybe_fail(self) -> None:
        """Fail like a real backend whose retries have run out."""
        if self.down:
            raise StorageError("storage cannot be reached")

    def list(self, prefix: str = "") -> list[str]:
        """List keys, if reachable."""
        self._maybe_fail()
        return super().list(prefix)

    def delete(self, key: str) -> None:
        """Delete, if reachable and allowed."""
        self._maybe_fail()
        if self.no_delete and "step-" in key and key in self.files:
            raise StorageError("may not delete")
        super().delete(key)


class Clock:
    """A clock the test moves by hand."""

    now = 0.0

    def __call__(self) -> float:
        """The fake time."""
        return self.now


def saved(storage: MemoryStorage) -> list[int]:
    """Steps of the complete checkpoints of run ``demo``."""
    return [m.step for m, _ in Checkpointer(storage, prefix="demo").complete_checkpoints()]


def fill(storage: MemoryStorage, *steps: int, size: int = 2) -> None:
    """Save checkpoints of a linear model at these steps."""
    ckpt = Checkpointer(storage, prefix="demo", keep_last=9)
    ckpt.resume_or_start(model=nn.Linear(size, 1))
    for step in steps:
        ckpt.save(step=step)


def damage(storage: MemoryStorage, step: int) -> None:
    """Break the state file of one checkpoint."""
    storage.files[f"demo/step-{step:010d}/state.pt"] = b"damaged"


# ------------------------------------------------------------- starting
def test_empty_storage_is_a_fresh_start() -> None:
    info = Checkpointer(MemoryStorage(), prefix="demo").resume_or_start(model=nn.Linear(2, 1))
    assert not info.resumed and info.step == 0


def test_a_changed_model_is_an_error_not_a_fresh_start() -> None:
    storage = MemoryStorage()
    fill(storage, 100, 200)
    with pytest.raises(CheckpointError, match="size mismatch") as info:
        Checkpointer(storage, prefix="demo").resume_or_start(model=nn.Linear(3, 1))
    assert "run_name" in (info.value.hint or "")
    assert saved(storage) == [100, 200]  # nothing was lost


def test_only_damaged_checkpoints_is_an_error() -> None:
    storage = MemoryStorage()
    fill(storage, 100)
    damage(storage, 100)
    with pytest.raises(CheckpointError, match="none of the checkpoints"):
        Checkpointer(storage, prefix="demo").resume_or_start(model=nn.Linear(2, 1))


def test_new_checkpoints_are_kept_after_going_back_past_damaged_ones() -> None:
    storage = MemoryStorage()
    fill(storage, 10, 20, 30)
    damage(storage, 20)
    damage(storage, 30)
    ckpt = Checkpointer(storage, prefix="demo", keep_last=1)
    assert ckpt.resume_or_start(model=nn.Linear(2, 1)).step == 10
    ckpt.save(step=15)  # older than the damaged ones, but the newest that works
    again = Checkpointer(storage, prefix="demo", keep_last=1)
    assert again.resume_or_start(model=nn.Linear(2, 1)).step == 15
    ckpt.save(step=30)  # replaces a damaged one
    assert Checkpointer(storage, prefix="demo").resume_or_start(model=nn.Linear(2, 1)).step == 30


def test_unreachable_storage_is_not_mistaken_for_no_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = Outage()
    fill(storage, 100)
    listed = storage.list("demo")
    monkeypatch.setattr(storage, "list", lambda prefix="": listed)  # goes down after the listing
    storage.down = True
    with pytest.raises(StorageError):
        Checkpointer(storage, prefix="demo").resume_or_start(model=nn.Linear(2, 1))


def test_a_checkpoint_deleted_during_the_listing_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = MemoryStorage()
    fill(storage, 100, 200)
    listed = storage.list("demo")
    monkeypatch.setattr(storage, "list", lambda prefix="": listed)
    del storage.files["demo/step-0000000100/manifest.json"]
    assert saved(storage) == [200]


# ------------------------------------------------------------- training
def start(storage: MemoryStorage, clock: Clock, budget: float | None = None) -> Session:
    """A session that has started, saving every 10 steps."""
    session = Session(
        Checkpointer(storage, prefix="demo", every_steps=10),
        guard=TimeGuard(budget, margin_seconds=0, clock=clock),
        clock=clock,
    )
    session.resume_or_start(model=nn.Linear(2, 1))
    return session


def test_training_goes_on_during_an_outage_and_saves_soon_after(
    caplog: pytest.LogCaptureFixture,
) -> None:
    storage, clock = Outage(), Clock()
    session = start(storage, clock)
    with caplog.at_level(logging.ERROR):
        for step in range(1, 26):
            clock.now += 10
            storage.down = 10 <= step < 18  # both a save and its first retry fail
            session.step(step)
            if step == 22:
                assert saved(storage) == [20]
    assert "training continues" in caplog.text
    storage.down = False
    session.finish(step=25)
    assert saved(storage) == [20, 25]


def test_a_save_is_retried_before_the_next_one_is_due() -> None:
    storage, clock = Outage(), Clock()
    session = start(storage, clock)
    storage.down = True
    session.step(10)
    storage.down = False
    clock.now += 30
    session.step(11)
    assert saved(storage) == []  # not yet: a minute between tries
    clock.now += 31
    session.step(12)
    assert saved(storage) == [12]


def test_a_long_outage_stops_the_run() -> None:
    storage, clock = Outage(), Clock()
    session = start(storage, clock)
    storage.down = True
    session.step(10)
    clock.now += SAVE_OUTAGE_SECONDS
    with pytest.raises(StorageError):
        session.step(11)


def test_stopping_during_an_outage_continues_from_the_last_checkpoint(tmp_path: Path) -> None:
    storage, clock = Outage(), Clock()
    session = start(storage, clock, budget=100)
    session.marker_dir = tmp_path  # as on Kaggle: this copy does not need storage
    session.step(10)
    storage.down = True
    clock.now = 101
    with pytest.raises(SystemExit) as info:
        session.step(13)
    assert info.value.code == ExitCode.BUDGET_REACHED
    assert '"step": 10' in (tmp_path / "k2m_exit.json").read_text()


def test_stopping_with_nothing_saved_is_an_error() -> None:
    storage, clock = Outage(), Clock()
    session = start(storage, clock, budget=100)
    storage.down = True
    clock.now = 101
    with pytest.raises(StorageError):
        session.step(3)


def test_failing_to_delete_old_checkpoints_does_not_stop_training() -> None:
    storage = Outage()
    ckpt = Checkpointer(storage, prefix="demo", keep_last=1)
    ckpt.resume_or_start(model=nn.Linear(2, 1))
    ckpt.save(step=1)
    storage.no_delete = True
    ckpt.save(step=2)
    assert saved(storage) == [1, 2]


def test_the_fix_reaches_the_person_who_runs_k2m() -> None:
    storage, clock = MemoryStorage(), Clock()
    fill(storage, 100)
    session = Session(
        Checkpointer(storage, prefix="demo"), guard=TimeGuard(None, clock=clock), clock=clock
    )
    with pytest.raises(CheckpointError), session:
        session.resume_or_start(model=nn.Linear(5, 1))
    marker = read_marker(storage, "demo")
    assert marker is not None and "change run_name" in marker.message
