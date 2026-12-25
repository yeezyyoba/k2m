"""Tests for k2m.runtime.owner and how the Session respects it."""

from __future__ import annotations

from pathlib import Path

import pytest

from k2m.errors import CheckpointError, StorageError
from k2m.exitcodes import ExitCode
from k2m.runtime.marker import read_marker
from k2m.runtime.owner import (
    Ownership,
    check_ownership,
    claim,
    new_attempt_id,
    read_owner,
    request_stop,
    stop_requested,
)
from k2m.session import Session
from k2m.storage.memory import MemoryStorage
from tests.test_session import PREFIX, FakeClock, make_session, model_and_optimizer, train


class Unreachable(MemoryStorage):
    """Storage that cannot be read."""

    def exists(self, key: str) -> bool:
        """Always fail."""
        raise StorageError("unreachable")


def test_newest_claim_wins() -> None:
    storage = MemoryStorage()
    assert read_owner(storage, "demo") is None
    assert check_ownership(storage, "demo", "a") is Ownership.OWNER  # never claimed
    claim(storage, "demo", "a", "kaggle")
    assert check_ownership(storage, "demo", "a") is Ownership.OWNER
    claim(storage, "demo", "b", "modal")
    assert check_ownership(storage, "demo", "a") is Ownership.SUPERSEDED
    assert check_ownership(storage, "demo", "b") is Ownership.OWNER
    assert check_ownership(storage, "demo", None) is Ownership.OWNER  # started by hand


def test_stop_request_is_cleared_by_the_next_claim() -> None:
    storage = MemoryStorage()
    assert not request_stop(storage, "demo")
    claim(storage, "demo", "a", "kaggle")
    assert not stop_requested(storage, "demo")
    assert request_stop(storage, "demo")
    assert stop_requested(storage, "demo")
    assert check_ownership(storage, "demo", "a") is Ownership.STOP
    claim(storage, "demo", "b", "kaggle")
    assert not stop_requested(storage, "demo")


def test_unreadable_owner_does_not_stop_training() -> None:
    assert check_ownership(Unreachable(), "demo", "a") is Ownership.OWNER
    assert not stop_requested(Unreachable(), "demo")
    damaged = MemoryStorage()
    damaged.files["demo/owner.json"] = b"{"
    with pytest.raises(CheckpointError):
        read_owner(damaged, "demo")
    assert check_ownership(damaged, "demo", "a") is Ownership.OWNER


def test_attempt_ids_differ() -> None:
    assert new_attempt_id() != new_attempt_id()


def owned_session(
    storage: MemoryStorage, tmp_path: Path, attempt: str
) -> tuple[Session, FakeClock]:
    """A session that knows its attempt ID."""
    session, clock = make_session(storage, tmp_path)
    session.attempt_id = attempt
    return session, clock


def test_late_kernel_changes_nothing(tmp_path: Path) -> None:
    storage = MemoryStorage()
    claim(storage, PREFIX, "modal-attempt", "modal")
    storage.files[f"{PREFIX}/k2m_exit.json"] = b"the newer attempt's marker"
    before = dict(storage.files)
    late, _ = owned_session(storage, tmp_path, "kaggle-attempt")
    model, opt = model_and_optimizer()
    with pytest.raises(SystemExit) as stopped, late:
        late.resume_or_start(model=model, optimizer=opt)
    assert stopped.value.code == ExitCode.SUPERSEDED
    assert storage.files == before


def test_running_attempt_gives_way_before_its_next_save(tmp_path: Path) -> None:
    storage = MemoryStorage()
    claim(storage, PREFIX, "old", "kaggle")
    session, clock = owned_session(storage, tmp_path, "old")
    model, opt = model_and_optimizer()
    with pytest.raises(SystemExit) as stopped, session:
        session.resume_or_start(model=model, optimizer=opt)
        train(session, model, opt, 0, 7, clock)  # saves at step 5
        claim(storage, PREFIX, "new", "modal")
        before = dict(storage.files)
        train(session, model, opt, 7, 100, clock)
    assert stopped.value.code == ExitCode.SUPERSEDED
    assert storage.files == before
    assert [m.step for m, _ in session.checkpointer.complete_checkpoints()] == [5]


def test_crash_and_finish_of_a_superseded_attempt_leave_storage_alone(tmp_path: Path) -> None:
    storage = MemoryStorage()
    claim(storage, PREFIX, "new", "modal")
    session, _ = owned_session(storage, tmp_path, "old")
    before = dict(storage.files)
    with pytest.raises(ValueError), session:
        raise ValueError("bug")
    with pytest.raises(SystemExit):
        session.finish(step=9)
    assert storage.files == before


def test_stop_request_saves_and_exits_76(tmp_path: Path) -> None:
    storage = MemoryStorage()
    claim(storage, PREFIX, "a", "kaggle")
    session, clock = owned_session(storage, tmp_path, "a")
    session.checkpointer.every_steps = 1000
    model, opt = model_and_optimizer()
    with pytest.raises(SystemExit) as stopped, session:
        session.resume_or_start(model=model, optimizer=opt)
        train(session, model, opt, 0, 3, clock)
        request_stop(storage, PREFIX)
        train(session, model, opt, 3, 1000, clock)
    assert stopped.value.code == ExitCode.INTERRUPTED
    marker = read_marker(storage, PREFIX)
    # Seen with the heartbeat, which is due 30 s (30 steps) after the first one.
    assert marker is not None and marker.step == 31 and marker.should_resume


def test_stop_request_before_training_started(tmp_path: Path) -> None:
    storage = MemoryStorage()
    claim(storage, PREFIX, "a", "kaggle")
    request_stop(storage, PREFIX)
    session, _ = owned_session(storage, tmp_path, "a")
    model, opt = model_and_optimizer()
    with pytest.raises(SystemExit) as stopped:
        session.resume_or_start(model=model, optimizer=opt)
    assert stopped.value.code == ExitCode.INTERRUPTED


def test_attempt_id_comes_from_the_environment(tmp_path: Path) -> None:
    path = tmp_path / "k2m.yaml"
    path.write_text(
        f"run_name: demo\nscript: t.py\nstorage:\n  backend: local\n  path: {tmp_path / 'c'}\n"
    )
    assert Session.from_config(path, environ={"K2M_ATTEMPT_ID": "abc"}).attempt_id == "abc"
    assert Session.from_config(path, environ={}).attempt_id is None
