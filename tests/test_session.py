"""Tests for k2m.session.Session: resume, periodic saves, time budget, signals, crashes."""

from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest
import torch
from torch import nn

from k2m.ckpt.manager import Checkpointer
from k2m.config.models import K2mConfig
from k2m.exitcodes import ExitCode
from k2m.runtime.guard import TimeGuard
from k2m.runtime.heartbeat import Heartbeat
from k2m.runtime.marker import RunMarker, read_marker, write_marker
from k2m.session import KAGGLE_WORKING, Session
from k2m.storage.memory import MemoryStorage

PREFIX = "demo"


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        """Start at zero."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current fake time."""
        return self.now


def make_session(
    storage: MemoryStorage,
    tmp_path: Path,
    *,
    budget: float | None = None,
    every_steps: int = 5,
    clock: FakeClock | None = None,
) -> tuple[Session, FakeClock]:
    """A session over in-memory storage with a fake clock."""
    clock = clock or FakeClock()
    checkpointer = Checkpointer(
        storage, prefix=PREFIX, every_steps=every_steps, scratch=tmp_path / "scratch"
    )
    guard = TimeGuard(budget, margin_seconds=5.0, clock=clock)
    heartbeat = Heartbeat(storage, prefix=PREFIX, every_seconds=30.0, clock=clock)
    session = Session(checkpointer, guard=guard, heartbeat=heartbeat, clock=clock)
    return session, clock


def model_and_optimizer() -> tuple[nn.Module, torch.optim.Optimizer]:
    """A tiny model, the same every time."""
    torch.manual_seed(0)
    model = nn.Linear(2, 1)
    return model, torch.optim.SGD(model.parameters(), lr=0.1)


def train(
    session: Session,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    start: int,
    end: int,
    clock: FakeClock,
    seconds_per_step: float = 1.0,
) -> None:
    """Run fake training steps from ``start`` (exclusive) to ``end`` (inclusive)."""
    for step in range(start + 1, end + 1):
        loss = model(torch.ones(1, 2)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        clock.now += seconds_per_step
        session.step(step, metrics={"loss": loss.item()})


def test_fresh_run_saves_periodically_and_finishes(tmp_path: Path) -> None:
    storage = MemoryStorage()
    session, clock = make_session(storage, tmp_path)
    model, opt = model_and_optimizer()
    with session:
        info = session.resume_or_start(model=model, optimizer=opt)
        assert not info.resumed
        assert not session.already_finished
        train(session, model, opt, 0, 12, clock)
        session.finish(step=12, epoch=1)
    steps = sorted(m.step for m, _ in session.checkpointer.complete_checkpoints())
    assert steps == [5, 10, 12]
    marker = read_marker(storage, PREFIX)
    assert marker is not None and marker.finished and marker.step == 12
    assert f"{PREFIX}/heartbeat.json" in storage.files
    assert session.finished


def test_finish_does_not_save_twice_on_a_save_step(tmp_path: Path) -> None:
    storage = MemoryStorage()
    session, clock = make_session(storage, tmp_path)
    model, opt = model_and_optimizer()
    session.resume_or_start(model=model, optimizer=opt)
    train(session, model, opt, 0, 10, clock)
    commits = storage.commits
    session.finish(step=10)
    # Only the heartbeat and the marker were written, no new checkpoint.
    assert sorted(m.step for m, _ in session.checkpointer.complete_checkpoints()) == [5, 10]
    assert storage.commits == commits + 2


def test_a_finished_run_is_not_trained_again(tmp_path: Path) -> None:
    storage = MemoryStorage()
    first, clock = make_session(storage, tmp_path)
    model, opt = model_and_optimizer()
    first.resume_or_start(model=model, optimizer=opt)
    train(first, model, opt, 0, 3, clock)
    first.finish(step=3)

    again, _ = make_session(storage, tmp_path)
    model, opt = model_and_optimizer()
    info = again.resume_or_start(model=model, optimizer=opt)
    assert again.already_finished
    assert info.step == 3


def test_rerun_of_a_finished_run_writes_a_fresh_marker(tmp_path: Path) -> None:
    storage = MemoryStorage()
    first, clock = make_session(storage, tmp_path)
    model, opt = model_and_optimizer()
    first.resume_or_start(model=model, optimizer=opt)
    train(first, model, opt, 0, 3, clock)
    first.finish(step=3)
    before = read_marker(storage, PREFIX)

    again, _ = make_session(storage, tmp_path)
    again.marker_dir = tmp_path / "working"
    model, opt = model_and_optimizer()
    again.resume_or_start(model=model, optimizer=opt)
    after = read_marker(storage, PREFIX)
    assert before is not None and after is not None
    assert after.finished and after.step == 3
    assert after.finished_unix >= before.finished_unix
    assert after.message == "already finished at step 3"
    assert (tmp_path / "working" / "k2m_exit.json").exists()


def test_budget_stop_saves_marks_and_exits_75_then_resumes(tmp_path: Path) -> None:
    storage = MemoryStorage()
    session, clock = make_session(storage, tmp_path, budget=30.0, every_steps=100)
    model, opt = model_and_optimizer()
    with pytest.raises(SystemExit) as stopped, session:
        session.resume_or_start(model=model, optimizer=opt)
        train(session, model, opt, 0, 1000, clock, seconds_per_step=2.0)
    assert stopped.value.code == ExitCode.BUDGET_REACHED
    marker = read_marker(storage, PREFIX)
    assert marker is not None and marker.should_resume
    assert marker.reason == "budget_reached"
    stop_step = marker.step
    assert stop_step is not None and 0 < stop_step < 15
    expected = model.state_dict()

    # The next platform picks up exactly there, and the stale marker is cleared.
    resumed, clock2 = make_session(storage, tmp_path)
    model2, opt2 = model_and_optimizer()
    info = resumed.resume_or_start(model=model2, optimizer=opt2)
    assert info.resumed and info.step == stop_step
    for name, value in model2.state_dict().items():
        assert torch.equal(value, expected[name])
    assert read_marker(storage, PREFIX) is None
    train(resumed, model2, opt2, stop_step, stop_step + 2, clock2)
    resumed.finish(step=stop_step + 2)
    final = read_marker(storage, PREFIX)
    assert final is not None and final.finished


def test_budget_stop_on_a_save_step_does_not_save_twice(tmp_path: Path) -> None:
    storage = MemoryStorage()
    # Budget 16 s, margin 5 s, 1 s steps: the guard trips at step 10, a save step.
    session, clock = make_session(storage, tmp_path, budget=16.0, every_steps=5)
    model, opt = model_and_optimizer()
    session.resume_or_start(model=model, optimizer=opt)
    with pytest.raises(SystemExit):
        train(session, model, opt, 0, 100, clock)
    marker = read_marker(storage, PREFIX)
    assert marker is not None and marker.step == 10
    assert sorted(m.step for m, _ in session.checkpointer.complete_checkpoints()) == [5, 10]


def test_stop_signal_saves_and_exits_76(tmp_path: Path) -> None:
    storage = MemoryStorage()
    session, clock = make_session(storage, tmp_path, every_steps=100)
    model, opt = model_and_optimizer()
    with pytest.raises(SystemExit) as stopped, session:
        session.resume_or_start(model=model, optimizer=opt)
        train(session, model, opt, 0, 3, clock)
        os.kill(os.getpid(), signal.SIGTERM)  # what Modal sends before shutting down
        train(session, model, opt, 3, 100, clock)
    assert stopped.value.code == ExitCode.INTERRUPTED
    marker = read_marker(storage, PREFIX)
    assert marker is not None and marker.reason == "interrupted" and marker.step == 4
    # The handlers were put back when the session ended.
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_crash_is_recorded_and_the_error_still_raised(tmp_path: Path) -> None:
    storage = MemoryStorage()
    session, clock = make_session(storage, tmp_path)
    model, opt = model_and_optimizer()
    with pytest.raises(ValueError, match="bad batch"), session:
        session.resume_or_start(model=model, optimizer=opt)
        train(session, model, opt, 0, 6, clock)
        raise ValueError("bad batch")
    marker = read_marker(storage, PREFIX)
    assert marker is not None
    assert marker.exit_code == ExitCode.USER_ERROR
    assert marker.message == "ValueError: bad batch"
    assert marker.step == 5  # the last checkpoint that exists
    assert not marker.should_resume


def test_second_ctrl_c_is_recorded_as_interrupted(tmp_path: Path) -> None:
    storage = MemoryStorage()
    session, _ = make_session(storage, tmp_path)
    with pytest.raises(KeyboardInterrupt), session:
        raise KeyboardInterrupt
    marker = read_marker(storage, PREFIX)
    assert marker is not None and marker.exit_code == ExitCode.INTERRUPTED


def test_unreadable_marker_is_ignored_on_resume(tmp_path: Path) -> None:
    storage = MemoryStorage()
    storage.files[f"{PREFIX}/k2m_exit.json"] = b"{broken"
    session, _ = make_session(storage, tmp_path)
    model, opt = model_and_optimizer()
    session.resume_or_start(model=model, optimizer=opt)
    assert not session.already_finished


def test_crash_marker_from_an_earlier_try_is_cleared(tmp_path: Path) -> None:
    storage = MemoryStorage()
    write_marker(RunMarker(exit_code=2, reason="error"), storage=storage, prefix=PREFIX)
    session, _ = make_session(storage, tmp_path)
    model, opt = model_and_optimizer()
    session.resume_or_start(model=model, optimizer=opt)
    assert read_marker(storage, PREFIX) is None


def test_for_config_builds_a_kaggle_session(tmp_path: Path) -> None:
    config = K2mConfig.model_validate(
        {
            "run_name": "demo",
            "script": "train.py",
            "storage": {"backend": "modal_volume", "volume": "k2m-ckpts"},
            "kaggle": {"time_budget_hours": 2},
            "checkpoint": {"every_steps": 7, "safety_margin_seconds": 30},
        }
    )
    session = Session.for_config(
        config, environ={"KAGGLE_KERNEL_RUN_TYPE": "Batch"}, storage=MemoryStorage()
    )
    assert session.platform == "kaggle"
    assert session.guard.budget_seconds == 2 * 3600
    assert session.guard.margin_seconds == 30
    assert session.checkpointer.every_steps == 7
    assert session.checkpointer.prefix == "demo"
    assert session.marker_dir == KAGGLE_WORKING


def test_from_config_reads_the_file_and_runs_locally_without_a_budget(tmp_path: Path) -> None:
    path = tmp_path / "k2m.yaml"
    path.write_text(
        "run_name: demo\nscript: train.py\nstorage:\n  backend: local\n"
        f"  path: {tmp_path / 'ckpts'}\n",
        encoding="utf-8",
    )
    session = Session.from_config(path, environ={})
    assert session.platform == "local"
    assert session.guard.budget_seconds is None
    assert session.marker_dir is None


def test_runs_without_a_heartbeat(tmp_path: Path) -> None:
    storage = MemoryStorage()
    clock = FakeClock()
    checkpointer = Checkpointer(storage, prefix=PREFIX, every_steps=2, scratch=tmp_path / "s")
    session = Session(
        checkpointer, guard=TimeGuard(8.0, margin_seconds=1.0, clock=clock), clock=clock
    )
    model, opt = model_and_optimizer()
    session.resume_or_start(model=model, optimizer=opt)
    with pytest.raises(SystemExit):
        train(session, model, opt, 0, 100, clock)
    session.finish(step=3)
    assert not any(key.endswith("heartbeat.json") for key in storage.files)
    marker = read_marker(storage, PREFIX)
    assert marker is not None and marker.finished


def test_a_failed_marker_write_is_logged_not_raised(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    storage = MemoryStorage()
    session, _ = make_session(storage, tmp_path)
    session.marker_dir = tmp_path / "not-a-folder" / "sub"
    (tmp_path / "not-a-folder").write_text("a file where a folder should be")
    with pytest.raises(RuntimeError), session:
        raise RuntimeError("boom")
    assert "could not write the exit marker" in caplog.text
    assert read_marker(storage, PREFIX) is not None  # storage still got it


def test_from_config_uses_k2m_config_from_the_environment(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text(
        "run_name: demo\nscript: train.py\nstorage:\n  backend: local\n"
        f"  path: {tmp_path / 'ckpts'}\n",
        encoding="utf-8",
    )
    session = Session.from_config(environ={"K2M_CONFIG": str(path), "K2M_PLATFORM": "local"})
    assert session.checkpointer.prefix == "demo"
