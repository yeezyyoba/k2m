"""Tests for k2m.runtime.heartbeat.Heartbeat."""

from __future__ import annotations

import json

import pytest

from k2m.runtime.heartbeat import HEARTBEAT_NAME, Heartbeat
from k2m.storage.memory import MemoryStorage


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        """Start at zero."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current fake time."""
        return self.now


def test_beat_writes_progress() -> None:
    storage = MemoryStorage()
    heartbeat = Heartbeat(storage, prefix="run", platform="kaggle", clock=FakeClock())
    assert heartbeat.beat(42, metrics={"loss": 0.5})
    data = json.loads(storage.files[f"run/{HEARTBEAT_NAME}"])
    assert data["step"] == 42
    assert data["metrics"] == {"loss": 0.5}
    assert data["platform"] == "kaggle"
    assert data["updated_unix"] > 0
    assert storage.commits == 1


def test_beats_are_throttled_unless_forced() -> None:
    clock = FakeClock()
    heartbeat = Heartbeat(MemoryStorage(), every_seconds=60.0, clock=clock)
    assert heartbeat.beat(1)
    clock.now = 30.0
    assert not heartbeat.beat(2)
    assert heartbeat.beat(3, force=True)
    clock.now = 89.0
    assert not heartbeat.beat(4)  # 59 s after the forced beat
    clock.now = 90.0
    assert heartbeat.beat(5)
    assert heartbeat.written == 3


def test_no_prefix_writes_at_the_top() -> None:
    storage = MemoryStorage()
    Heartbeat(storage, clock=FakeClock()).beat(1)
    assert HEARTBEAT_NAME in storage.files


def test_failure_is_logged_and_retried_next_time(caplog: pytest.LogCaptureFixture) -> None:
    storage = MemoryStorage()
    storage.fail_next = 1
    heartbeat = Heartbeat(storage, clock=FakeClock())
    assert not heartbeat.beat(1)
    assert "training continues" in caplog.text
    assert heartbeat.beat(2)  # a failed beat does not start the throttle
