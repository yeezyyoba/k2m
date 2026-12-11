"""Tests for k2m.runtime.guard.TimeGuard."""

from __future__ import annotations

import pytest

from k2m.runtime.guard import DEFAULT_BUDGET_HOURS, TimeGuard


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        """Start at zero."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current fake time."""
        return self.now


def make(budget: float | None, margin: float = 10.0) -> tuple[TimeGuard, FakeClock]:
    """A guard on a fake clock that starts at zero."""
    clock = FakeClock()
    return TimeGuard(budget, margin_seconds=margin, clock=clock), clock


def test_no_budget_never_stops() -> None:
    guard, clock = make(None)
    clock.now = 10**9
    assert not guard.should_stop()
    assert guard.remaining is None


def test_stops_when_only_the_margin_is_left() -> None:
    guard, clock = make(100.0, margin=10.0)
    clock.now = 89.0
    assert not guard.should_stop()
    clock.now = 90.0
    assert guard.should_stop()


def test_reserve_includes_the_slowest_step_and_save() -> None:
    guard, clock = make(100.0, margin=10.0)
    guard.record_step(1.0)
    guard.record_step(4.0)  # the slowest step counts, not the average
    guard.record_step(1.0)
    guard.record_save(20.0)
    assert guard.reserve == 4.0 + 20.0 + 10.0
    clock.now = 65.0  # 35 s left > 34 s reserve
    assert not guard.should_stop()
    clock.now = 66.0  # 34 s left
    assert guard.should_stop()


def test_slow_saves_make_the_run_stop_earlier() -> None:
    fast, fast_clock = make(1000.0)
    slow, slow_clock = make(1000.0)
    fast.record_save(5.0)
    slow.record_save(300.0)  # a large checkpoint over a slow link
    fast_clock.now = slow_clock.now = 800.0
    assert not fast.should_stop()
    assert slow.should_stop()


def test_old_steps_are_forgotten() -> None:
    guard, _ = make(100.0, margin=0.0)
    guard.record_step(60.0)  # one very slow early step (e.g. compilation)
    for _ in range(50):
        guard.record_step(1.0)
    assert guard.reserve == 1.0


def test_elapsed_and_remaining() -> None:
    guard, clock = make(100.0)
    clock.now = 30.0
    assert guard.elapsed == 30.0
    assert guard.remaining == 70.0


def test_platform_defaults() -> None:
    assert DEFAULT_BUDGET_HOURS == {"kaggle": 11.5, "modal": 23.5, "local": None}
    assert TimeGuard.for_platform("kaggle").budget_seconds == 11.5 * 3600
    assert TimeGuard.for_platform("local").budget_seconds is None
    assert TimeGuard.for_platform("local", budget_hours=0.5).budget_seconds == 1800


@pytest.mark.parametrize(("budget", "margin"), [(0.0, 1.0), (-5.0, 1.0), (10.0, -1.0)])
def test_invalid_settings(budget: float, margin: float) -> None:
    with pytest.raises(ValueError):
        TimeGuard(budget, margin_seconds=margin)
