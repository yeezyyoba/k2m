"""Tests for k2m.utils.retry."""

from __future__ import annotations

import logging

import pytest

from k2m.utils.retry import backoff_delays, retry


def test_delays_double_up_to_the_cap() -> None:
    assert backoff_delays(6, base=1, cap=4, jitter=0) == [1, 2, 4, 4, 4]


def test_jitter_stays_within_bounds() -> None:
    for delay in backoff_delays(50, base=1, cap=1, jitter=0.5):
        assert 0.5 <= delay <= 1.5


def test_returns_the_first_success_after_failures(caplog: pytest.LogCaptureFixture) -> None:
    calls: list[int] = []
    waits: list[float] = []

    def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise OSError("connection reset")
        return "ok"

    with caplog.at_level(logging.WARNING, logger="k2m.utils.retry"):
        assert retry(flaky, what="upload", sleep=waits.append) == "ok"
    assert len(calls) == 3
    assert len(waits) == 2
    assert "upload failed (attempt 1 of 4)" in caplog.text


def test_gives_up_after_the_last_attempt() -> None:
    def always() -> None:
        raise OSError("down")

    with pytest.raises(OSError, match="down"):
        retry(always, what="x", attempts=3, sleep=lambda _: None)


def test_does_not_retry_other_errors() -> None:
    calls: list[int] = []

    def broken() -> None:
        calls.append(1)
        raise ValueError("bug")

    with pytest.raises(ValueError, match="bug"):
        retry(broken, what="x", sleep=lambda _: None)
    assert calls == [1]


def test_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError, match="attempts"):
        retry(lambda: None, what="x", attempts=0)
