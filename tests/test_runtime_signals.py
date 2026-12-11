"""Tests for k2m.runtime.signals.StopRequest."""

from __future__ import annotations

import os
import signal
import threading

import pytest

from k2m.runtime.signals import StopRequest


def test_first_signal_is_only_recorded() -> None:
    request = StopRequest()
    assert request.install()
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        assert request.requested
        assert request.signal_number == signal.SIGTERM
    finally:
        request.restore()
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_second_signal_restores_and_redelivers() -> None:
    calls: list[int] = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: calls.append(signum))
    try:
        request = StopRequest()
        request.install()
        os.kill(os.getpid(), signal.SIGINT)
        assert calls == []  # the first one is ours
        os.kill(os.getpid(), signal.SIGINT)
        assert calls == [signal.SIGINT]  # the second reaches the original handler
    finally:
        signal.signal(signal.SIGINT, previous)


def test_cannot_install_outside_the_main_thread(caplog: pytest.LogCaptureFixture) -> None:
    results: list[bool] = []
    request = StopRequest()
    worker = threading.Thread(target=lambda: results.append(request.install()))
    worker.start()
    worker.join()
    assert results == [False]
    assert "main thread" in caplog.text
    request.restore()  # nothing installed, nothing to restore
