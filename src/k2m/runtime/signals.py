"""Turn a stop request (SIGTERM, Ctrl+C) into a clean save instead of a lost run.

A signal handler must not do real work: it can run in the middle of any line of
the training loop, including half-way through an optimizer step. So the handler
only **records** that a stop was requested; the training loop checks the flag
at the end of each step (:meth:`k2m.runtime.session.Session.step`), saves a
checkpoint at a consistent point, writes the marker and exits with code 76.

A second signal means "stop now": the original behaviour is restored and the
signal is delivered again, so a stuck save can still be interrupted.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
from types import FrameType
from typing import Any

logger = logging.getLogger(__name__)

#: Signals that request a graceful stop.
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)


class StopRequest:
    """Records stop signals; install it for the duration of training.

    Attributes:
        signal_number: The first stop signal received, or ``None``.
    """

    def __init__(self) -> None:
        """Create an empty request; call :meth:`install` to start listening."""
        self.signal_number: int | None = None
        self._previous: dict[int, Any] = {}

    @property
    def requested(self) -> bool:
        """Whether a stop signal has been received."""
        return self.signal_number is not None

    def install(self) -> bool:
        """Start listening for stop signals.

        Returns:
            ``True`` if the handlers were installed, ``False`` when not running
            in the main thread (Python only allows signal handlers there; the
            run then simply cannot stop gracefully on a signal).
        """
        if threading.current_thread() is not threading.main_thread():
            logger.warning("not in the main thread: stop signals will not save a checkpoint")
            return False
        for sig in STOP_SIGNALS:
            self._previous[sig] = signal.signal(sig, self._handle)
        return True

    def restore(self) -> None:
        """Put back the signal handlers that were there before :meth:`install`."""
        for sig, previous in self._previous.items():
            signal.signal(sig, previous)
        self._previous.clear()

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        """Record the first signal; on a second one, restore defaults and re-deliver it."""
        if self.signal_number is None:
            self.signal_number = signum
            logger.warning(
                "received %s: saving a checkpoint at the end of this step, then stopping "
                "(send it again to stop immediately)",
                signal.Signals(signum).name,
            )
            return
        self.restore()
        os.kill(os.getpid(), signum)
