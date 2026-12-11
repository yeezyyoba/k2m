"""The time guard: stop early enough to save a final checkpoint before the platform's limit.

Kaggle stops a session at 12 hours, abruptly and with no chance to clean up
(spike 5), and Modal at 24 hours per call. Stopping must therefore happen
**before** the limit, leaving time to finish the current step, write a
checkpoint and upload it (about 14 MB/s from Kaggle to Modal; spike 4).

The guard learns how long those take from the run itself: it keeps the slowest
recent step time and the slowest save time, and asks to stop once the time
left is less than::

    one more step + one more save + safety margin

so a run whose saves take minutes stops minutes earlier than one whose saves
take seconds.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

from k2m.runtime.detect import Platform

#: Default time budget per platform, in hours. Below each platform's hard limit
#: (Kaggle 12 h, Modal 24 h per call) so there is always room to save. ``None``
#: means no limit (local runs).
DEFAULT_BUDGET_HOURS: dict[Platform, float | None] = {
    "kaggle": 11.5,
    "modal": 23.5,
    "local": None,
}

#: Extra time kept in reserve beyond the measured step and save times, in
#: seconds, for upload hiccups and the marker write.
DEFAULT_MARGIN_SECONDS = 120.0

#: How many recent step durations to remember. The maximum over this window is
#: used, so a slow step (an evaluation pass, a data-loader stall) is accounted for.
_STEP_WINDOW = 50


class TimeGuard:
    """Decide when a run must stop to stay inside its time budget.

    Args:
        budget_seconds: Total time allowed, measured from ``started``. ``None``
            means no limit: :meth:`should_stop` is then always ``False``.
        margin_seconds: Time kept in reserve on top of the measured step and
            save durations.
        started: ``clock()`` value when the run (process) started.
        clock: Monotonic clock; tests pass a fake.

    Example:
        >>> guard = TimeGuard(
        ...     budget_seconds=100.0, margin_seconds=10.0, started=0.0, clock=lambda: 85.0
        ... )
        >>> guard.record_step(2.0)
        >>> guard.record_save(5.0)
        >>> guard.should_stop()  # 15 s left < 2 + 5 + 10
        True
    """

    def __init__(
        self,
        budget_seconds: float | None,
        *,
        margin_seconds: float = DEFAULT_MARGIN_SECONDS,
        started: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Start the budget clock."""
        if budget_seconds is not None and budget_seconds <= 0:
            raise ValueError(f"budget_seconds must be positive, got {budget_seconds}")
        if margin_seconds < 0:
            raise ValueError(f"margin_seconds must not be negative, got {margin_seconds}")
        self.budget_seconds = budget_seconds
        self.margin_seconds = margin_seconds
        self._clock = clock
        self.started = clock() if started is None else started
        self._steps: deque[float] = deque(maxlen=_STEP_WINDOW)
        self.longest_save = 0.0

    @classmethod
    def for_platform(
        cls,
        platform: Platform,
        *,
        budget_hours: float | None = None,
        margin_seconds: float = DEFAULT_MARGIN_SECONDS,
    ) -> TimeGuard:
        """Create a guard with the platform's default budget, unless one is given.

        Args:
            platform: Where the run is.
            budget_hours: Overrides the default budget (from ``k2m.yaml``).
            margin_seconds: Time kept in reserve.

        Returns:
            A guard whose clock starts now.
        """
        hours = budget_hours if budget_hours is not None else DEFAULT_BUDGET_HOURS[platform]
        return cls(None if hours is None else hours * 3600, margin_seconds=margin_seconds)

    def record_step(self, seconds: float) -> None:
        """Record how long a training step took."""
        self._steps.append(max(0.0, seconds))

    def record_save(self, seconds: float) -> None:
        """Record how long a checkpoint save (including upload) took."""
        self.longest_save = max(self.longest_save, seconds)

    @property
    def elapsed(self) -> float:
        """Seconds since the run started."""
        return self._clock() - self.started

    @property
    def remaining(self) -> float | None:
        """Seconds left in the budget, or ``None`` without a limit."""
        if self.budget_seconds is None:
            return None
        return self.budget_seconds - self.elapsed

    @property
    def reserve(self) -> float:
        """Seconds that must still be left when training stops."""
        slowest_step = max(self._steps, default=0.0)
        return slowest_step + self.longest_save + self.margin_seconds

    def should_stop(self) -> bool:
        """Whether to save and stop now, so the save finishes inside the budget."""
        remaining = self.remaining
        return remaining is not None and remaining <= self.reserve
