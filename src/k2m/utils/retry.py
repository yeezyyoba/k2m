"""Retry a flaky operation with exponential backoff and jitter.

Storage calls cross the internet (Kaggle to Modal, Modal to Hugging Face), so
a short network glitch must not fail a training run that has been going for
hours. A failed call is retried after 0.5 s, 1 s, 2 s, … (capped), each delay
randomised by up to ±50% ("jitter") so that many clients failing at the same
moment do not all retry at the same moment too.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def backoff_delays(
    attempts: int, *, base: float = 0.5, cap: float = 8.0, jitter: float = 0.5
) -> list[float]:
    """Return the waits between ``attempts`` tries.

    Args:
        attempts: Total number of tries, so there are ``attempts - 1`` waits.
        base: First wait in seconds; each following wait doubles.
        cap: Longest wait in seconds, before jitter.
        jitter: Each wait is multiplied by a random factor in
            ``[1 - jitter, 1 + jitter]``.

    Returns:
        The waits in seconds.

    Example:
        >>> backoff_delays(4, jitter=0)
        [0.5, 1.0, 2.0]
    """
    return [
        min(cap, base * 2**i) * random.uniform(1 - jitter, 1 + jitter) for i in range(attempts - 1)
    ]


def retry(
    operation: Callable[[], T],
    *,
    what: str,
    attempts: int = 4,
    retry_on: tuple[type[BaseException], ...] = (OSError,),
    base: float = 0.5,
    cap: float = 8.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``operation`` until it succeeds or ``attempts`` tries are used up.

    Only exceptions listed in ``retry_on`` are retried; anything else (a bug, a
    missing file, a permission error the caller turned into another type) fails
    straight away.

    Args:
        operation: Function with no arguments to call.
        what: Short description for log messages, e.g. ``"upload state.pt"``.
        attempts: Total number of tries, at least 1.
        retry_on: Exception types that count as temporary failures.
        base: First wait in seconds.
        cap: Longest wait in seconds.
        sleep: Function used to wait; tests pass a fake to run instantly.

    Returns:
        Whatever ``operation`` returns.

    Raises:
        ValueError: If ``attempts`` is less than 1.
        BaseException: The last error, if every try failed, or the first error
            not listed in ``retry_on``.
    """
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    delays = backoff_delays(attempts, base=base, cap=cap)
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except retry_on as exc:
            if attempt == attempts:
                raise
            delay = delays[attempt - 1]
            logger.warning(
                "%s failed (attempt %d of %d): %s; retrying in %.1fs",
                what,
                attempt,
                attempts,
                exc,
                delay,
            )
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover - the loop always returns or raises
