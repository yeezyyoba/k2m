"""Follow a pushed kernel and decide how the run ended.

Kaggle's status says only *that* a run stopped, never *why*: a handoff (exit
code 75) and a crash are both ``ERROR`` (spike 3). The outcome therefore comes
from the ``k2m_exit.json`` marker (ADR-0002). This module:

* reads and simplifies Kaggle's status (:func:`parse_status`, :func:`wait_until_stopped`);
* turns marker, status and the newest checkpoint into an :class:`~k2m.runs.Outcome`
  (:func:`decide_outcome`).
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from enum import Enum

from k2m.errors import KaggleError
from k2m.exitcodes import ExitCode
from k2m.kaggle.cli import TRANSIENT_KINDS, KaggleCli
from k2m.runs import Outcome, OutcomeKind, choose_marker, outcome_from_marker
from k2m.runtime.marker import RunMarker

__all__ = [
    "KernelState",
    "Outcome",
    "OutcomeKind",
    "choose_marker",
    "decide_outcome",
    "describe",
    "get_status",
    "parse_status",
    "wait_until_stopped",
]


class KernelState(str, Enum):
    """Kaggle's kernel status, reduced to what k2m acts on."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETE = "complete"
    ERROR = "error"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"

    @property
    def stopped(self) -> bool:
        """Whether the kernel has stopped for good."""
        return self in (KernelState.COMPLETE, KernelState.ERROR, KernelState.CANCELLED)


# Output looks like: me/k2m-demo has status "KernelWorkerStatus.RUNNING" (spike 1).
_STATUS_RE = re.compile(r"status\s+\"?(?:KernelWorkerStatus\.)?([A-Za-z_]+)\"?", re.IGNORECASE)
_STATES = {
    "queued": KernelState.QUEUED,
    "new_script": KernelState.QUEUED,
    "running": KernelState.RUNNING,
    "complete": KernelState.COMPLETE,
    "error": KernelState.ERROR,
    "cancel_requested": KernelState.CANCELLED,
    "cancel_acknowledged": KernelState.CANCELLED,
    "cancelacknowledged": KernelState.CANCELLED,
}


def parse_status(output: str) -> KernelState:
    """Read the state out of ``kaggle kernels status`` output.

    Example:
        >>> parse_status('me/k2m-demo has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"')
        <KernelState.CANCELLED: 'cancelled'>
    """
    match = _STATUS_RE.search(output)
    if match is None:
        return KernelState.UNKNOWN
    return _STATES.get(match.group(1).lower(), KernelState.UNKNOWN)


def describe(state: KernelState) -> str:
    """The state in the words k2m shows while following a run.

    Kaggle says ``error`` for every exit code but 0, including a planned stop at
    the time budget. Whether anything went wrong is decided later, from the
    marker, so until then an ``error`` is only shown as ``stopped``.

    Example:
        >>> describe(KernelState.ERROR)
        'stopped'
    """
    return "stopped" if state is KernelState.ERROR else state.value


def get_status(cli: KaggleCli, kernel_id: str) -> KernelState:
    """The kernel's current state.

    Raises:
        KaggleError: If Kaggle cannot be asked (for example a bad token).
    """
    return parse_status(cli.check("kernels", "status", kernel_id, timeout=60, attempts=3).output)


def wait_until_stopped(
    cli: KaggleCli,
    kernel_id: str,
    *,
    poll: float = 15.0,
    on_change: Callable[[KernelState], None] | None = None,
    on_tick: Callable[[KernelState], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    max_failures: int = 10,
    give_up: Callable[[KernelState], bool] | None = None,
) -> KernelState:
    """Poll until the kernel has stopped, or ``give_up`` says to stop waiting.

    Kaggle may skip states (a short run can go from ``queued`` straight to
    ``complete``, spike 1), so callers must not rely on seeing each one.

    Args:
        cli: The Kaggle CLI.
        kernel_id: ``owner/slug``.
        poll: Seconds between checks.
        on_change: Called with each new state.
        on_tick: Called after every check (for a live display).
        sleep: Waits between checks; tests pass a fake.
        max_failures: Network failures in a row (each already retried) before
            giving up. A run lasts hours; a short outage must not end the wait.
        give_up: Called with each state of a kernel that has not stopped;
            returning ``True`` ends the wait. The kernel itself goes on, since
            Kaggle cannot cancel it.

    Returns:
        The last state seen.
    """
    last: KernelState | None = None
    failures = 0
    while True:
        try:
            state = get_status(cli, kernel_id)
        except KaggleError as exc:
            failures += 1
            if exc.kind not in TRANSIENT_KINDS or failures >= max_failures:
                raise
            sleep(poll)
            continue
        failures = 0
        if state != last and on_change is not None:
            on_change(state)
        last = state
        if on_tick is not None:
            on_tick(state)
        if state.stopped or (give_up is not None and give_up(state)):
            return state
        sleep(poll)


def decide_outcome(
    state: KernelState, marker: RunMarker | None, latest_step: int | None
) -> Outcome:
    """Apply ADR-0002: the marker decides; without one, the Kaggle state and checkpoints do.

    Kaggle's COMPLETE means exit code 0, so it is a success; otherwise a
    checkpoint written during this run means a handoff.

    Args:
        state: Kaggle's final state.
        marker: This run's marker (:func:`choose_marker`), if any.
        latest_step: Step of the newest checkpoint written during this run, if any.

    Returns:
        The outcome.
    """
    if marker is not None:
        return outcome_from_marker(marker, latest_step)
    if state is KernelState.COMPLETE:
        # Kaggle reports COMPLETE only for exit code 0 (spike 3), so this is a
        # success even when the marker could not be read.
        return Outcome(
            OutcomeKind.COMPLETE,
            ExitCode.SUCCESS,
            "Kaggle reports the script exited with code 0 (the k2m marker could not be read)",
            latest_step,
        )
    if latest_step is not None:
        return Outcome(
            OutcomeKind.HANDOFF,
            ExitCode.BUDGET_REACHED,
            f"Kaggle stopped the run ({state.value}) without a marker; continue from the "
            f"checkpoint at step {latest_step}",
            latest_step,
        )
    return Outcome(
        OutcomeKind.K2M_ERROR,
        ExitCode.K2M_ERROR,
        f"Kaggle stopped the run ({state.value}) before it wrote a marker or a checkpoint",
        retryable=True,
    )
