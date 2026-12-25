"""What the Kaggle and Modal runners have in common: progress events and outcomes.

Both runners follow a run on a remote machine and end with the same question:
did it finish, should it continue elsewhere, or did something break? The answer
comes from the ``k2m_exit.json`` marker (ADR-0002) and the newest checkpoint,
which both live in checkpoint storage, so the logic is shared here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from k2m.ckpt.manager import Checkpointer
from k2m.exitcodes import ExitCode
from k2m.runtime.marker import RunMarker, read_marker
from k2m.storage.base import Storage


@dataclass(frozen=True)
class Event:
    """One step of progress, for the CLI to show.

    Attributes:
        kind: ``step`` (something k2m did), ``state`` (the run's state on the
            platform changed), ``warning`` or ``info``.
        message: One line for the person running k2m.
        state: The new state, such as ``"running"``, for ``state`` events.
    """

    kind: str
    message: str
    state: str | None = None


class OutcomeKind(str, Enum):
    """What happened, and what the controller should do next."""

    COMPLETE = "complete"  # done; nothing more to run
    HANDOFF = "handoff"  # stopped on purpose (or killed) with a checkpoint: resume elsewhere
    CAP_REACHED = "cap_reached"  # stopped by the spending cap: resume only if the cap is raised
    USER_ERROR = "user_error"  # the training script failed: show it, do not retry
    K2M_ERROR = "k2m_error"  # k2m or the platform failed: show k2m's message


@dataclass(frozen=True)
class Outcome:
    """How a run on one platform ended.

    Attributes:
        kind: What happened.
        exit_code: The k2m exit code for this outcome (0, 1, 2 or 75).
        message: One line for the person running k2m.
        resume_step: Step the next run continues from, for a handoff.
        retryable: For ``K2M_ERROR``: the platform lost the run for no known
            reason, so trying again may work. ``False`` when the same thing would
            happen again, such as a package that cannot be installed.
    """

    kind: OutcomeKind
    exit_code: int
    message: str
    resume_step: int | None = None
    retryable: bool = False


def choose_marker(
    from_output: RunMarker | None, from_storage: RunMarker | None, started_unix: float
) -> RunMarker | None:
    """The marker that describes this run.

    ``from_output`` came back from the platform itself (Kaggle's output folder,
    Modal's return value), so it always belongs to this run. The copy in storage
    is fuller when present, but may be left over from an earlier run, so it only
    counts if it was written after this run started and agrees with the other.

    Args:
        from_output: The marker the platform returned, if any.
        from_storage: The marker in checkpoint storage, if any.
        started_unix: When this run started.
    """
    storage_is_this_run = (
        from_storage is not None
        and from_storage.finished_unix >= started_unix
        and (from_output is None or from_output.exit_code == from_storage.exit_code)
    )
    return from_storage if storage_is_this_run else from_output


def outcome_from_marker(marker: RunMarker, latest_step: int | None) -> Outcome:
    """Turn a run's marker into its outcome (ADR-0002).

    Args:
        marker: This run's marker.
        latest_step: Step of the newest checkpoint written during this run, used
            when the marker does not name one.
    """
    step = marker.step if marker.step is not None else latest_step
    if marker.exit_code == ExitCode.SUCCESS:
        return Outcome(OutcomeKind.COMPLETE, ExitCode.SUCCESS, "training finished", step)
    if marker.should_resume:
        budget = marker.exit_code == ExitCode.BUDGET_REACHED
        why = "time budget reached" if budget else "stopped by a signal"
        return Outcome(
            OutcomeKind.HANDOFF,
            ExitCode.BUDGET_REACHED,
            f"{why}; continue from step {step}" if step is not None else why,
            step,
        )
    if marker.exit_code == ExitCode.K2M_ERROR:
        return Outcome(OutcomeKind.K2M_ERROR, ExitCode.K2M_ERROR, marker.message or "k2m error")
    if marker.exit_code == ExitCode.SUPERSEDED:
        return Outcome(
            OutcomeKind.K2M_ERROR, ExitCode.K2M_ERROR, "a newer attempt has taken this run over"
        )
    detail = f": {marker.message}" if marker.message else ""
    return Outcome(
        OutcomeKind.USER_ERROR,
        ExitCode.USER_ERROR,
        f"the training script failed (exit code {marker.exit_code}){detail}",
    )


def read_run_state(
    storage: Storage, run_name: str, scratch: Path, since_unix: float
) -> tuple[RunMarker | None, int | None]:
    """The run's marker in storage, and its newest checkpoint step since ``since_unix``.

    Args:
        storage: Checkpoint storage.
        run_name: The run's folder in storage.
        scratch: Local folder for temporary downloads.
        since_unix: Ignore checkpoints written before this moment.

    Raises:
        K2mError: If storage cannot be read or holds a damaged marker.
    """
    marker = read_marker(storage, run_name)
    newest = Checkpointer(storage, prefix=run_name, scratch=scratch).latest()
    if newest is None or newest[0].created_unix < since_unix:
        return marker, None
    return marker, newest[0].step
