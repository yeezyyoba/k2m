"""What has happened to a run so far, in ``.k2m/runs/<run_name>.json``.

A run is a series of **attempts**: usually one on Kaggle, then one or more on
Modal. The file is replaced after every change, in one step, so a controller that
crashes or a laptop that loses power leaves a state ``k2m resume`` can continue.

It records what the controller did, not training progress: that is in checkpoint
storage, which stays the source of truth (ADR-0005).
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from k2m.errors import K2mError
from k2m.runs import Outcome, OutcomeKind
from k2m.utils.files import atomic_write_bytes

#: Where run states are kept, relative to the project folder.
RUNS_DIR = Path(".k2m") / "runs"


class ControllerError(K2mError):
    """The run's saved state cannot be used, or another k2m is already controlling it."""


class Phase(str, Enum):
    """Where a run stands."""

    KAGGLE = "kaggle"  # on Kaggle, or about to start there
    MODAL = "modal"  # on Modal, or about to start there
    COMPLETE = "complete"  # training finished
    FAILED = "failed"  # needs the user: a bug in the script, or no progress
    CAPPED = "capped"  # the spending cap is used up
    STOPPED = "stopped"  # the user ran `k2m stop`

    @property
    def active(self) -> bool:
        """Whether the run is on a platform."""
        return self in (Phase.KAGGLE, Phase.MODAL)


#: Which phase may follow which. A run that ended can be started again, except a
#: finished one; it goes back to Modal only if the spending cap was the reason.
ALLOWED: dict[Phase, frozenset[Phase]] = {
    Phase.KAGGLE: frozenset(
        {Phase.KAGGLE, Phase.MODAL, Phase.COMPLETE, Phase.FAILED, Phase.STOPPED}
    ),
    Phase.MODAL: frozenset(
        {Phase.MODAL, Phase.COMPLETE, Phase.FAILED, Phase.CAPPED, Phase.STOPPED}
    ),
    Phase.COMPLETE: frozenset(),
    Phase.FAILED: frozenset({Phase.KAGGLE, Phase.MODAL}),
    Phase.CAPPED: frozenset({Phase.MODAL}),
    Phase.STOPPED: frozenset({Phase.KAGGLE, Phase.MODAL}),
}


class Attempt(BaseModel):
    """One start on one platform.

    Attributes:
        platform: ``kaggle`` or ``modal``.
        reference: Kaggle's ``owner/slug``, or Modal's call ID.
        version: Kaggle's kernel version, if known.
        url: The attempt's page, if known.
        started_unix: When it was started.
        ended_unix: When k2m saw it end, or ``None`` while it is going.
        kind: How it ended.
        message: The same, for the person running k2m.
        resume_step: The step it saved last, if known.
        retryable: Whether the platform lost it for no known reason.
    """

    model_config = ConfigDict(extra="ignore")

    platform: Literal["kaggle", "modal"]
    reference: str = ""
    version: int | None = None
    url: str | None = None
    started_unix: float
    ended_unix: float | None = None
    kind: OutcomeKind | None = None
    message: str = ""
    resume_step: int | None = None
    retryable: bool = False


class RunState(BaseModel):
    """A run's history and where it stands.

    Attributes:
        schema_version: Version of this format.
        run_name: The run, from ``k2m.yaml``.
        phase: Where it stands.
        reason: Why it is in this phase, in one line.
        created_unix: When ``k2m run`` first started it.
        attempts: Every attempt, oldest first.
    """

    model_config = ConfigDict(extra="ignore")

    schema_version: int = 1
    run_name: str
    phase: Phase
    reason: str = ""
    created_unix: float = Field(default_factory=time.time)
    attempts: list[Attempt] = Field(default_factory=list)

    @property
    def live(self) -> Attempt | None:
        """The attempt that is going now, if any."""
        if self.attempts and self.attempts[-1].ended_unix is None:
            return self.attempts[-1]
        return None

    def move(self, phase: Phase, reason: str) -> None:
        """Change the phase.

        Raises:
            ControllerError: If that is not a possible next phase, which is a bug in k2m.
        """
        if phase not in ALLOWED[self.phase]:
            raise ControllerError(f"a run cannot go from {self.phase.value} to {phase.value}")
        self.phase, self.reason = phase, reason

    def end_attempt(self, outcome: Outcome, now: float) -> None:
        """Record how the newest attempt ended."""
        attempt = self.attempts[-1]
        attempt.ended_unix = now
        attempt.kind = outcome.kind
        attempt.message = outcome.message
        attempt.resume_step = outcome.resume_step
        attempt.retryable = outcome.retryable


class StateStore:
    """Load and save one run's state.

    Args:
        project_dir: The folder holding ``k2m.yaml``.
        run_name: The run.
    """

    def __init__(self, project_dir: Path, run_name: str) -> None:
        """Remember where the state is kept."""
        self.run_name = run_name
        self.path = project_dir / RUNS_DIR / f"{run_name}.json"

    def load(self) -> RunState | None:
        """The saved state, or ``None`` if the run was never started.

        Raises:
            ControllerError: If the file is damaged.
        """
        if not self.path.is_file():
            return None
        try:
            return RunState.model_validate_json(self.path.read_bytes())
        except (OSError, ValidationError) as exc:
            raise ControllerError(
                f"cannot read the run's state in {self.path}",
                hint="Delete the file and run `k2m run` again. Training continues from the last "
                "checkpoint, which is not in this file.",
            ) from exc

    def save(self, state: RunState) -> None:
        """Replace the saved state in one step."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(self.path, (state.model_dump_json(indent=2) + "\n").encode("utf-8"))

    @contextmanager
    def controlling(self) -> Iterator[None]:
        """Make sure only one k2m on this computer controls the run.

        The lock is a file with the process ID. One left behind by a process that
        no longer exists is ignored, so a crash never needs cleaning up.

        Raises:
            ControllerError: If another k2m is controlling the run.
        """
        lock = self.path.with_suffix(".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                pid = _read_pid(lock)
                if pid is not None and _is_running(pid):
                    raise ControllerError(
                        f"another k2m (process {pid}) is already controlling run {self.run_name!r}",
                        hint="Look at it with `k2m status`, or press Ctrl+C in its terminal.",
                    ) from None
                lock.unlink(missing_ok=True)
        else:
            raise ControllerError(f"could not create {lock}; try again")
        try:
            os.write(handle, str(os.getpid()).encode())
            os.close(handle)
            yield
        finally:
            lock.unlink(missing_ok=True)


def _read_pid(lock: Path) -> int | None:
    """The process ID in a lock file, if it holds one."""
    try:
        return int(lock.read_text())
    except (OSError, ValueError):
        return None


def _is_running(pid: int) -> bool:
    """Whether a process exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # it exists but belongs to someone else
        return True
    return True
