"""Who may train a run: ``owner.json``, next to its checkpoints.

Kaggle has no cancel command and can start a queued kernel an hour late
(spikes 4 and 5), after k2m has already moved the run to Modal. Two copies would
then write the same checkpoints. So every start gets a random **attempt ID**, and
before it starts, k2m writes that ID to ``<run_name>/owner.json``. The training
script compares it with its own (:class:`~k2m.session.Session`):

* **same ID**: carry on;
* **another ID**: a newer attempt has taken over; exit without writing anything;
* **same ID, with a stop request**: save a checkpoint and exit. This is how
  ``k2m stop`` reaches a script on Kaggle.

Starting an attempt always takes the run over. Nothing has to be released, so a
crash anywhere cannot leave a run locked (ADR-0009).
"""

from __future__ import annotations

import logging
import tempfile
import time
import uuid
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from k2m.errors import CheckpointError, StorageError
from k2m.runtime.detect import Platform
from k2m.storage.base import Storage

logger = logging.getLogger(__name__)

#: File name in the run's storage folder.
OWNER_NAME = "owner.json"
#: Environment variable that tells the training script its attempt ID.
ATTEMPT_ENV = "K2M_ATTEMPT_ID"


class RunOwner(BaseModel):
    """The attempt that may train the run.

    Attributes:
        attempt_id: Random ID of the attempt.
        platform: Where it runs.
        claimed_unix: When it took over.
        stop: Whether it was asked to save and stop.
    """

    model_config = ConfigDict(extra="ignore")

    attempt_id: str
    platform: Platform
    claimed_unix: float = Field(default_factory=time.time)
    stop: bool = False


class Ownership(Enum):
    """What an attempt should do."""

    OWNER = "owner"  # carry on
    STOP = "stop"  # save and stop
    SUPERSEDED = "superseded"  # stop without writing anything


def new_attempt_id() -> str:
    """A random attempt ID."""
    return uuid.uuid4().hex[:12]


def owner_key(run_name: str) -> str:
    """Storage key of a run's owner file."""
    return f"{run_name}/{OWNER_NAME}" if run_name else OWNER_NAME


def read_owner(storage: Storage, run_name: str) -> RunOwner | None:
    """The run's current owner, or ``None`` if it was never claimed.

    Raises:
        CheckpointError: If the file is damaged.
        StorageError: If storage cannot be reached.
    """
    key = owner_key(run_name)
    if not storage.exists(key):
        return None
    with tempfile.TemporaryDirectory(prefix="k2m-owner-") as tmp:
        path = Path(tmp) / OWNER_NAME
        storage.get_file(key, path)
        try:
            return RunOwner.model_validate_json(path.read_bytes())
        except (ValidationError, OSError) as exc:
            raise CheckpointError(f"cannot read {key}: {exc}") from exc


def write_owner(storage: Storage, run_name: str, owner: RunOwner) -> None:
    """Replace the run's owner file.

    Raises:
        StorageError: If storage cannot be written.
    """
    with tempfile.TemporaryDirectory(prefix="k2m-owner-") as tmp:
        path = Path(tmp) / OWNER_NAME
        path.write_text(owner.model_dump_json(indent=2) + "\n", encoding="utf-8")
        storage.put_file(path, owner_key(run_name))
        storage.commit()


def claim(storage: Storage, run_name: str, attempt_id: str, platform: Platform) -> None:
    """Make ``attempt_id`` the run's owner. Any earlier attempt must now stop."""
    write_owner(storage, run_name, RunOwner(attempt_id=attempt_id, platform=platform))


def request_stop(storage: Storage, run_name: str) -> bool:
    """Ask the current owner to save and stop.

    Returns:
        ``False`` if the run has no owner to ask.
    """
    owner = read_owner(storage, run_name)
    if owner is None:
        return False
    write_owner(storage, run_name, owner.model_copy(update={"stop": True}))
    return True


def stop_requested(storage: Storage, run_name: str) -> bool:
    """Whether the current owner was asked to stop. ``False`` if storage cannot say."""
    try:
        owner = read_owner(storage, run_name)
    except (StorageError, CheckpointError) as exc:
        logger.warning("could not read the run's owner: %s", exc)
        return False
    return owner is not None and owner.stop


def check_ownership(storage: Storage, run_name: str, attempt_id: str | None) -> Ownership:
    """What the attempt ``attempt_id`` should do now.

    A script started without an attempt ID (by hand, on your machine) is never
    stopped. If storage cannot be read, the attempt carries on: a short outage
    must not end hours of training, and the next check will see any change.
    """
    if attempt_id is None:
        return Ownership.OWNER
    try:
        owner = read_owner(storage, run_name)
    except (StorageError, CheckpointError) as exc:
        logger.warning("could not check who owns the run (training continues): %s", exc)
        return Ownership.OWNER
    if owner is None:
        return Ownership.OWNER
    if owner.attempt_id != attempt_id:
        return Ownership.SUPERSEDED
    return Ownership.STOP if owner.stop else Ownership.OWNER
