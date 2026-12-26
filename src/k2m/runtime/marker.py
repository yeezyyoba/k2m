"""The ``k2m_exit.json`` marker: how a run ended, written just before the process exits.

Kaggle reports every non-zero exit as ``ERROR`` and its log does not contain the
exit code (spikes 2 and 3), so the controller cannot tell "time budget reached,
hand off" from "the code crashed" by asking Kaggle. The marker tells it instead
(ADR-0002). It is written to the run's folder in checkpoint storage, and on
Kaggle also to ``/kaggle/working`` as a fallback that comes back with
``kaggle kernels output``.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from k2m.errors import CheckpointError, StorageError
from k2m.exitcodes import ExitCode
from k2m.runtime.detect import Platform
from k2m.storage.base import Storage
from k2m.utils.files import atomic_write_bytes

#: File name of the marker, in storage under the run's prefix and on Kaggle in
#: ``/kaggle/working``.
MARKER_NAME = "k2m_exit.json"

#: Version of the marker format.
MARKER_SCHEMA = 1


class RunMarker(BaseModel):
    """How a run ended.

    Attributes:
        schema_version: Marker format version.
        exit_code: The process exit code (see :class:`k2m.exitcodes.ExitCode`).
        reason: Short machine-readable reason, e.g. ``"budget_reached"``.
        step: Last step with a saved checkpoint, or ``None`` if there is none.
        platform: Where the run was.
        finished_unix: When the marker was written.
        message: Human-readable detail, e.g. the last line of a traceback.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = MARKER_SCHEMA
    exit_code: int
    reason: str
    step: int | None = None
    platform: Platform = "local"
    finished_unix: float = Field(default_factory=time.time)
    message: str = ""

    @property
    def should_resume(self) -> bool:
        """Whether the controller should hand the run off and resume it elsewhere."""
        try:
            return ExitCode(self.exit_code).should_resume
        except ValueError:  # an exit code k2m does not define
            return False

    @property
    def finished(self) -> bool:
        """Whether training completed successfully."""
        return self.exit_code == ExitCode.SUCCESS


def marker_key(prefix: str) -> str:
    """Storage key of a run's marker, e.g. ``"mnist-demo/k2m_exit.json"``."""
    return f"{prefix}/{MARKER_NAME}" if prefix else MARKER_NAME


def write_marker(
    marker: RunMarker,
    *,
    storage: Storage | None = None,
    prefix: str = "",
    local_dir: Path | None = None,
) -> list[str]:
    """Write the marker to storage and/or a local folder; never raises.

    The marker is written while the process is on its way out, so a failure
    here must not hide the original reason for exiting. Each destination is
    tried independently and failures are returned, not raised.

    Args:
        marker: The marker to write.
        storage: Checkpoint storage; the marker goes under ``prefix``.
        prefix: The run's folder in storage.
        local_dir: A local folder to also write it to (``/kaggle/working`` on Kaggle).

    Returns:
        Descriptions of the destinations that failed (empty when all worked).
    """
    data = (json.dumps(marker.model_dump(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    failures = []
    if local_dir is not None:
        try:
            local_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(local_dir / MARKER_NAME, data)
        except OSError as exc:
            failures.append(f"local {local_dir}: {exc}")
    if storage is not None:
        try:
            with tempfile.TemporaryDirectory(prefix="k2m-marker-") as tmp:
                path = Path(tmp) / MARKER_NAME
                path.write_bytes(data)
                storage.put_file(path, marker_key(prefix))
                storage.commit()
        except (StorageError, OSError) as exc:
            failures.append(f"storage {marker_key(prefix)}: {exc}")
    return failures


def read_marker(storage: Storage, prefix: str = "") -> RunMarker | None:
    """Read a run's marker from storage.

    Args:
        storage: Checkpoint storage.
        prefix: The run's folder in storage.

    Returns:
        The marker, or ``None`` if the run has none (it is still running, or
        died without writing one).

    Raises:
        CheckpointError: If a marker exists but cannot be read or parsed.
    """
    key = marker_key(prefix)
    if not storage.exists(key):
        return None
    with tempfile.TemporaryDirectory(prefix="k2m-marker-") as tmp:
        path = Path(tmp) / MARKER_NAME
        try:
            storage.get_file(key, path)
            return RunMarker.model_validate_json(path.read_bytes())
        except (StorageError, ValidationError, ValueError) as exc:
            raise CheckpointError(f"cannot read run marker {key}: {exc}") from exc


def clear_marker(storage: Storage, prefix: str = "") -> None:
    """Delete a run's marker, so a resumed run is not mistaken for an ended one."""
    storage.delete(marker_key(prefix))
    storage.commit()
