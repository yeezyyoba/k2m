"""A small progress file the controller can read while training runs.

Kaggle's status only says "running" (and can skip states entirely; spike 1), so
the controller learns progress from ``heartbeat.json`` in the run's storage
folder: the latest step, metrics and time. A heartbeat that stops changing for
too long also tells the controller a run is stuck.

Writes are throttled (once a minute by default) because each one is an upload,
and failures are logged, never raised: a missed heartbeat must not stop training.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from k2m.errors import StorageError
from k2m.runtime.detect import Platform
from k2m.storage.base import Storage

logger = logging.getLogger(__name__)

#: File name of the heartbeat in the run's storage folder.
HEARTBEAT_NAME = "heartbeat.json"


class Heartbeat:
    """Write the run's progress to storage, at most once per ``every_seconds``.

    Args:
        storage: Checkpoint storage.
        prefix: The run's folder in storage.
        platform: Where the run is, recorded in each beat.
        every_seconds: Minimum time between writes.
        clock: Monotonic clock for throttling; tests pass a fake.
    """

    def __init__(
        self,
        storage: Storage,
        *,
        prefix: str = "",
        platform: Platform = "local",
        every_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Prepare to beat; nothing is written until :meth:`beat`."""
        self.storage = storage
        self.key = f"{prefix}/{HEARTBEAT_NAME}" if prefix else HEARTBEAT_NAME
        self.platform = platform
        self.every_seconds = every_seconds
        self._clock = clock
        self._last: float | None = None
        self.written = 0

    def beat(
        self, step: int, *, metrics: dict[str, float] | None = None, force: bool = False
    ) -> bool:
        """Write the current progress if enough time has passed (or ``force``).

        Args:
            step: Steps completed.
            metrics: Latest metrics, e.g. ``{"loss": 0.3}``.
            force: Write even if the last beat was recent (used at the end of a run).

        Returns:
            Whether a heartbeat was written.
        """
        now = self._clock()
        if not force and self._last is not None and now - self._last < self.every_seconds:
            return False
        payload = {
            "step": step,
            "metrics": dict(metrics or {}),
            "platform": self.platform,
            "updated_unix": time.time(),
        }
        try:
            with tempfile.TemporaryDirectory(prefix="k2m-heartbeat-") as tmp:
                path = Path(tmp) / HEARTBEAT_NAME
                path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
                self.storage.put_file(path, self.key)
                self.storage.commit()
        except (StorageError, OSError) as exc:
            logger.warning("could not write heartbeat (training continues): %s", exc)
            return False
        self._last = now
        self.written += 1
        return True
