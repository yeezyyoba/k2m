"""The :class:`Session`: everything k2m does inside a training script, in one object.

A training script that uses k2m looks like this::

    from k2m.session import Session

    with Session.from_config("k2m.yaml") as session:
        info = session.resume_or_start(
            model=model, optimizer=optimizer, sampler=sampler, loader=loader
        )
        if session.already_finished:
            return  # a re-run of a finished run does nothing
        step = info.step
        for epoch in range(info.epoch, epochs):
            sampler.set_epoch(epoch)
            ...
            for batch in loader:
                ...  # forward, backward, optimizer.step()
                step += 1
                session.step(
                    step, epoch=epoch, samples_in_epoch=consumed, metrics={"loss": loss.item()}
                )
        session.finish(step=step, epoch=epochs)

What the session does on the script's behalf:

* **Resumes** from the newest valid checkpoint in the configured storage.
* **Saves** every ``checkpoint.every_steps`` steps and writes a **heartbeat**.
* **Stops in time**: when the platform's time budget is nearly used up, or a stop
  signal (SIGTERM, Ctrl+C) arrives, it saves at the end of the current step,
  writes the ``k2m_exit.json`` marker and exits with code 75 or 76, so the
  controller hands the run off (ADR-0002).
* **Records crashes**: if the training code raises, the marker records exit code
  1 and the error before the error propagates, so the controller reports it
  instead of retrying on Modal.
* **Gives way**: if a newer attempt has taken the run over (a Kaggle kernel that
  left the queue after k2m moved to Modal), it exits with code 77 and writes
  nothing (:mod:`k2m.runtime.owner`).
* **Finishes cleanly**: :meth:`finish` saves a final checkpoint and writes a
  success marker, so running the script again reports the run as complete.
"""

from __future__ import annotations

import logging
import os
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any

import torch
from torch.utils.data import DataLoader

from k2m.ckpt.manager import Checkpointer, ResumeInfo
from k2m.ckpt.sampler import ResumableSampler
from k2m.ckpt.state import Stateful
from k2m.config.loader import CONFIG_FILENAME, load_config
from k2m.config.models import K2mConfig
from k2m.errors import CheckpointError, K2mError, StorageError
from k2m.exitcodes import ExitCode
from k2m.runtime.detect import Platform, detect_platform
from k2m.runtime.guard import TimeGuard
from k2m.runtime.heartbeat import Heartbeat
from k2m.runtime.marker import RunMarker, clear_marker, read_marker, write_marker
from k2m.runtime.owner import ATTEMPT_ENV, Ownership, check_ownership
from k2m.runtime.signals import StopRequest
from k2m.storage.base import Storage
from k2m.storage.factory import make_storage

logger = logging.getLogger(__name__)

#: After a failed periodic save, try again this many seconds later.
SAVE_RETRY_SECONDS = 60.0

#: Training goes on without a working save for this long, then stops with the error.
SAVE_OUTAGE_SECONDS = 1800.0

#: Folder on Kaggle whose contents come back with ``kaggle kernels output``;
#: the marker is copied there as a fallback (ADR-0002).
KAGGLE_WORKING = Path("/kaggle/working")
#: Environment variable that replaces :data:`KAGGLE_WORKING`; k2m's Kaggle entry
#: code sets it, and tests use it to run the Kaggle path on any machine.
KAGGLE_WORKING_ENV = "K2M_KAGGLE_WORKING"
#: Environment variable with this run's time budget in seconds, replacing the one
#: in ``k2m.yaml``. k2m's Modal code sets it to what the spending cap and the time
#: already used leave over (ADR-0008).
TIME_BUDGET_ENV = "K2M_TIME_BUDGET_SECONDS"


class Session:
    """Runs a training script's checkpointing, time budget, heartbeat and exit marker.

    Most scripts create it with :meth:`from_config`. The constructor is for
    tests and custom setups.

    Args:
        checkpointer: Saves and restores the training state.
        guard: Decides when the time budget is nearly used up.
        platform: Where the run is.
        heartbeat: Writes progress for the controller, or ``None`` for none.
        marker_dir: Local folder that also receives the exit marker
            (``/kaggle/working`` on Kaggle), or ``None``.
        clock: Monotonic clock used to time steps and saves; tests pass a fake.
        attempt_id: This attempt's ID (see :mod:`k2m.runtime.owner`), or ``None``
            for a script started by hand, which is never superseded.
    """

    def __init__(
        self,
        checkpointer: Checkpointer,
        *,
        guard: TimeGuard,
        platform: Platform = "local",
        heartbeat: Heartbeat | None = None,
        marker_dir: Path | None = None,
        clock: Any = time.monotonic,
        attempt_id: str | None = None,
    ) -> None:
        """Wire the parts together; nothing happens until :meth:`resume_or_start`."""
        self.checkpointer = checkpointer
        self.guard = guard
        self.platform = platform
        self.heartbeat = heartbeat
        self.marker_dir = marker_dir
        self._clock = clock
        self.attempt_id = attempt_id
        self._stop = StopRequest()
        self._last_step_time: float | None = None
        self._last_saved_step: int | None = None
        self._saves_fail_since: float | None = None
        self._next_save_try = 0.0
        self.already_finished = False
        self.finished = False

    @classmethod
    def from_config(
        cls,
        path: Path | str | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        storage: Storage | None = None,
    ) -> Session:
        """Build a session from a ``k2m.yaml`` for the platform this process runs on.

        Args:
            path: The config file. Defaults to ``K2M_CONFIG`` (set by k2m when it
                runs the script on Kaggle or Modal), then ``k2m.yaml`` in the
                current folder.
            environ: Environment variables for platform detection; defaults to
                ``os.environ``.
            storage: Use this storage instead of the one in the config (tests).

        Returns:
            A session ready for :meth:`resume_or_start`.
        """
        if path is None:
            env = os.environ if environ is None else environ
            path = env.get("K2M_CONFIG", CONFIG_FILENAME)
        config = load_config(path)
        return cls.for_config(config, environ=environ, storage=storage)

    @classmethod
    def for_config(
        cls,
        config: K2mConfig,
        *,
        environ: Mapping[str, str] | None = None,
        storage: Storage | None = None,
    ) -> Session:
        """Like :meth:`from_config`, for an already loaded configuration."""
        platform = detect_platform(environ)
        budget = {
            "kaggle": config.kaggle.time_budget_hours,
            "modal": config.modal.time_budget_hours,
            "local": None,
        }[platform]
        margin = config.checkpoint.safety_margin_seconds
        limit = (os.environ if environ is None else environ).get(TIME_BUDGET_ENV)
        if limit:
            guard = TimeGuard(float(limit), margin_seconds=margin)
        else:
            guard = TimeGuard.for_platform(platform, budget_hours=budget, margin_seconds=margin)
        store = storage if storage is not None else make_storage(config.storage, environ=environ)
        checkpointer = Checkpointer(
            store,
            prefix=config.run_name,
            every_steps=config.checkpoint.every_steps,
            keep_last=config.checkpoint.keep_last,
            platform=platform,
        )
        heartbeat = Heartbeat(
            store,
            prefix=config.run_name,
            platform=platform,
            every_seconds=config.checkpoint.heartbeat_seconds,
        )
        env = os.environ if environ is None else environ
        working = Path(env.get(KAGGLE_WORKING_ENV, str(KAGGLE_WORKING)))
        marker_dir = working if platform == "kaggle" else None
        return cls(
            checkpointer,
            guard=guard,
            platform=platform,
            heartbeat=heartbeat,
            marker_dir=marker_dir,
            attempt_id=env.get(ATTEMPT_ENV) or None,
        )

    # ------------------------------------------------------------ lifecycle
    def __enter__(self) -> Session:
        """Start listening for stop signals."""
        self._stop.install()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Record a crash in the marker, then stop listening for signals.

        ``SystemExit`` raised by the session itself (budget reached, stopped)
        already wrote its marker and passes through. Any other exception from
        the training code is recorded with exit code 1 (or 76 for a second
        Ctrl+C) and then re-raised unchanged.
        """
        try:
            if exc is not None and not isinstance(exc, SystemExit):
                interrupted = isinstance(exc, KeyboardInterrupt)
                code = ExitCode.INTERRUPTED if interrupted else ExitCode.USER_ERROR
                summary = traceback.format_exception_only(exc_type, exc)[-1].strip()
                if isinstance(exc, K2mError):
                    summary = " ".join(filter(None, (exc.message, exc.hint)))
                self._write_marker(code, "interrupted" if interrupted else "error", summary)
        finally:
            self._stop.restore()

    # ------------------------------------------------------------- resuming
    def resume_or_start(
        self,
        *,
        model: torch.nn.Module,
        optimizer: Stateful | None = None,
        scheduler: Stateful | None = None,
        scaler: Stateful | None = None,
        sampler: ResumableSampler | None = None,
        loader: DataLoader[Any] | None = None,
    ) -> ResumeInfo:
        """Resume from the newest valid checkpoint, or start fresh.

        Also reads the run's marker. If it says the run already **finished**,
        :attr:`already_finished` is set and the training loop should be
        skipped. Any other marker (a handoff, a crash being retried) is cleared,
        because this run is now the live one.

        Args:
            model: The model to train.
            optimizer: Its optimizer, if any.
            scheduler: Its learning-rate scheduler, if any.
            scaler: Its mixed-precision gradient scaler, if any.
            sampler: A :class:`~k2m.ckpt.sampler.ResumableSampler`, if used.
            loader: The training ``DataLoader``, only checked for exact resumes.

        Returns:
            Where training should continue from.
        """
        ownership = self._ownership()
        info = self.checkpointer.resume_or_start(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            sampler=sampler,
            loader=loader,
        )
        storage, prefix = self.checkpointer.storage, self.checkpointer.prefix
        try:
            marker = read_marker(storage, prefix)
        except CheckpointError as exc:
            logger.warning("ignoring unreadable run marker: %s", exc)
            marker = None
        if marker is not None and marker.finished:
            self.already_finished = True
            self._last_saved_step = marker.step
            logger.info("run already finished at step %s; nothing to do", marker.step)
            # Record this run's ending too, so the controller sees a marker
            # written after it started (an older one is ignored as left over).
            self._write_marker(
                ExitCode.SUCCESS, "finished", f"already finished at step {marker.step}"
            )
            self._last_step_time = self._clock()
            return info
        if marker is not None:
            clear_marker(storage, prefix)
        self._last_saved_step = info.step if info.resumed else None
        if ownership is Ownership.STOP:  # asked to stop while still in Kaggle's queue
            self._write_marker(ExitCode.INTERRUPTED, "interrupted", "stopped before training")
            raise SystemExit(int(ExitCode.INTERRUPTED))
        self._last_step_time = self._clock()
        return info

    # ------------------------------------------------------------- training
    def step(
        self,
        step: int,
        *,
        epoch: int = 0,
        samples_in_epoch: int = 0,
        metrics: dict[str, float] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Call once after every optimizer step.

        Saves a checkpoint when one is due, writes the heartbeat, and stops the
        process if the time budget is nearly used up or a stop signal arrived:
        in that case it saves first (unless this step was just saved), writes
        the marker and raises ``SystemExit`` with code 75 (budget) or 76
        (signal). Do not catch that ``SystemExit``.

        If a periodic save fails because storage cannot be reached, training goes
        on and the save is tried again every minute. After half an hour without
        one, the error is raised: too much work would be at risk.

        Args:
            step: Optimizer steps completed so far.
            epoch: Epoch in progress.
            samples_in_epoch: Samples of that epoch already trained on.
            metrics: Latest metrics, recorded in checkpoints and the heartbeat.
            extra: Extra state to save with checkpoints.
        """
        now = self._clock()
        if self._last_step_time is not None:
            self.guard.record_step(now - self._last_step_time)
        self._last_step_time = now

        position = {"epoch": epoch, "samples_in_epoch": samples_in_epoch}
        overdue = self._saves_fail_since is not None and now >= self._next_save_try
        due = self.checkpointer.should_save(step) or overdue
        asked_to_stop = False
        if due or (self.heartbeat is not None and self.heartbeat.due):
            asked_to_stop = self._ownership() is Ownership.STOP
        if due:
            self._save_or_wait(step, metrics=metrics, extra=extra, **position)
        if self.heartbeat is not None:
            self.heartbeat.beat(step, metrics=metrics)

        if self._stop.requested or asked_to_stop:
            self._stop_now(step, ExitCode.INTERRUPTED, "interrupted", metrics, extra, position)
        if self.guard.should_stop():
            self._stop_now(
                step, ExitCode.BUDGET_REACHED, "budget_reached", metrics, extra, position
            )

    def finish(
        self,
        *,
        step: int,
        epoch: int = 0,
        samples_in_epoch: int = 0,
        metrics: dict[str, float] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Save a final checkpoint and mark the run as finished.

        Args:
            step: Total optimizer steps.
            epoch: Final epoch number (usually the number of epochs).
            samples_in_epoch: Usually 0 at the end of training.
            metrics: Final metrics.
            extra: Extra state to save.
        """
        self._ownership()
        if self._last_saved_step != step:
            self._save(
                step, epoch=epoch, samples_in_epoch=samples_in_epoch, metrics=metrics, extra=extra
            )
        if self.heartbeat is not None:
            self.heartbeat.beat(step, metrics=metrics, force=True)
        self._write_marker(ExitCode.SUCCESS, "finished", "")
        self.finished = True

    # -------------------------------------------------------------- helpers
    def _ownership(self) -> Ownership:
        """Check that no newer attempt has taken the run over; exit at once if one has.

        Raises:
            SystemExit: With code 77, having written nothing to storage.
        """
        storage, prefix = self.checkpointer.storage, self.checkpointer.prefix
        ownership = check_ownership(storage, prefix, self.attempt_id)
        if ownership is Ownership.SUPERSEDED:
            logger.warning(
                "a newer attempt has taken this run over; stopping without saving (exit code %d)",
                int(ExitCode.SUPERSEDED),
            )
            raise SystemExit(int(ExitCode.SUPERSEDED))
        return ownership

    def _save(self, step: int, **kwargs: Any) -> None:
        """Save a checkpoint and teach the guard how long saving takes."""
        started = self._clock()
        self.checkpointer.save(step=step, **kwargs)
        self.guard.record_save(self._clock() - started)
        self._last_saved_step = step
        self._saves_fail_since = None

    def _save_or_wait(self, step: int, **kwargs: Any) -> None:
        """A periodic save, which may fail for a while (see :meth:`step`).

        Raises:
            StorageError: If no save has worked for :data:`SAVE_OUTAGE_SECONDS`.
        """
        try:
            self._save(step, **kwargs)
        except (StorageError, OSError) as exc:
            now = self._clock()
            if self._saves_fail_since is None:
                self._saves_fail_since = now
            if now - self._saves_fail_since >= SAVE_OUTAGE_SECONDS:
                raise
            self._next_save_try = now + SAVE_RETRY_SECONDS
            logger.error("could not save at step %d (training continues): %s", step, exc)

    def _stop_now(
        self,
        step: int,
        code: ExitCode,
        reason: str,
        metrics: dict[str, float] | None,
        extra: dict[str, Any] | None,
        position: dict[str, int],
    ) -> None:
        """Save (unless just saved), write the marker and exit with ``code``.

        If this last save fails but an earlier one worked, the run still stops in
        an orderly way and continues from the earlier checkpoint.
        """
        if self._last_saved_step != step:
            try:
                self._save(step, metrics=metrics, extra=extra, **position)
            except (StorageError, OSError) as exc:
                if self._last_saved_step is None:
                    raise
                logger.error(
                    "could not save at step %d; the run continues from step %d: %s",
                    step,
                    self._last_saved_step,
                    exc,
                )
        if self.heartbeat is not None:
            self.heartbeat.beat(step, metrics=metrics, force=True)
        self._write_marker(code, reason, f"stopped after step {step}")
        logger.warning("stopping after step %d (%s); exit code %d", step, reason, int(code))
        raise SystemExit(int(code))

    def _write_marker(self, code: ExitCode, reason: str, message: str) -> None:
        """Write the exit marker everywhere it is needed, logging (not raising) failures."""
        marker = RunMarker(
            exit_code=int(code),
            reason=reason,
            step=self._last_saved_step,
            platform=self.platform,
            message=message,
        )
        storage, prefix = self.checkpointer.storage, self.checkpointer.prefix
        superseded = check_ownership(storage, prefix, self.attempt_id) is Ownership.SUPERSEDED
        failures = write_marker(
            marker,
            # A crash in a superseded attempt says nothing about the newer one.
            storage=None if superseded else storage,
            prefix=prefix,
            local_dir=self.marker_dir,
        )
        for failure in failures:
            logger.error("could not write the exit marker to %s", failure)
