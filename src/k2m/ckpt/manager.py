"""The :class:`Checkpointer`: the one object a training script uses to save and resume.

Typical use::

    ckpt = Checkpointer("checkpoints", every_steps=500, keep_last=3)
    info = ckpt.resume_or_start(model=model, optimizer=opt, scheduler=sched, sampler=sampler)

    step = info.step
    for epoch in range(info.epoch, epochs):
        sampler.set_epoch(epoch)
        for batch in loader:
            ...  # forward, backward, optimizer.step()
            step += 1
            if ckpt.should_save(step):
                ckpt.save(step=step, epoch=epoch, samples_in_epoch=..., metrics={"loss": loss})

Checkpoints are kept in a :class:`~k2m.storage.base.Storage` backend, one
folder per checkpoint (here with ``prefix="mnist-demo"``)::

    mnist-demo/
        step-0000000500/  state.pt  manifest.json
        step-0000001000/  state.pt  manifest.json

Passing a path instead of a storage uses a local folder. Each file is first
written to a local scratch folder (crash-safe, see :mod:`k2m.ckpt.io`), then
uploaded: ``state.pt`` first, ``manifest.json`` last, so a checkpoint whose
upload was interrupted has no manifest and is ignored.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from torch.utils.data import DataLoader

from k2m.ckpt.catalog import complete_checkpoints, files_by_step, folder_key, folder_name
from k2m.ckpt.io import load_checkpoint, save_checkpoint
from k2m.ckpt.manifest import MANIFEST_NAME, STATE_NAME, Manifest, write_manifest
from k2m.ckpt.retention import plan_deletions
from k2m.ckpt.sampler import ResumableSampler
from k2m.ckpt.state import Stateful, capture_state, restore_state
from k2m.errors import CheckpointError, StorageError
from k2m.storage.base import Storage, validate_key
from k2m.storage.local import LocalStorage

logger = logging.getLogger(__name__)


def check_loader(loader: DataLoader[Any]) -> bool:
    """Warn if a DataLoader will make resumed runs differ from uninterrupted ones.

    Each time a ``DataLoader`` starts iterating, it draws a number to seed its
    worker processes. Without its own ``generator``, it draws from PyTorch's
    global random generator. An uninterrupted run starts iterating once per
    epoch, but a resumed run also starts once mid-epoch, so it draws one extra
    number and every later dropout mask and random augmentation changes.
    Giving the loader its own generator, ``DataLoader(...,
    generator=torch.Generator())``, leaves the global generator alone.

    Args:
        loader: The training data loader.

    Returns:
        ``True`` if the loader has its own generator, ``False`` (after logging
        a warning) if it does not.
    """
    if loader.generator is not None:
        return True
    logger.warning(
        "the DataLoader has no generator of its own, so resuming changes the random "
        "numbers used after the resume point (dropout, augmentation). For exact "
        "resumes, create it with DataLoader(..., generator=torch.Generator())."
    )
    return False


@dataclass(frozen=True)
class ResumeInfo:
    """Where training should continue from.

    Attributes:
        resumed: ``True`` if a checkpoint was loaded, ``False`` for a fresh start.
        step: Optimizer steps already completed (0 on a fresh start).
        epoch: Epoch to continue.
        samples_in_epoch: Samples of that epoch already used.
        metrics: Metrics saved with the checkpoint.
        extra: The ``extra`` state saved with the checkpoint.
        checkpoint: Storage key of the loaded checkpoint's folder, e.g.
            ``"mnist-demo/step-0000000500"``, or ``None``.
    """

    resumed: bool
    step: int = 0
    epoch: int = 0
    samples_in_epoch: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    checkpoint: str | None = None


@dataclass
class _Tracked:
    """The live training objects registered by :meth:`Checkpointer.resume_or_start`."""

    model: torch.nn.Module
    optimizer: Stateful | None
    scheduler: Stateful | None
    scaler: Stateful | None
    sampler: ResumableSampler | None


class Checkpointer:
    """Save and resume the full training state in a checkpoint storage.

    Args:
        storage: Where checkpoints live: any :class:`~k2m.storage.base.Storage`,
            or a folder path, which means a :class:`~k2m.storage.local.LocalStorage`.
        prefix: Folder inside the storage for this run's checkpoints, usually
            the run name. Empty means the storage's top level.
        every_steps: :meth:`should_save` returns ``True`` every this many steps.
        keep_last: Number of most recent complete checkpoints to keep.
        platform: Recorded in each manifest: ``kaggle``, ``modal`` or ``local``.
            Phase 5 fills this in automatically.
        scratch: Local folder for writing files before upload and after
            download. Defaults to a new temporary folder.

    Raises:
        ValueError: If ``every_steps`` or ``keep_last`` is less than 1.
    """

    def __init__(
        self,
        storage: Storage | Path | str,
        *,
        prefix: str = "",
        every_steps: int = 500,
        keep_last: int = 3,
        platform: Literal["kaggle", "modal", "local"] = "local",
        scratch: Path | None = None,
    ) -> None:
        """Set up the storage; nothing is loaded until :meth:`resume_or_start`."""
        if every_steps < 1:
            raise ValueError(f"every_steps must be at least 1, got {every_steps}")
        if keep_last < 1:
            raise ValueError(f"keep_last must be at least 1, got {keep_last}")
        self.storage: Storage = (
            LocalStorage(storage) if isinstance(storage, (str, Path)) else storage
        )
        self.prefix = validate_key(prefix, allow_empty=True)
        self.every_steps = every_steps
        self.keep_last = keep_last
        self.platform = platform
        self.scratch = scratch or Path(tempfile.mkdtemp(prefix="k2m-scratch-"))
        self.scratch.mkdir(parents=True, exist_ok=True)
        self._tracked: _Tracked | None = None
        #: Steps of damaged checkpoints. They do not count towards ``keep_last``.
        self._unusable: set[int] = set()

    # ----------------------------------------------------------------- finding
    def _folder_key(self, step: int) -> str:
        """Storage key of the folder for ``step``, e.g. ``"mnist-demo/step-0000000500"``."""
        return folder_key(self.prefix, step)

    def complete_checkpoints(self) -> list[tuple[Manifest, str]]:
        """Every complete checkpoint of this run, oldest first.

        See :func:`k2m.ckpt.catalog.complete_checkpoints`.
        """
        return complete_checkpoints(self.storage, self.prefix, self.scratch)

    def latest(self) -> tuple[Manifest, str] | None:
        """Return the newest complete checkpoint, or ``None`` if there is none."""
        complete = self.complete_checkpoints()
        return complete[-1] if complete else None

    # ---------------------------------------------------------------- resuming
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
        """Load the newest usable checkpoint into the given objects, or start fresh.

        The objects are also remembered, so later calls to :meth:`save` only
        need the step and metrics. Checkpoints are tried newest first; one that
        fails to load (for example a damaged file) is skipped with a warning
        and the previous one is tried.

        If there are checkpoints but none of them loads, this is an error, not a
        fresh start: usually the model was changed, and training again from the
        beginning would silently give up everything done so far.

        Args:
            model: The model to train.
            optimizer: Its optimizer, if any.
            scheduler: Its learning-rate scheduler, if any.
            scaler: Its mixed-precision gradient scaler, if any.
            sampler: A :class:`ResumableSampler`, moved to the saved position.
            loader: The training ``DataLoader``, only checked, never saved.
                If it has no ``generator`` of its own, a warning explains why
                the resumed run will not match an uninterrupted one exactly
                (see :func:`check_loader`).

        Returns:
            Where training should continue from.

        Raises:
            CheckpointError: If there are checkpoints but none can be loaded.
            StorageError: If storage cannot be read.
        """
        if loader is not None:
            check_loader(loader)
        problem: Exception | None = None
        self._tracked = _Tracked(model, optimizer, scheduler, scaler, sampler)
        for manifest, key in reversed(self.complete_checkpoints()):
            path = self.scratch / folder_name(manifest.step) / manifest.state_file
            try:
                self.storage.get_file(f"{key}/{manifest.state_file}", path)
                state = load_checkpoint(path, expected_sha256=manifest.sha256)
                extra = restore_state(
                    state, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler
                )
            except (CheckpointError, ValueError, RuntimeError, KeyError) as exc:
                logger.warning("skipping checkpoint %s: %s", key, exc)
                self._unusable.add(manifest.step)
                problem = problem or exc  # the newest one's problem says the most
                continue
            finally:
                path.unlink(missing_ok=True)  # the state is in memory now; free the disk
            if sampler is not None:
                sampler.resume(manifest.epoch, manifest.samples_in_epoch)
            logger.info("resumed from %s (step %d)", key, manifest.step)
            return ResumeInfo(
                resumed=True,
                step=manifest.step,
                epoch=manifest.epoch,
                samples_in_epoch=manifest.samples_in_epoch,
                metrics=dict(manifest.metrics),
                extra=extra,
                checkpoint=key,
            )
        if problem is not None:
            raise CheckpointError(
                f"none of the checkpoints under {self.prefix or '/'!r} can be loaded: {problem}",
                hint="If you changed the model or the optimizer, change run_name to train it from "
                "the beginning, or undo the change to continue this run.",
            )
        logger.info("no usable checkpoint under %r; starting from scratch", self.prefix or "/")
        return ResumeInfo(resumed=False)

    # ------------------------------------------------------------------ saving
    def should_save(self, step: int) -> bool:
        """Whether a checkpoint is due after ``step`` optimizer steps."""
        return step > 0 and step % self.every_steps == 0

    def save(
        self,
        *,
        step: int,
        epoch: int = 0,
        samples_in_epoch: int = 0,
        metrics: dict[str, float] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        """Save a checkpoint of the objects registered by :meth:`resume_or_start`.

        Order of writes: any stored manifest for this step is deleted first (so
        a re-save is never mistaken for complete half-way), then ``state.pt`` is
        written locally and uploaded, then the manifest. The storage is
        committed, then old and leftover checkpoints are pruned.

        Args:
            step: Optimizer steps completed.
            epoch: Epoch in progress.
            samples_in_epoch: Samples of that epoch the training loop has
                actually trained on (see :mod:`k2m.ckpt.sampler` for why the
                loop, not the sampler, reports this).
            metrics: Numbers to record, e.g. ``{"loss": 0.31}``.
            extra: Extra state to save and get back from :meth:`resume_or_start`.

        Returns:
            The storage key of the checkpoint's folder.

        Raises:
            CheckpointError: If :meth:`resume_or_start` was not called first,
                or the state cannot be written.
            StorageError: If uploading fails after retries.
        """
        if self._tracked is None:
            raise CheckpointError(
                "save() was called before resume_or_start()",
                hint="call ckpt.resume_or_start(model=..., optimizer=...) once before training",
            )
        tracked = self._tracked
        key = self._folder_key(step)
        local = self.scratch / folder_name(step)
        self.storage.delete(f"{key}/{MANIFEST_NAME}")  # mark incomplete before rewriting

        state = capture_state(
            model=tracked.model,
            optimizer=tracked.optimizer,
            scheduler=tracked.scheduler,
            scaler=tracked.scaler,
            extra=extra,
        )
        try:
            info = save_checkpoint(state, local / STATE_NAME)
            write_manifest(
                Manifest(
                    step=step,
                    epoch=epoch,
                    samples_in_epoch=samples_in_epoch,
                    platform=self.platform,
                    size_bytes=info.size_bytes,
                    sha256=info.sha256,
                    metrics=dict(metrics or {}),
                ),
                local,
            )
            self.storage.put_file(local / STATE_NAME, f"{key}/{STATE_NAME}")
            self.storage.put_file(local / MANIFEST_NAME, f"{key}/{MANIFEST_NAME}")
            self.storage.commit()
        finally:
            shutil.rmtree(local, ignore_errors=True)  # uploaded (or failed): free the disk
        logger.info("saved checkpoint %s", key)
        self._unusable.discard(step)  # replaced by a good one
        try:
            self.prune()
        except (StorageError, OSError) as exc:  # the checkpoint itself is safe
            logger.warning("could not delete old checkpoints: %s", exc)
        return key

    def prune(self, *, in_progress: int | None = None) -> list[int]:
        """Delete old complete checkpoints beyond ``keep_last`` and incomplete leftovers.

        Args:
            in_progress: Step of a checkpoint being written, which is never deleted.

        Returns:
            The steps whose folders were deleted.
        """
        files = files_by_step(self.storage, self.prefix)
        complete = {manifest.step for manifest, _ in self.complete_checkpoints()}
        incomplete = set(files) - complete
        complete -= self._unusable
        doomed = plan_deletions(
            complete, incomplete, keep_last=self.keep_last, in_progress=in_progress
        )
        for step in doomed:
            key = self._folder_key(step)
            # The manifest goes first, so a partly deleted checkpoint is never "complete".
            for name in sorted(files[step], key=lambda n: n != MANIFEST_NAME):
                self.storage.delete(f"{key}/{name}")
        if doomed:
            self.storage.commit()
            logger.info("deleted old checkpoints: %s", ", ".join(map(str, doomed)))
        return doomed
