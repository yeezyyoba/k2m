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
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from torch.utils.data import DataLoader

from k2m.ckpt.io import load_checkpoint, save_checkpoint
from k2m.ckpt.manifest import MANIFEST_NAME, STATE_NAME, Manifest, read_manifest, write_manifest
from k2m.ckpt.retention import plan_deletions
from k2m.ckpt.sampler import ResumableSampler
from k2m.ckpt.state import Stateful, capture_state, restore_state
from k2m.errors import CheckpointError, StorageError
from k2m.storage.base import Storage, validate_key
from k2m.storage.local import LocalStorage

logger = logging.getLogger(__name__)

#: Prefix of checkpoint folder names. The step is zero-padded to 10 digits so
#: folders sort by step even in plain alphabetical listings.
FOLDER_PREFIX = "step-"


def folder_name(step: int) -> str:
    """Return the folder name for a step, e.g. ``step-0000001500``."""
    return f"{FOLDER_PREFIX}{step:010d}"


def parse_step(name: str) -> int | None:
    """Return the step encoded in a folder name, or ``None`` if it is not a checkpoint folder."""
    if not name.startswith(FOLDER_PREFIX):
        return None
    digits = name[len(FOLDER_PREFIX) :]
    return int(digits) if digits.isdigit() else None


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

    # ----------------------------------------------------------------- finding
    def _folder_key(self, step: int) -> str:
        """Storage key of the folder for ``step``, e.g. ``"mnist-demo/step-0000000500"``."""
        return "/".join(part for part in (self.prefix, folder_name(step)) if part)

    def _files_by_step(self) -> dict[int, set[str]]:
        """Group the stored files of this run by checkpoint step: ``{step: {file names}}``."""
        groups: dict[int, set[str]] = defaultdict(set)
        start = len(self.prefix) + 1 if self.prefix else 0
        for key in self.storage.list(self.prefix):
            parts = key[start:].split("/")
            step = parse_step(parts[0])
            if step is not None and len(parts) == 2:
                groups[step].add(parts[1])
        return dict(groups)

    def complete_checkpoints(self) -> list[tuple[Manifest, str]]:
        """Return every complete checkpoint of this run, oldest first.

        A checkpoint is complete when its folder has a valid manifest for the
        same step and its state file is present. The checksum is verified
        later, when the state file is downloaded and loaded.

        Returns:
            ``(manifest, folder key)`` pairs sorted by step.
        """
        found = []
        for step, names in sorted(self._files_by_step().items()):
            if MANIFEST_NAME not in names:
                continue
            folder_key = self._folder_key(step)
            local = self.scratch / folder_name(step)
            try:
                self.storage.get_file(f"{folder_key}/{MANIFEST_NAME}", local / MANIFEST_NAME)
                manifest = read_manifest(local)
            except (CheckpointError, StorageError) as exc:
                logger.warning("ignoring checkpoint %s: %s", folder_key, exc)
                continue
            if manifest.step == step and manifest.state_file in names:
                found.append((manifest, folder_key))
        return found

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
        """
        if loader is not None:
            check_loader(loader)
        self._tracked = _Tracked(model, optimizer, scheduler, scaler, sampler)
        for manifest, folder_key in reversed(self.complete_checkpoints()):
            path = self.scratch / folder_name(manifest.step) / manifest.state_file
            try:
                self.storage.get_file(f"{folder_key}/{manifest.state_file}", path)
                state = load_checkpoint(path, expected_sha256=manifest.sha256)
                extra = restore_state(
                    state, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler
                )
            except (CheckpointError, StorageError, ValueError, RuntimeError, KeyError) as exc:
                logger.warning("skipping checkpoint %s: %s", folder_key, exc)
                continue
            finally:
                path.unlink(missing_ok=True)  # the state is in memory now; free the disk
            if sampler is not None:
                sampler.resume(manifest.epoch, manifest.samples_in_epoch)
            logger.info("resumed from %s (step %d)", folder_key, manifest.step)
            return ResumeInfo(
                resumed=True,
                step=manifest.step,
                epoch=manifest.epoch,
                samples_in_epoch=manifest.samples_in_epoch,
                metrics=dict(manifest.metrics),
                extra=extra,
                checkpoint=folder_key,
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
        folder_key = self._folder_key(step)
        local = self.scratch / folder_name(step)
        self.storage.delete(f"{folder_key}/{MANIFEST_NAME}")  # mark incomplete before rewriting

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
            self.storage.put_file(local / STATE_NAME, f"{folder_key}/{STATE_NAME}")
            self.storage.put_file(local / MANIFEST_NAME, f"{folder_key}/{MANIFEST_NAME}")
            self.storage.commit()
        finally:
            shutil.rmtree(local, ignore_errors=True)  # uploaded (or failed): free the disk
        logger.info("saved checkpoint %s", folder_key)
        self.prune()
        return folder_key

    def prune(self, *, in_progress: int | None = None) -> list[int]:
        """Delete old complete checkpoints beyond ``keep_last`` and incomplete leftovers.

        Args:
            in_progress: Step of a checkpoint being written, which is never deleted.

        Returns:
            The steps whose folders were deleted.
        """
        files = self._files_by_step()
        complete = {manifest.step for manifest, _ in self.complete_checkpoints()}
        incomplete = set(files) - complete
        doomed = plan_deletions(
            complete, incomplete, keep_last=self.keep_last, in_progress=in_progress
        )
        for step in doomed:
            folder_key = self._folder_key(step)
            # The manifest goes first, so a partly deleted checkpoint is never "complete".
            for name in sorted(files[step], key=lambda n: n != MANIFEST_NAME):
                self.storage.delete(f"{folder_key}/{name}")
        if doomed:
            self.storage.commit()
            logger.info("deleted old checkpoints: %s", ", ".join(map(str, doomed)))
        return doomed
