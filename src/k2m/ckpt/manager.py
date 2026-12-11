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

Layout on disk, one folder per checkpoint::

    checkpoints/
        step-0000000500/  state.pt  manifest.json
        step-0000001000/  state.pt  manifest.json

In Phase 4 the folder becomes a storage backend (Modal Volume, Hugging Face
Hub) behind the same interface.
"""

from __future__ import annotations

import logging
import shutil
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
from k2m.errors import CheckpointError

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
        checkpoint: Folder of the loaded checkpoint, or ``None``.
    """

    resumed: bool
    step: int = 0
    epoch: int = 0
    samples_in_epoch: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    checkpoint: Path | None = None


@dataclass
class _Tracked:
    """The live training objects registered by :meth:`Checkpointer.resume_or_start`."""

    model: torch.nn.Module
    optimizer: Stateful | None
    scheduler: Stateful | None
    scaler: Stateful | None
    sampler: ResumableSampler | None


class Checkpointer:
    """Save and resume the full training state in a folder of checkpoints.

    Args:
        directory: Folder that holds the checkpoint folders. Created if missing.
        every_steps: :meth:`should_save` returns ``True`` every this many steps.
        keep_last: Number of most recent complete checkpoints to keep.
        platform: Recorded in each manifest: ``kaggle``, ``modal`` or ``local``.
            Phase 5 fills this in automatically.

    Raises:
        ValueError: If ``every_steps`` or ``keep_last`` is less than 1.
    """

    def __init__(
        self,
        directory: Path | str,
        *,
        every_steps: int = 500,
        keep_last: int = 3,
        platform: Literal["kaggle", "modal", "local"] = "local",
    ) -> None:
        """Set up the checkpoint folder; nothing is loaded until :meth:`resume_or_start`."""
        if every_steps < 1:
            raise ValueError(f"every_steps must be at least 1, got {every_steps}")
        if keep_last < 1:
            raise ValueError(f"keep_last must be at least 1, got {keep_last}")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.every_steps = every_steps
        self.keep_last = keep_last
        self.platform = platform
        self._tracked: _Tracked | None = None

    # ----------------------------------------------------------------- finding
    def complete_checkpoints(self) -> list[tuple[Manifest, Path]]:
        """Return every complete checkpoint, oldest first.

        A checkpoint is complete when its folder has a valid manifest and a
        state file of the recorded size. The checksum is verified later, when
        the file is actually loaded.

        Returns:
            ``(manifest, folder)`` pairs sorted by step.
        """
        found = []
        for step, folder in self._step_folders():
            try:
                manifest = read_manifest(folder)
            except CheckpointError:
                continue
            state = folder / manifest.state_file
            size_ok = state.is_file() and state.stat().st_size == manifest.size_bytes
            if manifest.step == step and size_ok:
                found.append((manifest, folder))
        return found

    def latest(self) -> tuple[Manifest, Path] | None:
        """Return the newest complete checkpoint, or ``None`` if there is none."""
        complete = self.complete_checkpoints()
        return complete[-1] if complete else None

    def _step_folders(self) -> list[tuple[int, Path]]:
        """All checkpoint-named folders as ``(step, path)``, oldest first."""
        folders = []
        for path in self.directory.iterdir():
            step = parse_step(path.name)
            if step is not None and path.is_dir():
                folders.append((step, path))
        return sorted(folders)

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
        for manifest, folder in reversed(self.complete_checkpoints()):
            try:
                path = folder / manifest.state_file
                state = load_checkpoint(path, expected_sha256=manifest.sha256)
                extra = restore_state(
                    state, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler
                )
            except (CheckpointError, ValueError, RuntimeError, KeyError) as exc:
                logger.warning("skipping checkpoint %s: %s", folder.name, exc)
                continue
            if sampler is not None:
                sampler.resume(manifest.epoch, manifest.samples_in_epoch)
            logger.info("resumed from %s (step %d)", folder.name, manifest.step)
            return ResumeInfo(
                resumed=True,
                step=manifest.step,
                epoch=manifest.epoch,
                samples_in_epoch=manifest.samples_in_epoch,
                metrics=dict(manifest.metrics),
                extra=extra,
                checkpoint=folder,
            )
        logger.info("no usable checkpoint in %s; starting from scratch", self.directory)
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
    ) -> Path:
        """Save a checkpoint of the objects registered by :meth:`resume_or_start`.

        Order of writes: any old manifest for this step is removed first (so a
        re-save is never mistaken for complete half-way), then ``state.pt``,
        then the new manifest. Old and leftover checkpoints are pruned last.

        Args:
            step: Optimizer steps completed.
            epoch: Epoch in progress.
            samples_in_epoch: Samples of that epoch the training loop has
                actually trained on (see :mod:`k2m.ckpt.sampler` for why the
                loop, not the sampler, reports this).
            metrics: Numbers to record, e.g. ``{"loss": 0.31}``.
            extra: Extra state to save and get back from :meth:`resume_or_start`.

        Returns:
            The checkpoint folder.

        Raises:
            CheckpointError: If :meth:`resume_or_start` was not called first,
                or writing fails.
        """
        if self._tracked is None:
            raise CheckpointError(
                "save() was called before resume_or_start()",
                hint="call ckpt.resume_or_start(model=..., optimizer=...) once before training",
            )
        tracked = self._tracked
        folder = self.directory / folder_name(step)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / MANIFEST_NAME).unlink(missing_ok=True)  # mark incomplete before rewriting

        state = capture_state(
            model=tracked.model,
            optimizer=tracked.optimizer,
            scheduler=tracked.scheduler,
            scaler=tracked.scaler,
            extra=extra,
        )
        info = save_checkpoint(state, folder / STATE_NAME)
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
            folder,
        )
        logger.info("saved checkpoint %s", folder.name)
        self.prune(in_progress=None)
        return folder

    def prune(self, *, in_progress: int | None = None) -> list[int]:
        """Delete old complete checkpoints beyond ``keep_last`` and incomplete leftovers.

        Args:
            in_progress: Step of a checkpoint being written, which is never deleted.

        Returns:
            The steps whose folders were deleted.
        """
        complete = {manifest.step for manifest, _ in self.complete_checkpoints()}
        incomplete = {step for step, _ in self._step_folders() if step not in complete}
        doomed = plan_deletions(
            complete, incomplete, keep_last=self.keep_last, in_progress=in_progress
        )
        for step in doomed:
            shutil.rmtree(self.directory / folder_name(step), ignore_errors=True)
        if doomed:
            logger.info("deleted old checkpoints: %s", ", ".join(map(str, doomed)))
        return doomed
