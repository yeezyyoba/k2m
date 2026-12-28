"""Find the checkpoints of a run in storage, without needing PyTorch.

Your computer only has to *find* checkpoints (to decide where a run continues, or
to download one); opening them is the training script's work. So this module
reads folder names and manifests only, and ``k2m run`` works on a laptop without
PyTorch.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

from k2m.ckpt.manifest import MANIFEST_NAME, Manifest, read_manifest
from k2m.errors import CheckpointError, StorageError
from k2m.storage.base import Storage

logger = logging.getLogger(__name__)

#: Prefix of checkpoint folder names. The step is zero-padded to 10 digits so
#: folders sort by step even in plain alphabetical listings.
FOLDER_PREFIX = "step-"


def folder_name(step: int) -> str:
    """Return the folder name for a step, e.g. ``step-0000001500``."""
    return f"{FOLDER_PREFIX}{step:010d}"


def folder_key(prefix: str, step: int) -> str:
    """Storage key of the folder for ``step`` of the run ``prefix``.

    Example:
        >>> folder_key("mnist-demo", 500)
        'mnist-demo/step-0000000500'
    """
    return "/".join(part for part in (prefix, folder_name(step)) if part)


def parse_step(name: str) -> int | None:
    """Return the step encoded in a folder name, or ``None`` if it is not a checkpoint folder."""
    if not name.startswith(FOLDER_PREFIX):
        return None
    digits = name[len(FOLDER_PREFIX) :]
    return int(digits) if digits.isdigit() else None


def files_by_step(storage: Storage, prefix: str) -> dict[int, set[str]]:
    """Group a run's stored files by checkpoint step: ``{step: {file names}}``."""
    groups: dict[int, set[str]] = defaultdict(set)
    start = len(prefix) + 1 if prefix else 0
    for key in storage.list(prefix):
        parts = key[start:].split("/")
        step = parse_step(parts[0])
        if step is not None and len(parts) == 2:
            groups[step].add(parts[1])
    return dict(groups)


def complete_checkpoints(
    storage: Storage, prefix: str, scratch: Path
) -> list[tuple[Manifest, str]]:
    """Return every complete checkpoint of a run, oldest first.

    A checkpoint is complete when its folder has a valid manifest for the same
    step and its state file is present. The checksum is verified later, when the
    state file is downloaded.

    Args:
        storage: Checkpoint storage.
        prefix: The run's folder in it.
        scratch: Local folder for the manifests.

    Returns:
        ``(manifest, folder key)`` pairs sorted by step.

    Raises:
        StorageError: If storage cannot be read. It must not look like "no
            checkpoints", or a run would start again from the beginning.
    """
    found = []
    for step, names in sorted(files_by_step(storage, prefix).items()):
        if MANIFEST_NAME not in names:
            continue
        key = folder_key(prefix, step)
        local = scratch / folder_name(step)
        try:
            storage.get_file(f"{key}/{MANIFEST_NAME}", local / MANIFEST_NAME)
            manifest = read_manifest(local)
        except CheckpointError as exc:
            logger.warning("ignoring checkpoint %s: %s", key, exc)
            continue
        except StorageError:
            if storage.exists(f"{key}/{MANIFEST_NAME}"):
                raise  # it is there, but storage cannot be read: not the same as no checkpoint
            continue  # deleted since the listing, by a run that is still going
        if manifest.step == step and manifest.state_file in names:
            found.append((manifest, key))
    return found
