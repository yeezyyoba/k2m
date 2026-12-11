"""Write checkpoint files so a crash never leaves a half-written file behind, and load them safely.

**Crash safety.** A checkpoint is first written to a temporary file in the same
folder, flushed to disk with ``fsync``, then renamed over the final name with
:func:`os.replace`. A rename within one file system is atomic, so readers see
either the old file or the complete new one, never a partial write, even if
the process is killed mid-save (as Kaggle does at its time limit; see spike 5).

**Safe loading.** Checkpoints are read back from shared storage, so they are
loaded with ``torch.load(weights_only=True)``, which refuses to run code hidden
in a tampered file (see ADR-0004).
"""

from __future__ import annotations

import hashlib
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from k2m.errors import CheckpointError

#: Read files in 1 MiB chunks when hashing, so large checkpoints never need to
#: fit in memory twice.
_HASH_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class FileInfo:
    """Size and checksum of a file that was just written.

    Attributes:
        size_bytes: File size in bytes.
        sha256: Hex SHA-256 of the file contents.
    """

    size_bytes: int
    sha256: str


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 of a file, reading it in chunks.

    Args:
        path: File to hash.

    Returns:
        The 64-character lowercase hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so the file is either fully written or untouched.

    Args:
        path: Destination file. Its folder must exist.
        data: Bytes to write.
    """
    tmp = _temp_path(path)
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)  # atomic rename within one file system
    finally:
        tmp.unlink(missing_ok=True)  # only still there if something failed
    _fsync_dir(path.parent)


def save_checkpoint(state: dict[str, Any], path: Path) -> FileInfo:
    """Save a training state to ``path`` atomically and return its size and checksum.

    Args:
        state: The dict from :func:`k2m.ckpt.state.capture_state`.
        path: Destination file, conventionally ``state.pt``. Parent folders are
            created if needed.

    Returns:
        The size and SHA-256 of the written file, recorded in the manifest.

    Raises:
        CheckpointError: If the state cannot be serialised or the disk write
            fails. Any partial temporary file is removed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    try:
        with tmp.open("wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)  # atomic rename within one file system
    # Unsaveable objects (lambdas, local classes, open files) raise any of these,
    # depending on the object and the Python version.
    except (OSError, RuntimeError, pickle.PicklingError, TypeError, AttributeError) as exc:
        raise CheckpointError(
            f"could not save checkpoint to {path}: {exc}",
            hint="check free disk space, and that `extra` state holds only tensors, "
            "numbers, strings, lists and dicts",
        ) from exc
    finally:
        tmp.unlink(missing_ok=True)
    _fsync_dir(path.parent)
    return FileInfo(size_bytes=path.stat().st_size, sha256=file_sha256(path))


def load_checkpoint(path: Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    """Load a training state saved by :func:`save_checkpoint`.

    Tensors are loaded onto the CPU; :func:`k2m.ckpt.state.restore_state` moves
    them to the right device. This also lets a checkpoint saved on a GPU be
    opened on a machine without one.

    Args:
        path: The checkpoint file.
        expected_sha256: If given, the file's checksum must match it, which
            catches files damaged in storage or transfer.

    Returns:
        The saved state dict.

    Raises:
        CheckpointError: If the file is missing, its checksum does not match,
            it is not a valid checkpoint, or it contains objects that are not
            safe to load.
    """
    if not path.is_file():
        raise CheckpointError(f"checkpoint file not found: {path}")
    if expected_sha256 is not None:
        actual = file_sha256(path)
        if actual != expected_sha256:
            raise CheckpointError(
                f"checkpoint {path} is corrupted: checksum {actual[:12]}... does not match "
                f"the manifest's {expected_sha256[:12]}...",
                hint="k2m will fall back to the previous checkpoint",
            )
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise CheckpointError(
            f"checkpoint {path} contains objects that are not safe to load: {exc}",
            hint="only tensors, numbers, strings, lists and dicts may be saved in a checkpoint",
        ) from exc
    except (RuntimeError, EOFError, OSError) as exc:
        raise CheckpointError(f"checkpoint {path} is not a valid checkpoint file: {exc}") from exc
    if not isinstance(state, dict):
        raise CheckpointError(f"checkpoint {path} does not contain a state dict")
    return state


def _temp_path(path: Path) -> Path:
    """Hidden temporary name next to ``path``, unique per process."""
    return path.with_name(f".{path.name}.tmp-{os.getpid()}")


def _fsync_dir(folder: Path) -> None:
    """Flush a folder's entry list to disk so a completed rename survives a crash.

    Opening a directory is not possible on Windows; the rename is still atomic
    there, only its durability after a power cut is weaker.
    """
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:  # pragma: no cover - Windows
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
