"""Write files so a crash never leaves a half-written one behind, and hash them.

These helpers need nothing but the standard library. The controller, the ledger
and the marker use them on your computer, where PyTorch may not be installed.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

#: Read files in 1 MiB chunks when hashing, so large checkpoints never need to
#: fit in memory twice.
_HASH_CHUNK = 1024 * 1024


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
    tmp = temp_path(path)
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)  # atomic rename within one file system
    finally:
        tmp.unlink(missing_ok=True)  # only still there if something failed
    fsync_dir(path.parent)


def temp_path(path: Path) -> Path:
    """Hidden temporary name next to ``path``, unique per process."""
    return path.with_name(f".{path.name}.tmp-{os.getpid()}")


def fsync_dir(folder: Path) -> None:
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
