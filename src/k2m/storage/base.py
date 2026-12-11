"""The storage interface that every checkpoint backend implements.

A backend stores **files** under **keys**. A key is a relative, forward-slash
path such as ``"mnist-demo/step-0000000500/state.pt"``. Folders are implied by
keys; there is no separate "create folder" call, which matches how object
stores and the Hugging Face Hub work.

The interface is deliberately small, so adding a backend means implementing
six methods and passing the shared contract tests in
``tests/test_storage_contract.py``.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Protocol, runtime_checkable

from k2m.errors import StorageError


@runtime_checkable
class Storage(Protocol):
    """A place to put, get, list and delete files by key.

    Every method takes and returns keys as described in :func:`validate_key`.
    Writes must be atomic per file: a reader sees the old file or the complete
    new one, never a partial upload.
    """

    def put_file(self, local: Path, key: str) -> None:
        """Upload the local file ``local`` to ``key``, replacing any existing file."""
        ...

    def get_file(self, key: str, local: Path) -> None:
        """Download ``key`` to the local path ``local``, creating parent folders.

        Raises:
            StorageError: If ``key`` does not exist.
        """
        ...

    def exists(self, key: str) -> bool:
        """Whether a file is stored at ``key``."""
        ...

    def list(self, prefix: str = "") -> list[str]:
        """Return every key that starts with the folder ``prefix``, sorted.

        ``prefix`` is a folder: ``"run"`` matches ``"run/a.pt"`` but not
        ``"runner/a.pt"``. The empty prefix lists everything.
        """
        ...

    def delete(self, key: str) -> None:
        """Delete the file at ``key``; deleting a missing key is not an error."""
        ...

    def commit(self) -> None:
        """Make completed writes visible to other machines.

        A no-op for most backends. A mounted Modal Volume needs it: other
        containers do not see writes until the Volume is committed (spike 6).
        """
        ...


def validate_key(key: str, *, allow_empty: bool = False) -> str:
    """Check that a key is a safe, relative, forward-slash path and return it normalised.

    Rejecting ``..``, absolute paths and backslashes matters for security: keys
    can come from listings of shared storage, and a key such as
    ``"../../.ssh/authorized_keys"`` must never let a download escape its
    destination folder.

    Args:
        key: The key to check.
        allow_empty: Accept ``""`` (used for "list everything").

    Returns:
        The key without leading, trailing or repeated slashes.

    Raises:
        StorageError: If the key is empty (unless allowed), absolute, contains
            ``..`` or ``.`` parts, or contains a backslash.

    Example:
        >>> validate_key("run//step-1/state.pt/")
        'run/step-1/state.pt'
    """
    if "\\" in key:
        raise StorageError(f"storage key must use forward slashes: {key!r}")
    if key.startswith("/"):
        raise StorageError(f"storage key must be relative: {key!r}")
    parts = [part for part in key.split("/") if part]
    if any(part in (".", "..") for part in parts):
        raise StorageError(f"storage key must not contain '.' or '..': {key!r}")
    if not parts and not allow_empty:
        raise StorageError("storage key must not be empty")
    return str(PurePosixPath(*parts)) if parts else ""


def under_prefix(key: str, prefix: str) -> bool:
    """Whether ``key`` lies inside the folder ``prefix`` (the empty prefix holds everything)."""
    return not prefix or key == prefix or key.startswith(prefix + "/")
