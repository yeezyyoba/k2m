"""A storage backend that reaches a Modal Volume through the Modal SDK.

Used wherever the Volume is **not** mounted: in a Kaggle kernel and on your own
machine. Inside a Modal function the Volume is mounted as a folder, and
:class:`k2m.storage.local.LocalStorage` with ``on_commit=volume.commit`` is
used instead (spike 6).

Authentication comes from the usual Modal sources: ``~/.modal.toml`` on your
machine, or the ``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET`` environment
variables, which the Kaggle kernel sets from the private ``k2m-secrets``
dataset (ADR-0003).

Measured from Kaggle in spike 4: about 14 MB/s each way.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from k2m.errors import StorageError
from k2m.storage.base import under_prefix, validate_key
from k2m.utils.retry import retry

#: Names of Modal exceptions that mean "try again later" rather than "wrong request".
_TEMPORARY_MODAL_ERRORS = ("ConnectionError", "InternalError", "ResourceExhaustedError")


def _temporary_errors() -> tuple[type[BaseException], ...]:
    """Exception types worth retrying: network errors plus Modal's temporary ones."""
    errors: list[type[BaseException]] = [OSError]
    try:
        import modal.exception
    except ImportError:  # Modal not installed: only plain network errors apply
        return tuple(errors)
    errors.extend(getattr(modal.exception, name) for name in _TEMPORARY_MODAL_ERRORS)
    return tuple(errors)


def _is_not_found(exc: BaseException) -> bool:
    """Whether ``exc`` means "no such file or folder" in the Volume.

    Modal reports a missing path differently depending on the call. Observed
    with Modal 1.7 against a real Volume (Phase 4 integration run):

    * ``read_file``: ``FileNotFoundError`` ('path "..." does not exist');
    * ``remove_file``: ``modal.exception.InvalidError`` ("No such file or directory.");
    * other calls: ``modal.exception.NotFoundError``.

    Types are matched by name so this works without importing Modal.
    """
    if isinstance(exc, FileNotFoundError) or type(exc).__name__ == "NotFoundError":
        return True
    return type(exc).__name__ == "InvalidError" and "no such file" in str(exc).lower()


class _MissingPathError(Exception):
    """Internal: the path does not exist. Never retried, unlike network errors.

    Needed because ``FileNotFoundError`` is an ``OSError``, which is otherwise
    treated as a temporary network failure and retried.
    """


class ModalVolumeStorage:
    """Store files in a Modal Volume, optionally under a folder ``root`` inside it.

    Args:
        volume: A ``modal.Volume`` (or an object with the same methods). Use
            :meth:`from_name` to look one up by name.
        root: Folder inside the Volume that holds everything, e.g. ``"k2m"``.
            Keys are relative to it.
        attempts: Tries per operation for temporary failures.
        sleep: Wait function between retries; tests pass a fake.

    Example:
        >>> storage = ModalVolumeStorage.from_name("k2m-ckpts", root="demo")  # doctest: +SKIP
        >>> storage.put_file(Path("state.pt"), "step-0000000500/state.pt")  # doctest: +SKIP
    """

    def __init__(
        self,
        volume: Any,  # modal.Volume; typed loosely so Modal stays an optional dependency
        *,
        root: str = "",
        attempts: int = 4,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Wrap an existing Volume handle."""
        self.volume = volume
        self.root = validate_key(root, allow_empty=True)
        self.attempts = attempts
        self._sleep = sleep
        self._retry_on = _temporary_errors()

    @classmethod
    def from_name(
        cls,
        name: str,
        *,
        root: str = "",
        create_if_missing: bool = True,
        environment_name: str | None = None,
    ) -> ModalVolumeStorage:
        """Look up a Volume by name (creating it if needed) and wrap it.

        Args:
            name: The Volume's name in your Modal workspace.
            root: Folder inside the Volume to use; see the class description.
            create_if_missing: Create the Volume if it does not exist yet.
            environment_name: Modal environment, if not the default one.

        Returns:
            A storage backed by that Volume.

        Raises:
            StorageError: If the ``modal`` package is not installed.
        """
        try:
            import modal
        except ImportError as exc:
            raise StorageError(
                "the Modal Volume backend needs the modal package",
                hint='install it with: pip install "k2m[modal]"',
            ) from exc
        volume = modal.Volume.from_name(
            name, create_if_missing=create_if_missing, environment_name=environment_name
        )
        return cls(volume, root=root)

    # -------------------------------------------------------------- helpers
    def _remote(self, key: str, *, folder: bool = False) -> str:
        """Path inside the Volume for a key, e.g. ``/mnist-demo/step-1/state.pt``.

        ``folder=True`` allows the empty key, meaning the root folder itself
        (used for listing); a file key must never be empty.
        """
        key = validate_key(key, allow_empty=folder)
        joined = "/".join(part for part in (self.root, key) if part)
        return "/" + joined

    def _key(self, remote_path: str) -> str:
        """Key for a path returned by ``listdir`` (relative to the Volume, no leading slash)."""
        path = remote_path.lstrip("/")
        if self.root:
            path = path[len(self.root) + 1 :]
        return path

    def _call(self, operation: Callable[[], Any], what: str) -> Any:
        """Run a Volume operation with retries, turning failures into ``StorageError``.

        A "not found" answer is raised as :class:`_MissingPathError` straight away,
        without retrying; callers decide what a missing path means.
        """

        def attempt() -> Any:
            """One try, with "not found" separated from retryable errors."""
            try:
                return operation()
            except Exception as exc:
                if _is_not_found(exc):
                    raise _MissingPathError(str(exc)) from exc
                raise

        try:
            return retry(
                attempt,
                what=what,
                attempts=self.attempts,
                retry_on=self._retry_on,
                sleep=self._sleep,
            )
        except (StorageError, _MissingPathError):
            raise
        except Exception as exc:
            raise StorageError(f"Modal Volume: {what} failed: {exc}") from exc

    # ------------------------------------------------------------ interface
    def put_file(self, local: Path, key: str) -> None:
        """Upload ``local``; the batch commits when it closes, so the upload is atomic."""
        remote = self._remote(key)

        def upload() -> None:
            """Upload in a single batch, which commits atomically when it closes."""
            with self.volume.batch_upload(force=True) as batch:
                batch.put_file(str(local), remote)

        if not local.is_file():
            raise StorageError(f"could not store {key}: {local} is not a file")
        self._call(upload, f"upload {key}")

    def get_file(self, key: str, local: Path) -> None:
        """Stream ``key`` into a temporary file next to ``local``, then rename it into place."""
        remote = self._remote(key)
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(f".{local.name}.tmp-{os.getpid()}")

        def download() -> None:
            """Stream into the temporary file, then rename it into place."""
            with tmp.open("wb") as handle:
                for chunk in self.volume.read_file(remote):
                    handle.write(chunk)
            tmp.replace(local)

        try:
            self._call(download, f"download {key}")
        except _MissingPathError as exc:
            raise StorageError(f"no file stored at {key}") from exc
        finally:
            tmp.unlink(missing_ok=True)

    def exists(self, key: str) -> bool:
        """Whether ``key`` is a file in the Volume."""
        remote = self._remote(key)
        parent = remote.rsplit("/", 1)[0] or "/"
        try:
            entries = self._call(lambda: self.volume.listdir(parent), f"check {key}")
        except _MissingPathError:
            return False
        return any("/" + entry.path.lstrip("/") == remote and _is_file(entry) for entry in entries)

    def list(self, prefix: str = "") -> list[str]:
        """List the files inside the folder ``prefix`` (recursively)."""
        prefix = validate_key(prefix, allow_empty=True)
        try:
            entries = self._call(
                lambda: self.volume.listdir(self._remote(prefix, folder=True), recursive=True),
                f"list {prefix or '(everything)'}",
            )
        except _MissingPathError:
            return []
        keys = [self._key(entry.path) for entry in entries if _is_file(entry)]
        return sorted(key for key in keys if under_prefix(key, prefix))

    def delete(self, key: str) -> None:
        """Delete ``key``; a missing key is not an error."""
        remote = self._remote(key)
        with contextlib.suppress(_MissingPathError):  # already gone: deleting is idempotent
            self._call(lambda: self.volume.remove_file(remote), f"delete {key}")

    def commit(self) -> None:
        """Nothing to do: each ``batch_upload`` commits when it closes."""


def _is_file(entry: Any) -> bool:
    """Whether a ``listdir`` entry is a regular file (``FileEntryType.FILE``, value 1)."""
    return int(entry.type) == 1
