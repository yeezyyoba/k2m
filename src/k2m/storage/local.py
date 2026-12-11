"""A storage backend that is a folder on disk.

Used for runs on your own machine and, inside a Modal function, for the
mounted Modal Volume: Modal exposes a Volume as an ordinary folder, so reading
and writing it needs no SDK calls, only a :meth:`LocalStorage.commit` at the
end (see :class:`LocalStorage`'s ``on_commit``).
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path

from k2m.errors import StorageError
from k2m.storage.base import under_prefix, validate_key


class LocalStorage:
    """Store files under a root folder.

    Args:
        root: Folder that holds everything. Created if missing.
        on_commit: Called by :meth:`commit`. For a mounted Modal Volume, pass
            ``volume.commit`` so other machines see the writes.

    Example:
        >>> storage = LocalStorage("/vol/k2m")  # doctest: +SKIP
        >>> storage.put_file(Path("state.pt"), "run/step-0000000500/state.pt")  # doctest: +SKIP
    """

    def __init__(self, root: Path | str, *, on_commit: Callable[[], None] | None = None) -> None:
        """Create the root folder if needed."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._on_commit = on_commit

    def _path(self, key: str) -> Path:
        """Turn a validated key into a path inside the root."""
        return self.root.joinpath(*validate_key(key).split("/"))

    def put_file(self, local: Path, key: str) -> None:
        """Copy ``local`` into the store atomically (temporary file, then rename)."""
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
        try:
            shutil.copyfile(local, tmp)
            with tmp.open("rb+") as handle:
                os.fsync(handle.fileno())
            tmp.replace(target)
        except OSError as exc:
            raise StorageError(f"could not store {key}: {exc}") from exc
        finally:
            tmp.unlink(missing_ok=True)

    def get_file(self, key: str, local: Path) -> None:
        """Copy the stored file at ``key`` to ``local``."""
        source = self._path(key)
        if not source.is_file():
            raise StorageError(f"no file stored at {key}")
        local.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copyfile(source, local)
        except OSError as exc:
            raise StorageError(f"could not read {key}: {exc}") from exc

    def exists(self, key: str) -> bool:
        """Whether a file is stored at ``key``."""
        return self._path(key).is_file()

    def list(self, prefix: str = "") -> list[str]:
        """List stored keys inside the folder ``prefix``, skipping temporary files."""
        prefix = validate_key(prefix, allow_empty=True)
        keys = []
        for path in self.root.rglob("*"):
            if path.is_file() and ".tmp-" not in path.name:
                key = path.relative_to(self.root).as_posix()
                if under_prefix(key, prefix):
                    keys.append(key)
        return sorted(keys)

    def delete(self, key: str) -> None:
        """Delete the file at ``key`` and any folders left empty by it."""
        path = self._path(key)
        path.unlink(missing_ok=True)
        parent = path.parent
        while parent != self.root and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent

    def commit(self) -> None:
        """Run the ``on_commit`` callback, if one was given."""
        if self._on_commit is not None:
            self._on_commit()
