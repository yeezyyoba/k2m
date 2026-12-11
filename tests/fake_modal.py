"""A stand-in for ``modal.Volume`` so the Modal backend can be tested without an account.

It copies the behaviour k2m relies on, as observed against a real Volume
(spikes 4 and 6, and the Phase 4 integration run):

* ``listdir`` returns paths without a leading slash;
* a ``batch_upload`` becomes visible only when the batch closes without error;
* a missing path is reported differently per call: ``read_file`` raises
  ``FileNotFoundError``, ``remove_file`` raises ``InvalidError("No such file or
  directory.")``, and ``listdir`` raises ``NotFoundError``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace, TracebackType

FILE, DIRECTORY = 1, 2


class NotFoundError(Exception):
    """Same name as ``modal.exception.NotFoundError``, which is how k2m recognises it."""


class InvalidError(Exception):
    """Same name as ``modal.exception.InvalidError``, raised by ``remove_file``."""


class _Batch:
    """Collects uploads and applies them when the ``with`` block exits cleanly."""

    def __init__(self, volume: FakeVolume) -> None:
        """Start an empty batch."""
        self.volume = volume
        self.pending: dict[str, bytes] = {}

    def put_file(self, local: str, remote: str) -> None:
        """Stage a file."""
        self.pending[remote.strip("/")] = Path(local).read_bytes()

    def __enter__(self) -> _Batch:
        """Begin the batch."""
        self.volume._maybe_fail()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Commit the staged files only if the block succeeded."""
        if exc_type is None:
            self.volume.files.update(self.pending)


class FakeVolume:
    """In-memory imitation of a Modal Volume.

    Attributes:
        files: Contents by path, without a leading slash.
        fail_next: Upcoming calls that raise ``OSError`` (a temporary failure).
        calls: How many calls were made, to check retries.
    """

    def __init__(self) -> None:
        """Start empty."""
        self.files: dict[str, bytes] = {}
        self.fail_next = 0
        self.calls = 0

    def _maybe_fail(self) -> None:
        """Count the call and raise while ``fail_next`` is positive."""
        self.calls += 1
        if self.fail_next > 0:
            self.fail_next -= 1
            raise OSError("connection reset by peer")

    def batch_upload(self, force: bool = False) -> _Batch:
        """Start a batch of uploads."""
        return _Batch(self)

    def read_file(self, path: str) -> Iterator[bytes]:
        """Yield a file's contents in small chunks."""
        self._maybe_fail()
        data = self.files.get(path.strip("/"))
        if data is None:
            raise FileNotFoundError(f'path "{path}" does not exist')
        for i in range(0, len(data), 4):
            yield data[i : i + 4]

    def listdir(self, path: str, *, recursive: bool = False) -> list[SimpleNamespace]:
        """List files (and, when not recursive, sub-folders) under ``path``."""
        self._maybe_fail()
        folder = path.strip("/")
        inside = [p for p in self.files if not folder or p.startswith(folder + "/")]
        if folder and not inside:
            raise NotFoundError(path)
        if recursive:
            return [SimpleNamespace(path=p, type=FILE) for p in sorted(inside)]
        entries: dict[str, int] = {}
        for p in inside:
            rest = p[len(folder) + 1 :] if folder else p
            head = rest.split("/", 1)[0]
            child = f"{folder}/{head}" if folder else head
            entries[child] = FILE if "/" not in rest else DIRECTORY
        return [SimpleNamespace(path=p, type=t) for p, t in sorted(entries.items())]

    def remove_file(self, path: str, recursive: bool = False) -> None:
        """Delete a file."""
        self._maybe_fail()
        if self.files.pop(path.strip("/"), None) is None:
            raise InvalidError("No such file or directory.")
