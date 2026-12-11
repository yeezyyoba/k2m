"""An in-memory storage backend, for tests.

It keeps file contents in a dict, so tests of code that uses storage run fast
and leave nothing behind. It also counts commits and can be told to fail, so
tests can check how callers handle a storage outage.
"""

from __future__ import annotations

from pathlib import Path

from k2m.errors import StorageError
from k2m.storage.base import under_prefix, validate_key


class MemoryStorage:
    """Store files in a dict.

    Attributes:
        files: The stored contents, by key.
        commits: How many times :meth:`commit` was called.
        fail_next: Number of upcoming operations that raise ``OSError``, to
            simulate a flaky network.
    """

    def __init__(self) -> None:
        """Start empty."""
        self.files: dict[str, bytes] = {}
        self.commits = 0
        self.fail_next = 0

    def _maybe_fail(self) -> None:
        """Raise ``OSError`` while ``fail_next`` is positive."""
        if self.fail_next > 0:
            self.fail_next -= 1
            raise OSError("simulated network failure")

    def put_file(self, local: Path, key: str) -> None:
        """Store the contents of ``local`` at ``key``."""
        self._maybe_fail()
        self.files[validate_key(key)] = local.read_bytes()

    def get_file(self, key: str, local: Path) -> None:
        """Write the contents stored at ``key`` to ``local``."""
        self._maybe_fail()
        key = validate_key(key)
        if key not in self.files:
            raise StorageError(f"no file stored at {key}")
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(self.files[key])

    def exists(self, key: str) -> bool:
        """Whether a file is stored at ``key``."""
        return validate_key(key) in self.files

    def list(self, prefix: str = "") -> list[str]:
        """List stored keys inside the folder ``prefix``."""
        prefix = validate_key(prefix, allow_empty=True)
        return sorted(key for key in self.files if under_prefix(key, prefix))

    def delete(self, key: str) -> None:
        """Forget the file at ``key``."""
        self.files.pop(validate_key(key), None)

    def commit(self) -> None:
        """Count the commit."""
        self.commits += 1
