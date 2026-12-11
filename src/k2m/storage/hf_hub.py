"""A storage backend that keeps checkpoints in a private Hugging Face Hub repository.

The fallback to the Modal Volume: free, reachable from anywhere, and versioned
(every upload is a Git commit, so an overwritten checkpoint can still be
recovered from the repository history).

Authentication uses the usual Hugging Face sources: ``hf auth login`` on your
machine, or the ``HF_TOKEN`` environment variable, which can reach Kaggle the
same way as the Modal token (ADR-0003). The token needs **write** access.

**Limits.** Every upload and every delete is one commit, and the Hub limits how
many commits a repository may receive per hour. A save is two uploads plus, once
``keep_last`` is reached, two deletes, so save every few minutes at most (a
larger ``checkpoint.every_steps``), not every few seconds.
"""

from __future__ import annotations

import contextlib
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from k2m.errors import StorageError
from k2m.storage._remote import MissingPathError, call_remote
from k2m.storage.base import under_prefix, validate_key

#: Repository type used for checkpoint repositories.
REPO_TYPE = "model"

#: Network error class names from ``httpx``, which ``huggingface_hub`` 2.x uses.
#: They are not ``OSError`` subclasses, so they are matched by name.
_TEMPORARY_NETWORK_ERRORS = {
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "ReadError",
    "WriteError",
    "RemoteProtocolError",
}

#: Files the Hub adds to every repository; never treated as stored files.
_HUB_FILES = {".gitattributes"}

#: HTTP statuses worth retrying: rate limiting and server-side errors.
_TEMPORARY_STATUSES = {429, 500, 502, 503, 504}


def _is_not_found(exc: BaseException) -> bool:
    """Whether ``exc`` means the file does not exist in the repository."""
    return type(exc).__name__ in {"EntryNotFoundError", "RemoteEntryNotFoundError"}


def _is_temporary(exc: BaseException) -> bool:
    """Whether ``exc`` is a network hiccup, rate limit or server error."""
    if isinstance(exc, OSError) or type(exc).__name__ in _TEMPORARY_NETWORK_ERRORS:
        return True
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) in _TEMPORARY_STATUSES


class HfHubStorage:
    """Store files in a Hugging Face Hub repository, optionally under a folder ``root``.

    Args:
        api: A ``huggingface_hub.HfApi`` (or an object with the same methods).
            Use :meth:`from_repo` to create one and make sure the repository exists.
        repo_id: The repository, ``"owner/name"``.
        root: Folder inside the repository that holds everything.
        attempts: Tries per operation for temporary failures.
        sleep: Wait function between retries; tests pass a fake.
    """

    def __init__(
        self,
        api: Any,  # huggingface_hub.HfApi; typed loosely so the package stays optional
        repo_id: str,
        *,
        root: str = "",
        attempts: int = 4,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Wrap an API client for one repository."""
        self.api = api
        self.repo_id = repo_id
        self.root = validate_key(root, allow_empty=True)
        self.attempts = attempts
        self._sleep = sleep

    @classmethod
    def from_repo(cls, repo_id: str, *, root: str = "", token: str | None = None) -> HfHubStorage:
        """Connect to ``repo_id``, creating it as a **private** repository if it does not exist.

        Args:
            repo_id: The repository, ``"owner/name"``.
            root: Folder inside the repository to use.
            token: A Hugging Face token with write access. ``None`` uses the
                logged-in user or ``HF_TOKEN``.

        Returns:
            A storage backed by that repository.

        Raises:
            StorageError: If ``huggingface_hub`` is not installed, or the
                repository cannot be created or reached.
        """
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise StorageError(
                "the Hugging Face Hub backend needs the huggingface_hub package",
                hint='install it with: pip install "k2m[hf]"',
            ) from exc
        storage = cls(HfApi(token=token), repo_id, root=root)
        storage._call(
            lambda: storage.api.create_repo(
                repo_id, private=True, exist_ok=True, repo_type=REPO_TYPE
            ),
            f"open repository {repo_id}",
        )
        return storage

    # -------------------------------------------------------------- helpers
    def _remote(self, key: str, *, folder: bool = False) -> str:
        """Path inside the repository for a key."""
        key = validate_key(key, allow_empty=folder)
        return "/".join(part for part in (self.root, key) if part)

    def _call(self, operation: Callable[[], Any], what: str) -> Any:
        """Run an API call with the shared retry and error rules (see ``_remote``)."""
        return call_remote(
            operation,
            what=what,
            service="Hugging Face Hub",
            is_missing=_is_not_found,
            is_temporary=_is_temporary,
            attempts=self.attempts,
            sleep=self._sleep,
        )

    # ------------------------------------------------------------ interface
    def put_file(self, local: Path, key: str) -> None:
        """Upload ``local`` as one commit (a commit is atomic)."""
        remote = self._remote(key)
        if not local.is_file():
            raise StorageError(f"could not store {key}: {local} is not a file")
        self._call(
            lambda: self.api.upload_file(
                path_or_fileobj=str(local),
                path_in_repo=remote,
                repo_id=self.repo_id,
                repo_type=REPO_TYPE,
                commit_message=f"k2m: upload {key}",
            ),
            f"upload {key}",
        )

    def get_file(self, key: str, local: Path) -> None:
        """Download ``key`` into a temporary folder, then move it to ``local``."""
        remote = self._remote(key)
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=".k2m-hf-", dir=local.parent))
        try:
            downloaded = self._call(
                lambda: self.api.hf_hub_download(
                    self.repo_id, remote, repo_type=REPO_TYPE, local_dir=tmp_dir
                ),
                f"download {key}",
            )
            Path(downloaded).replace(local)
        except MissingPathError as exc:
            raise StorageError(f"no file stored at {key}") from exc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def exists(self, key: str) -> bool:
        """Whether ``key`` is a file in the repository."""
        remote = self._remote(key)
        try:
            return bool(
                self._call(
                    lambda: self.api.file_exists(self.repo_id, remote, repo_type=REPO_TYPE),
                    f"check {key}",
                )
            )
        except MissingPathError:
            return False

    def list(self, prefix: str = "") -> list[str]:
        """List the files inside the folder ``prefix``."""
        prefix = validate_key(prefix, allow_empty=True)
        files = self._call(
            lambda: self.api.list_repo_files(self.repo_id, repo_type=REPO_TYPE),
            f"list {prefix or '(everything)'}",
        )
        start = len(self.root) + 1 if self.root else 0
        keys = [
            path[start:]
            for path in files
            if path not in _HUB_FILES and under_prefix(path, self.root) and path != self.root
        ]
        return sorted(key for key in keys if under_prefix(key, prefix) and key)

    def delete(self, key: str) -> None:
        """Delete ``key`` in one commit; a missing key is not an error."""
        remote = self._remote(key)
        with contextlib.suppress(MissingPathError):  # already gone: deleting is idempotent
            self._call(
                lambda: self.api.delete_file(
                    remote,
                    self.repo_id,
                    repo_type=REPO_TYPE,
                    commit_message=f"k2m: delete {key}",
                ),
                f"delete {key}",
            )

    def commit(self) -> None:
        """Nothing to do: every upload and delete is already its own commit."""
