"""A stand-in for ``huggingface_hub.HfApi`` so the Hub backend can be tested without an account."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace


class EntryNotFoundError(Exception):
    """Same name as ``huggingface_hub.errors.EntryNotFoundError``."""


class FakeHfApi:
    """In-memory imitation of the parts of ``HfApi`` k2m uses.

    Attributes:
        repos: Repository contents: ``{repo_id: {path: bytes}}``.
        private: Whether each repository was created private.
        commits: Number of commits (uploads and deletes), to check rate-limit costs.
        fail_next: Upcoming calls that fail with HTTP 503.
    """

    def __init__(self) -> None:
        """Start with no repositories."""
        self.repos: dict[str, dict[str, bytes]] = {}
        self.private: dict[str, bool] = {}
        self.commits = 0
        self.fail_next = 0

    def _maybe_fail(self) -> None:
        """Raise an error carrying an HTTP 503 response while ``fail_next`` is positive."""
        if self.fail_next > 0:
            self.fail_next -= 1
            error = Exception("503 Service Unavailable")
            error.response = SimpleNamespace(status_code=503)  # type: ignore[attr-defined]
            raise error

    def _repo(self, repo_id: str) -> dict[str, bytes]:
        """Contents of an existing repository."""
        return self.repos[repo_id]

    def create_repo(self, repo_id: str, *, private: bool, exist_ok: bool, repo_type: str) -> None:
        """Create the repository unless it exists."""
        self._maybe_fail()
        if repo_id not in self.repos:
            self.repos[repo_id] = {}
            self.private[repo_id] = private

    def upload_file(
        self,
        *,
        path_or_fileobj: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str,
        commit_message: str,
    ) -> None:
        """Store a file as one commit."""
        self._maybe_fail()
        self._repo(repo_id)[path_in_repo] = Path(path_or_fileobj).read_bytes()
        self.commits += 1

    def hf_hub_download(
        self, repo_id: str, filename: str, *, repo_type: str, local_dir: Path
    ) -> str:
        """Write a file under ``local_dir`` (keeping its repository path) and return its path."""
        self._maybe_fail()
        data = self._repo(repo_id).get(filename)
        if data is None:
            raise EntryNotFoundError(filename)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return str(target)

    def file_exists(self, repo_id: str, filename: str, *, repo_type: str) -> bool:
        """Whether the file is in the repository."""
        self._maybe_fail()
        return filename in self._repo(repo_id)

    def list_repo_files(self, repo_id: str, *, repo_type: str) -> list[str]:
        """All file paths, including the ``.gitattributes`` every Hub repository has."""
        self._maybe_fail()
        return [".gitattributes", *self._repo(repo_id)]

    def delete_file(
        self, path_in_repo: str, repo_id: str, *, repo_type: str, commit_message: str
    ) -> None:
        """Delete a file as one commit."""
        self._maybe_fail()
        if self._repo(repo_id).pop(path_in_repo, None) is None:
            raise EntryNotFoundError(path_in_repo)
        self.commits += 1
