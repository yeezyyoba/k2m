"""The maintainer's scripts: release notes, ``ship.sh`` and ``release.sh``.

The two shell scripts run for real, in a small repository whose "GitHub" is a
folder. ``pytest`` is replaced, and ``gh`` is not there, so ``ship.sh`` ends after
the push.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

PLAN = """
branch="add-things"
title="Add things"
commits() {
  commit "feat: one" one.txt
  commit "feat: two" two.txt
}
"""


def release_notes(tag: str) -> subprocess.CompletedProcess[str]:
    """Run ``release_notes.py``."""
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "release_notes.py"), tag],
        capture_output=True, text=True, check=False,
    )  # fmt: skip


def test_release_notes() -> None:
    final, trial = release_notes("v1.0.0"), release_notes("v1.0.0rc1")
    assert final.returncode == trial.returncode == 0, final.stderr
    assert "k2m run" in final.stdout and "## [" not in final.stdout
    assert "trial release of 1.0.0" in trial.stdout and "The first release" in trial.stdout
    assert "blob/v1.0.0/docs/limitations.md" in final.stdout  # works outside the repository too


@pytest.mark.parametrize("tag", ["v99.0.0", "1.0.0", "v1.0", "main"])
def test_no_release_without_notes(tag: str) -> None:
    done = release_notes(tag)
    assert done.returncode == 1 and "error:" in done.stderr


class Repo:
    """A repository with an ``origin`` in a folder."""

    def __init__(self, root: Path) -> None:
        """Create both, with one commit on ``main``."""
        self.path = root / "work"
        self.origin = root / "origin.git"
        tools = root / "bin"
        tools.mkdir()
        self.pytest = tools / "pytest"
        self.tests_pass(True)
        for tool in ("bash", "git", "grep", "sed", "dirname"):
            found = shutil.which(tool)
            assert found is not None
            (tools / tool).symlink_to(found)
        self.env = {
            "PATH": str(tools), "HOME": str(root), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "Me", "GIT_AUTHOR_EMAIL": "me@example.com",
            "GIT_COMMITTER_NAME": "Me", "GIT_COMMITTER_EMAIL": "me@example.com",
        }  # fmt: skip
        self.git("init", "-q", "--bare", "-b", "main", str(self.origin), cwd=root)
        self.git("init", "-q", "-b", "main", str(self.path), cwd=root)
        (self.path / "scripts").mkdir()
        for name in ("ship.sh", "release.sh"):
            shutil.copy(SCRIPTS / name, self.path / "scripts" / name)
        (self.path / "CHANGELOG.md").write_text("## [1.0.0] - today\n\nNotes.\n")
        (self.path / ".gitignore").write_text(".k2m/\n")
        self.git("add", ".")
        self.git("commit", "-qm", "start")
        self.git("remote", "add", "origin", str(self.origin))
        self.git("push", "-q", "origin", "main")
        self.plan = self.path / ".k2m" / "plan.sh"
        self.plan.parent.mkdir()
        self.plan.write_text(PLAN)

    def tests_pass(self, good: bool) -> None:
        """Make the stand-in for ``pytest`` succeed or fail."""
        self.pytest.write_text(f"#!/bin/sh\nexit {0 if good else 1}\n")
        self.pytest.chmod(0o755)

    def git(self, *args: str, cwd: Path | None = None) -> str:
        """Run git; returns its output."""
        return subprocess.run(
            ["git", *args], cwd=cwd or self.path, env=self.env, check=True,
            capture_output=True, text=True,
        ).stdout.strip()  # fmt: skip

    def script(self, *args: str, answer: str = "") -> tuple[int, str]:
        """Run a shell script; returns its exit code and output."""
        done = subprocess.run(
            ["bash", *args], cwd=self.path, env=self.env, input=answer, text=True, check=False,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )  # fmt: skip
        return done.returncode, done.stdout

    def ship(self) -> tuple[int, str]:
        """Run ``ship.sh`` with the plan."""
        return self.script("scripts/ship.sh", str(self.plan))


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    """A fresh repository with two new files."""
    if os.name == "nt" or shutil.which("bash") is None:
        pytest.skip("needs bash")
    made = Repo(tmp_path)
    (made.path / "one.txt").write_text("1")
    (made.path / "two.txt").write_text("2")
    return made


def test_ship_commits_and_pushes(repo: Repo) -> None:
    code, text = repo.ship()
    assert code == 0, text
    assert "compare/main...add-things" in text
    assert repo.git("log", "--format=%s by %an", "origin/main..origin/add-things") == (
        "feat: two by Me\nfeat: one by Me"
    )
    code, text = repo.ship()  # again: nothing is committed twice
    assert code == 0 and text.count("already committed") == 2


def test_ship_stops_before_the_push(repo: Repo) -> None:
    repo.tests_pass(False)
    assert repo.ship()[0] != 0
    assert repo.git("log", "--format=%s") == "start"  # nothing committed

    repo.tests_pass(True)
    (repo.path / "forgotten.txt").touch()
    code, text = repo.ship()
    assert code == 1 and "forgotten.txt" in text
    assert "add-things" not in repo.git("branch", "-r")

    repo.plan.write_text(PLAN + "commits() { commit $'x\\n\\nCo-authored-by: A <a@b.c>' . ; }\n")
    code, text = repo.ship()
    assert code == 1 and "co-author" in text
    assert "add-things" not in repo.git("branch", "-r")


def test_release_tags_main(repo: Repo) -> None:
    code, text = repo.script("scripts/release.sh", "v1.0.0", answer="y\n")
    assert code == 1 and "uncommitted" in text
    (repo.path / "one.txt").unlink()
    (repo.path / "two.txt").unlink()
    for tag, answer, expected in (
        ("1.0.0", "y\n", "give a version"),
        ("v2.0.0", "y\n", "no section"),
        ("v1.0.0", "n\n", "nothing was published"),
    ):
        code, text = repo.script("scripts/release.sh", tag, answer=answer)
        assert code == 1 and expected in text, text
    assert repo.git("ls-remote", "--tags", "origin") == ""

    code, text = repo.script("scripts/release.sh", "v1.0.0rc1", answer="y\n")
    assert code == 0, text
    assert "refs/tags/v1.0.0rc1" in repo.git("ls-remote", "--tags", "origin")
    assert "already exists" in repo.script("scripts/release.sh", "v1.0.0rc1", answer="y\n")[1]
