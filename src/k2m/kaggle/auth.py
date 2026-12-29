"""Find the Kaggle credentials and username, and check that they work.

Kaggle accepts five kinds of credentials. Searched in the order the
Kaggle CLI itself uses:

1. ``KAGGLE_API_TOKEN``: an access token in an environment variable.
2. ``~/.kaggle/access_token``: the same token in a file (the current default).
3. ``KAGGLE_USERNAME`` and ``KAGGLE_KEY``: the older key, in environment variables.
4. ``~/.kaggle/kaggle.json``: the older key in a file.
5. ``~/.kaggle/credentials.json``: written by ``kaggle auth login``, which
   ``k2m login`` uses to sign in through the browser.

``KAGGLE_CONFIG_DIR`` replaces ``~/.kaggle``, except for the last one. k2m never
reads the token itself: it only checks that one exists, so it can say what is missing
before calling Kaggle, and lets the Kaggle CLI do the rest.

An access token does not contain the username, but kernel and dataset names
include it, so the username comes from ``kaggle.username`` in ``k2m.yaml``,
``KAGGLE_USERNAME``, ``kaggle.json`` or ``credentials.json``.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from k2m.errors import KaggleError
from k2m.kaggle.cli import KaggleCli

logger = logging.getLogger(__name__)

_NO_CREDENTIALS_HINT = (
    "Sign in with `k2m login`. On a computer without a browser: create a token at kaggle.com > "
    "Settings > API Tokens, save it to ~/.kaggle/access_token and run "
    "`chmod 600 ~/.kaggle/access_token`."
)


@dataclass(frozen=True)
class Credentials:
    """Where the Kaggle credentials were found.

    Attributes:
        source: ``KAGGLE_API_TOKEN``, ``access_token``, ``KAGGLE_KEY``, ``kaggle.json`` or
            ``credentials.json``.
        path: The file, for the file sources; otherwise ``None``.
    """

    source: str
    path: Path | None = None


def config_dir(environ: Mapping[str, str] | None = None, home: Path | None = None) -> Path:
    """The folder Kaggle reads its files from: ``KAGGLE_CONFIG_DIR`` or ``~/.kaggle``."""
    env = os.environ if environ is None else environ
    if env.get("KAGGLE_CONFIG_DIR"):
        return Path(env["KAGGLE_CONFIG_DIR"])
    return (home or Path.home()) / ".kaggle"


def _login_file(home: Path | None = None) -> Path:
    """Where ``kaggle auth login`` saves the sign-in. ``KAGGLE_CONFIG_DIR`` does not move it."""
    return (home or Path.home()) / ".kaggle" / "credentials.json"


def signed_in_username(
    environ: Mapping[str, str] | None = None, home: Path | None = None
) -> str | None:
    """The account of a browser sign-in, if that is what the Kaggle CLI will use."""
    try:
        credentials = find_credentials(environ, home)
        if credentials.source != "credentials.json" or credentials.path is None:
            return None
        username = json.loads(credentials.path.read_text(encoding="utf-8")).get("username")
    except (KaggleError, OSError, ValueError):
        return None
    return username if isinstance(username, str) and username else None


def find_credentials(
    environ: Mapping[str, str] | None = None, home: Path | None = None
) -> Credentials:
    """Find which credentials the Kaggle CLI will use.

    Args:
        environ: Environment variables; defaults to ``os.environ``.
        home: Home folder; defaults to the current user's.

    Returns:
        Where the credentials are.

    Raises:
        KaggleError: ``auth`` if there are none.
    """
    env = os.environ if environ is None else environ
    folder = config_dir(env, home)
    if env.get("KAGGLE_API_TOKEN"):
        return Credentials("KAGGLE_API_TOKEN")
    token_file = folder / "access_token"
    if token_file.is_file():
        _warn_if_readable_by_others(token_file)
        return Credentials("access_token", token_file)
    if env.get("KAGGLE_USERNAME") and env.get("KAGGLE_KEY"):
        return Credentials("KAGGLE_KEY")
    legacy = folder / "kaggle.json"
    if legacy.is_file():
        _warn_if_readable_by_others(legacy)
        return Credentials("kaggle.json", legacy)
    signed_in = _login_file(home)
    if signed_in.is_file():
        _warn_if_readable_by_others(signed_in)
        return Credentials("credentials.json", signed_in)
    raise KaggleError(
        f"not signed in to Kaggle (looked for KAGGLE_API_TOKEN, KAGGLE_USERNAME/KAGGLE_KEY, "
        f"{token_file}, {legacy} and {signed_in})",
        hint=_NO_CREDENTIALS_HINT,
        kind="auth",
    )


def find_username(
    configured: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> str:
    """Work out the Kaggle username that owns k2m's kernels and datasets.

    Args:
        configured: ``kaggle.username`` from ``k2m.yaml``, if set. Wins.
        environ: Environment variables; defaults to ``os.environ``.
        home: Home folder; defaults to the current user's.

    Returns:
        The username.

    Raises:
        KaggleError: ``auth`` if it cannot be found anywhere.
    """
    if configured:
        return configured
    env = os.environ if environ is None else environ
    if env.get("KAGGLE_USERNAME"):
        return env["KAGGLE_USERNAME"]
    legacy = config_dir(env, home) / "kaggle.json"
    if legacy.is_file():
        try:
            username = json.loads(legacy.read_text(encoding="utf-8")).get("username")
        except (OSError, ValueError) as exc:
            raise KaggleError(f"cannot read {legacy}: {exc}", kind="auth") from exc
        if isinstance(username, str) and username:
            return username
    signed_in = signed_in_username(env, home)
    if signed_in:
        return signed_in
    raise KaggleError(
        "cannot tell which Kaggle account to use: an access token does not include the username",
        hint="Add your Kaggle username to k2m.yaml:\n  kaggle:\n    username: your-name",
        kind="auth",
    )


def check_access(cli: KaggleCli) -> None:
    """Make one cheap authenticated call, so a bad token fails before any upload.

    Args:
        cli: The Kaggle CLI.

    Raises:
        KaggleError: ``auth`` if Kaggle rejects the credentials, or another kind.
    """
    cli.check("datasets", "list", "--search", "k2m", "--csv", timeout=60, attempts=3)


def _warn_if_readable_by_others(path: Path) -> None:
    """Log a warning if a credentials file can be read by other users (POSIX only)."""
    if os.name != "posix":  # pragma: no cover - permissions work differently on Windows
        return
    mode = path.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        logger.warning(
            "%s can be read by other users; run `chmod 600 %s` to protect your Kaggle token",
            path,
            path,
        )
