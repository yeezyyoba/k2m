"""Sign in to Kaggle and Modal through the browser, for ``k2m login``.

Three things are needed before a first run, and none of them has to be copied by
hand:

1. **Kaggle on this computer**: ``kaggle auth login`` opens Kaggle, and saves what
   it gets in ``~/.kaggle/credentials.json``, with the username.
2. **Modal on this computer**: ``modal setup`` does the same for Modal, in
   ``~/.modal.toml``.
3. **A Modal token for Kaggle**, where the script saves its checkpoints. It is a
   second, separate token, so it can be revoked on its own. Modal's own command
   creates it in a temporary folder; from there it goes straight into the private
   Kaggle dataset (ADR-0003), and the folder is deleted.

The platforms' own programs do the signing in. k2m never sees a password, and never
shows a token.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from k2m.errors import KaggleError, ModalError
from k2m.kaggle.auth import check_access, find_credentials, find_username
from k2m.kaggle.cli import KaggleCli

#: Runs a command the person takes part in: it shares this terminal. Returns the exit code.
Interact = Callable[[Sequence[str], Mapping[str, str]], int]

#: Runs a command and returns ``(exit code, output)``.
Capture = Callable[[Sequence[str], Mapping[str, str]], tuple[int, str]]

MODAL = (sys.executable, "-m", "modal")

#: Profile name in the temporary Modal settings; never in the person's own.
_PROFILE = "k2m-kaggle"


def interact(command: Sequence[str], env: Mapping[str, str]) -> int:
    """Run a command that opens the browser or asks something."""
    return subprocess.run(list(command), env=dict(env), check=False).returncode


def capture(command: Sequence[str], env: Mapping[str, str]) -> tuple[int, str]:
    """Run a command quietly.

    Returns:
        Its exit code and output; a command that hangs counts as failed.
    """
    try:
        done = subprocess.run(
            list(command), env=dict(env), check=False, capture_output=True, text=True, timeout=90
        )
    except subprocess.TimeoutExpired:
        return 1, "no answer after 90 seconds"
    return done.returncode, f"{done.stdout}\n{done.stderr}".strip()


# ------------------------------------------------------------------ Kaggle
def kaggle_works(cli: KaggleCli, env: Mapping[str, str], home: Path | None = None) -> bool:
    """Whether this computer is signed in to Kaggle.

    Raises:
        KaggleError: For any problem other than not being signed in, such as no
            internet connection: signing in again would not help.
    """
    try:
        find_credentials(env, home)
        check_access(cli)
    except KaggleError as exc:
        if exc.kind == "auth":
            return False
        raise
    return True


def sign_in_to_kaggle(
    cli: KaggleCli, env: Mapping[str, str], *, run: Interact = interact, home: Path | None = None
) -> None:
    """Let the person sign in to Kaggle in the browser, and check that it worked.

    Raises:
        KaggleError: ``auth`` if they are still not signed in.
    """
    code = run([cli.executable, "auth", "login", "--force"], env)
    if code != 0:
        raise KaggleError(
            "signing in to Kaggle did not finish",
            hint="Run `k2m login` again. If the Kaggle command does not know `auth login`, update "
            "it with: pip install --upgrade kaggle",
            kind="auth",
        )
    credentials = find_credentials(env, home)
    if kaggle_works(cli, env, home):
        return
    if credentials.source == "credentials.json":
        raise KaggleError("Kaggle did not accept the new sign-in", hint="Try again.", kind="auth")
    # The Kaggle CLI prefers older kinds of credentials, so a broken one hides the new sign-in.
    raise KaggleError(
        f"you are signed in, but Kaggle still uses an older token that does not work "
        f"({credentials.source})",
        hint=f"Delete {credentials.path} and run `k2m login` again."
        if credentials.path
        else "Remove the KAGGLE_... variables from your terminal and run `k2m login` again.",
        kind="auth",
    )


def kaggle_username(
    cli: KaggleCli,
    configured: str | None,
    env: Mapping[str, str],
    home: Path | None = None,
) -> str:
    """The username of the account that is signed in.

    Kaggle itself is asked if neither the settings nor the credentials say it.

    Raises:
        KaggleError: If it cannot be found out.
    """
    try:
        return find_username(configured, env, home)
    except KaggleError:
        output = cli.check("config", "view", timeout=60, attempts=3).output
        found = re.search(r"^- username: (\S+)$", output, re.M)
        if found and found.group(1) != "None":
            return found.group(1)
        raise


# ------------------------------------------------------------------- Modal
def modal_env(env: Mapping[str, str], config: Path | None = None) -> dict[str, str]:
    """The environment for Modal's command.

    Args:
        env: The current environment.
        config: Use this settings file and nothing of the person's own sign-in.
    """
    if config is None:
        return dict(env)
    keep = {
        name: value
        for name, value in env.items()
        if not name.startswith("MODAL_") or name == "MODAL_SERVER_URL"
    }
    return {**keep, "MODAL_CONFIG_PATH": str(config)}


def modal_workspace(env: Mapping[str, str], *, ask: Capture = capture) -> str | None:
    """The Modal workspace the current sign-in belongs to, or ``None`` if not signed in.

    Raises:
        ModalError: If Modal cannot be asked, for example without internet.
    """
    code, output = ask([*MODAL, "token", "info"], env)
    if code == 0:
        found = re.search(r"Workspace:\s*(\S+)", output)
        if found:
            return found.group(1)
        raise ModalError(
            "cannot tell which Modal workspace you are signed in to",
            hint="Update Modal with: pip install --upgrade modal",
        )
    lowered = output.lower()
    if "no module named" in lowered:
        raise ModalError(
            "the `modal` package is not installed",
            hint='Install it with: pip install "k2m[modal]"',
            kind="missing_sdk",
        )
    if "token" in lowered or "credential" in lowered or "auth" in lowered:
        return None
    last = output.splitlines()[-1] if output else f"exit code {code}"
    raise ModalError(
        f"cannot reach Modal: {last}",
        hint="Check your internet connection and run `k2m login` again.",
        kind="network",
    )


def sign_in_to_modal(
    env: Mapping[str, str], *, run: Interact = interact, ask: Capture = capture
) -> str:
    """Let the person sign in to Modal in the browser.

    Returns:
        The workspace.

    Raises:
        ModalError: ``auth`` if they are still not signed in.
    """
    code = run([*MODAL, "setup"], env)
    workspace = modal_workspace(env, ask=ask) if code == 0 else None
    if workspace is None:
        variables = [name for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET") if env.get(name)]
        raise ModalError(
            "signing in to Modal did not finish",
            hint=f"Your terminal sets {' and '.join(variables)}, which hides the new sign-in. "
            "Remove it and run `k2m login` again."
            if variables
            else "Run `k2m login` again.",
            kind="auth",
        )
    return workspace


def modal_token_for_kaggle(
    env: Mapping[str, str], workspace: str, *, run: Interact = interact, ask: Capture = capture
) -> dict[str, str]:
    """Create a separate Modal token for Kaggle, without saving it on this computer.

    Args:
        env: The current environment.
        workspace: Where this computer is signed in. The new token has to belong to
            the same workspace, or Kaggle would save checkpoints where Modal does not
            look for them.
        run: Runs the command that opens the browser.
        ask: Runs the command that names the workspace.

    Returns:
        ``MODAL_TOKEN_ID`` and ``MODAL_TOKEN_SECRET``.

    Raises:
        ModalError: If no token was created, or it is for another workspace.
    """
    with tempfile.TemporaryDirectory(prefix="k2m-login-") as folder:  # only this user can read it
        config = Path(folder) / "modal.toml"
        inside = modal_env(env, config)
        code = run([*MODAL, "token", "new", "--profile", _PROFILE], inside)
        text = config.read_text(encoding="utf-8") if code == 0 and config.is_file() else ""
        values = {
            f"MODAL_{name.upper()}": match.group(1)
            for name in ("token_id", "token_secret")
            if (match := re.search(rf'^{name}\s*=\s*"([^"]+)"', text, re.M))
        }
        if len(values) != 2:
            raise ModalError(
                "Modal did not create a token for Kaggle",
                hint="Run `k2m login` again, or create one at modal.com > Settings > API Tokens "
                "and enter it with: k2m kaggle secrets",
                kind="auth",
            )
        inside["MODAL_PROFILE"] = _PROFILE
        chosen = modal_workspace(inside, ask=ask)
    if chosen != workspace:
        raise ModalError(
            f"the token for Kaggle belongs to the Modal workspace {chosen!r}, but this computer "
            f"is signed in to {workspace!r}",
            hint=f"Run `k2m login` again and choose {workspace!r} in the browser. You can delete "
            f"the unused token {values['MODAL_TOKEN_ID']} at modal.com > Settings > API Tokens.",
        )
    return values


def current_env() -> dict[str, str]:
    """A copy of the environment, for the commands above."""
    return dict(os.environ)
