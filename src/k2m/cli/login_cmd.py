"""``k2m login``: connect Kaggle and Modal by signing in, without copying tokens.

Each part that already works is skipped, so the command can be run again at any time.
"""

from __future__ import annotations

import getpass
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from k2m import login
from k2m.cli.app import app
from k2m.cli.live import fail, out
from k2m.config.loader import CONFIG_FILENAME, load_config
from k2m.config.models import StorageConfig
from k2m.errors import K2mError, KaggleError
from k2m.kaggle.cli import KaggleCli
from k2m.kaggle.secrets import (
    check_secrets_dataset,
    needed_secrets,
    prompt_values,
    secrets_ref,
    upload_secrets,
    validate_values,
)

#: Creates the Kaggle CLI; tests replace it.
make_cli = KaggleCli


def _say(text: str) -> None:
    """Print a line."""
    out.print(text, highlight=False)


@app.command("login")
def login_command(
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Use this config's storage and username (default: k2m.yaml, if there is one).",
        ),
    ] = None,
    renew: Annotated[
        bool,
        typer.Option("--renew", help="Replace the storage token on Kaggle, e.g. when it expired."),
    ] = False,
) -> None:
    """Connect your Kaggle and Modal accounts in the browser."""
    try:
        path = config or Path(CONFIG_FILENAME)
        cfg = load_config(path) if config is not None or path.is_file() else None
        storage = cfg.storage if cfg else StorageConfig(backend="modal_volume", volume="any")
        needed = needed_secrets(storage)
        env = login.current_env()
        cli = make_cli()

        _say("[bold]1. Kaggle[/]")
        with out.status("checking"):
            ready = login.kaggle_works(cli, env)
        if not ready:
            _say("  Your browser opens: sign in and approve.")
            _say("  No account yet? Register first at https://www.kaggle.com, and verify your")
            _say("  phone number at https://www.kaggle.com/settings: k2m needs it on Kaggle.")
            login.sign_in_to_kaggle(cli, env)
        username = login.kaggle_username(cli, cfg.kaggle.username if cfg else None, env)
        _say(f"  [green]✓[/] signed in as {escape(username)}")

        _say("[bold]2. Modal[/]")
        with out.status("checking"):
            workspace = login.modal_workspace(env)
        if workspace is None:
            _say("  Your browser opens: sign in and approve.")
            _say("  No account yet? You can register on the same page, or at")
            _say("  https://modal.com/signup.")
            workspace = login.sign_in_to_modal(env)
        _say(f"  [green]✓[/] signed in to {escape(workspace)}")

        _say("[bold]3. Let Kaggle save checkpoints[/]")
        ref = secrets_ref(username)
        if not renew and _has_token(cli, username):
            _say(f"  [green]✓[/] Kaggle has a token ({escape(ref)}). Replace it: k2m login --renew")
        else:
            if storage.backend == "modal_volume":
                _say("  Your browser opens once more, for a separate Modal token that only Kaggle")
                _say(f"  uses. Choose the workspace {escape(workspace)} and approve.")
                values = login.modal_token_for_kaggle(env, workspace)
            else:
                values = prompt_values(needed, getpass.getpass)
            validate_values(values, needed)
            with out.status("storing the token in a private Kaggle dataset"):
                upload_secrets(cli, username, values)
            _say(f"  [green]✓[/] stored in your private Kaggle dataset {escape(ref)}")
    except K2mError as exc:
        raise fail(exc) from exc
    except KeyboardInterrupt:
        _say("\nStopped. `k2m login` continues where you were.")
        raise typer.Exit(code=2) from None

    following = "k2m run" if cfg else "k2m init my-project"
    _say(f"\n[bold green]Your accounts are connected.[/] Next: {following}")


def _has_token(cli: KaggleCli, username: str) -> bool:
    """Whether the private dataset with the storage token exists."""
    try:
        with out.status("checking"):
            check_secrets_dataset(cli, username)
    except KaggleError as exc:
        if exc.kind == "not_found":
            return False
        raise
    return True
