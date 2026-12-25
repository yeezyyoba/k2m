"""``k2m kaggle ...``: run a config on Kaggle alone (hidden; for testing Phase 6).

These commands exercise the Kaggle runner on its own. The everyday command,
``k2m run`` (Phase 8), will use them together with Modal and fail over between
the two. They are hidden from ``k2m --help`` until then.

* ``k2m kaggle run``: check, pack, push, follow and report the outcome.
  ``--dry-run`` stops after writing the kernel folder, so you can inspect it.
* ``k2m kaggle status``: the run's current Kaggle state.
* ``k2m kaggle secrets``: create or update the private dataset that carries
  the storage token to Kaggle (ADR-0003).
"""

from __future__ import annotations

import getpass
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from k2m.cli.app import app
from k2m.cli.live import ConfigOption, LiveLog, LiveWait, fail, out, print_outcome
from k2m.config.loader import CONFIG_FILENAME, load_config
from k2m.errors import K2mError
from k2m.kaggle.auth import find_credentials, find_username
from k2m.kaggle.cli import KaggleCli
from k2m.kaggle.metadata import kernel_slug
from k2m.kaggle.runner import KaggleRunner
from k2m.kaggle.secrets import needed_secrets, prompt_values, upload_secrets, validate_values
from k2m.kaggle.status import get_status

kaggle_app = typer.Typer(
    help="Run a config on Kaggle alone (for testing; `k2m run` will do this for you).",
    no_args_is_help=True,
)
app.add_typer(kaggle_app, name="kaggle", hidden=True)

#: Builds the runner; tests replace it.
make_runner: Callable[..., KaggleRunner] = KaggleRunner


@kaggle_app.command("run")
def run_command(
    config: ConfigOption = Path(CONFIG_FILENAME),
    wait: Annotated[
        bool, typer.Option("--wait/--no-wait", help="Follow the run until it ends.")
    ] = True,
    follow: Annotated[
        bool, typer.Option("--follow/--no-follow", help="Stream the run's log while it runs.")
    ] = True,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Check and write the kernel folder, but do not push."),
    ] = False,
    poll: Annotated[float, typer.Option(help="Seconds between status checks.", min=2)] = 15.0,
) -> None:
    """Run the config on Kaggle and report how the run ended."""
    try:
        cfg = load_config(config)
        status = out.status("starting", spinner="dots")
        live = LiveWait(status, "Kaggle")
        runner = make_runner(cfg, config, on_event=live.on_event, poll=poll, sleep=live.sleep)
        folder, kernel_id = runner.prepare()
        if dry_run:
            out.print(f"Kernel folder written to [bold]{escape(str(folder))}[/] (not pushed).")
            return
        run = runner.push(folder, kernel_id)
        if not wait:
            out.print(f"Started [bold]{escape(kernel_id)}[/]. Check it with `k2m kaggle status`.")
            return
        logs: list[LiveLog] = []
        if follow:
            command = [runner.cli.executable, "kernels", "logs", "-f", kernel_id]
            live.follow = lambda: logs.append(LiveLog(command))
        try:
            with status:
                run = runner.wait(run)
        finally:
            for log in logs:
                log.stop()
    except K2mError as exc:
        raise fail(exc) from exc

    if not follow and run.log:
        out.print("[bold]Last lines of the log:[/]")
        for line in run.log[-20:]:
            out.print(f"  [dim]│[/] {escape(line)}", highlight=False)
    assert run.outcome is not None
    print_outcome(run.outcome)
    if run.output_dir is not None:
        out.print(f"Output and log: {escape(str(run.output_dir))}", highlight=False)
    raise typer.Exit(code=run.outcome.exit_code)


@kaggle_app.command("status")
def status_command(config: ConfigOption = Path(CONFIG_FILENAME)) -> None:
    """Show the Kaggle state of the run's kernel."""
    try:
        cfg = load_config(config)
        find_credentials()
        username = find_username(cfg.kaggle.username)
        kernel_id = f"{username}/{kernel_slug(cfg.run_name)}"
        state = get_status(KaggleCli(), kernel_id)
    except K2mError as exc:
        raise fail(exc) from exc
    out.print(f"{escape(kernel_id)}: [bold]{state.value}[/]")


@kaggle_app.command("secrets")
def secrets_command(config: ConfigOption = Path(CONFIG_FILENAME)) -> None:
    """Create or update the private dataset that carries the storage token to Kaggle.

    You are asked for each value at a hidden prompt. Use a token made only for
    Kaggle, so you can revoke it on its own.
    """
    try:
        cfg = load_config(config)
        needed = needed_secrets(cfg.storage)
        find_credentials()
        username = find_username(cfg.kaggle.username)
        values = prompt_values(needed, getpass.getpass)
        validate_values(values, needed)
        action = upload_secrets(KaggleCli(), username, values)
    except K2mError as exc:
        raise fail(exc) from exc
    out.print(
        f"[green]✓[/] {action} private dataset {escape(username)}/k2m-secrets with "
        f"{', '.join(needed)}"
    )
