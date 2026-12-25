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
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.status import Status

from k2m.cli.app import app
from k2m.config.loader import CONFIG_FILENAME, load_config
from k2m.errors import K2mError
from k2m.exitcodes import ExitCode
from k2m.kaggle.auth import find_credentials, find_username
from k2m.kaggle.cli import KaggleCli
from k2m.kaggle.metadata import kernel_slug
from k2m.kaggle.output import LogFilter, LogFollower
from k2m.kaggle.runner import Event, KaggleRunner
from k2m.kaggle.secrets import needed_secrets, prompt_values, upload_secrets, validate_values
from k2m.kaggle.status import KernelState, OutcomeKind, get_status

kaggle_app = typer.Typer(
    help="Run a config on Kaggle alone (for testing; `k2m run` will do this for you).",
    no_args_is_help=True,
)
app.add_typer(kaggle_app, name="kaggle", hidden=True)

_out = Console()
_err = Console(stderr=True)

ConfigOption = Annotated[Path, typer.Option("--config", "-c", help="Path to the k2m config file.")]

_STYLES = {
    OutcomeKind.COMPLETE: "bold green",
    OutcomeKind.HANDOFF: "bold yellow",
    OutcomeKind.USER_ERROR: "bold red",
    OutcomeKind.K2M_ERROR: "bold red",
}

#: Builds the runner; tests replace it.
make_runner: Callable[..., KaggleRunner] = KaggleRunner


def _fail(exc: K2mError) -> typer.Exit:
    """Print a k2m error and its hint, and return the exit to raise."""
    _err.print(f"[bold red]Error:[/] {escape(exc.message)}", highlight=False)
    if exc.hint:
        _err.print(f"[yellow]Hint:[/] {escape(exc.hint)}", highlight=False)
    return typer.Exit(code=ExitCode.K2M_ERROR)


def _print_event(event: Event) -> None:
    """Show one progress event."""
    if event.kind == "warning":
        _out.print(f"[yellow]![/] {escape(event.message)}", highlight=False)
    else:
        _out.print(f"[green]✓[/] {escape(event.message)}", highlight=False)


class _LiveWait:
    """Keep a status line moving while waiting for Kaggle, and stream logs if asked.

    Kaggle is polled every few seconds, but the line redraws every second with
    the state and the time since the push, so the terminal never looks frozen.
    """

    def __init__(self, status: Status, follow: Callable[[], None] | None) -> None:
        """Remember the status line and the function that starts log streaming."""
        self.status = status
        self.state = "pushed"
        self.started = time.monotonic()
        self.follow = follow

    def on_event(self, event: Event) -> None:
        """Print events; start streaming the log once the kernel runs."""
        _print_event(event)
        if event.state is not None:
            self.state = event.state.value
            if event.state is KernelState.RUNNING and self.follow is not None:
                self.follow()
                self.follow = None

    def sleep(self, seconds: float) -> None:
        """Wait ``seconds``, redrawing the status line once a second."""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            elapsed = time.monotonic() - self.started
            minutes, secs = divmod(int(elapsed), 60)
            self.status.update(
                f"Kaggle: [bold]{self.state}[/] · {minutes}m {secs:02d}s since push · "
                f"next check in {left:.0f}s"
            )
            time.sleep(min(1.0, left))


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
        status = _out.status("starting", spinner="dots")
        live = _LiveWait(status, None)
        runner = make_runner(cfg, config, on_event=live.on_event, poll=poll, sleep=live.sleep)
        folder, kernel_id = runner.prepare()
        if dry_run:
            _out.print(f"Kernel folder written to [bold]{escape(str(folder))}[/] (not pushed).")
            return
        run = runner.push(folder, kernel_id)
        if not wait:
            _out.print(f"Started [bold]{escape(kernel_id)}[/]. Check it with `k2m kaggle status`.")
            return
        follower: list[LogFollower] = []

        def start_follower() -> None:
            """Stream ``kaggle kernels logs -f`` under the status line."""
            command = [runner.cli.executable, "kernels", "logs", "-f", kernel_id]
            keep = LogFilter()

            def show(line: str) -> None:
                """Print one streamed line, unless it is noise."""
                if keep(line):
                    _out.print(f"  [dim]│[/] {escape(line)}", highlight=False)

            follower.append(LogFollower(command, show))

        live.follow = start_follower if follow else None
        try:
            with status:
                run = runner.wait(run)
        finally:
            for item in follower:
                item.stop()
    except K2mError as exc:
        raise _fail(exc) from exc

    if not follow and run.log:
        _out.print("[bold]Last lines of the log:[/]")
        for line in run.log[-20:]:
            _out.print(f"  [dim]│[/] {escape(line)}", highlight=False)
    assert run.outcome is not None
    style = _STYLES[run.outcome.kind]
    _out.print(f"[{style}]{run.outcome.kind.value.upper()}[/] {escape(run.outcome.message)}")
    if run.output_dir is not None:
        _out.print(f"Output and log: {escape(str(run.output_dir))}", highlight=False)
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
        raise _fail(exc) from exc
    _out.print(f"{escape(kernel_id)}: [bold]{state.value}[/]")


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
        raise _fail(exc) from exc
    _out.print(
        f"[green]✓[/] {action} private dataset {escape(username)}/k2m-secrets with "
        f"{', '.join(needed)}"
    )
