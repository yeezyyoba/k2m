"""``k2m modal ...``: run a config on Modal alone (hidden; for testing Phase 7).

Like ``k2m kaggle``, these commands exercise one platform on its own until
``k2m run`` (Phase 8) uses both.

* ``k2m modal run``: check, deploy, start, follow and report the outcome.
* ``k2m modal attach``: follow the newest call again, from any terminal.
* ``k2m modal status``: is it running, at which step, and what has it cost?
* ``k2m modal stop``: save a checkpoint and stop.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from k2m.cli.app import app
from k2m.cli.live import ConfigOption, LiveLog, LiveWait, fail, out, print_outcome
from k2m.config.loader import CONFIG_FILENAME, load_config
from k2m.errors import K2mError
from k2m.modal_runner.cost import format_usd
from k2m.modal_runner.runner import ModalRun, ModalRunner, Progress

modal_app = typer.Typer(
    help="Run a config on Modal alone (for testing; `k2m run` will do this for you).",
    no_args_is_help=True,
)
app.add_typer(modal_app, name="modal", hidden=True)

FollowOption = Annotated[
    bool, typer.Option("--follow/--no-follow", help="Stream the run's log while it runs.")
]

#: Builds the runner; tests replace it.
make_runner: Callable[..., ModalRunner] = ModalRunner


def log_command(run: ModalRun) -> list[str]:
    """The command that streams a call's log."""
    return [
        sys.executable, "-m", "modal", "app", "logs", run.call.app_name,
        "--follow", "--function-call", run.call.call_id,
    ]  # fmt: skip


def describe_progress(progress: Progress) -> str:
    """Progress as one short text, e.g. ``step 120 · $0.03 of $25 spent``."""
    step = f"step {progress.step} · " if progress.step is not None else ""
    return f"{step}{format_usd(progress.usd)} of ${progress.cap_usd:g} spent"


def _follow(runner: ModalRunner, run: ModalRun, live: LiveWait, follow: bool) -> None:
    """Follow a call to its end, print the outcome and exit with its code."""
    logs: list[LiveLog] = []
    if follow:
        live.follow = lambda: logs.append(LiveLog(log_command(run)))

    def show(progress: Progress) -> None:
        """Put the latest step and cost in the status line."""
        live.detail = describe_progress(progress)

    try:
        with live.status:
            run = runner.wait(run, on_progress=show)
    except KeyboardInterrupt:
        out.print(
            "Stopped following; the run goes on on Modal. `k2m modal attach` follows it again, "
            "`k2m modal stop` stops it."
        )
        raise typer.Exit(code=0) from None
    finally:
        for log in logs:
            log.stop(drain=5.0 if run.outcome is not None else 0.0)
    assert run.outcome is not None
    print_outcome(run.outcome)
    out.print(
        f"Cost of this run on Modal so far: {format_usd(runner.ledger.spent_usd)} (estimate)",
        highlight=False,
    )
    raise typer.Exit(code=run.outcome.exit_code)


def _runner(config: Path, poll: float) -> tuple[ModalRunner, LiveWait]:
    """The runner for a config, wired to a live status line."""
    live = LiveWait(out.status("starting", spinner="dots"), "Modal")
    runner = make_runner(
        load_config(config),
        config,
        on_event=live.on_event,
        poll=poll,
        sleep=live.sleep,
        show_build=True,
    )
    return runner, live


@modal_app.command("run")
def run_command(
    config: ConfigOption = Path(CONFIG_FILENAME),
    wait: Annotated[
        bool, typer.Option("--wait/--no-wait", help="Follow the run until it ends.")
    ] = True,
    follow: FollowOption = True,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Check, copy the data and pack, but start nothing.")
    ] = False,
    poll: Annotated[float, typer.Option(help="Seconds between checks.", min=2)] = 10.0,
) -> None:
    """Run (or resume) the config on Modal and report how the run ended."""
    try:
        runner, live = _runner(config, poll)
        prepared = runner.prepare()
        if dry_run:
            out.print("Ready to run (nothing was started).")
            return
        run = runner.start(prepared)
        if not wait:
            out.print("The run goes on without this terminal. Follow it with `k2m modal attach`.")
            return
        _follow(runner, run, live, follow)
    except K2mError as exc:
        raise fail(exc) from exc


@modal_app.command("attach")
def attach_command(
    config: ConfigOption = Path(CONFIG_FILENAME),
    follow: FollowOption = True,
    poll: Annotated[float, typer.Option(help="Seconds between checks.", min=2)] = 10.0,
) -> None:
    """Follow the run's newest call on Modal until it ends."""
    try:
        runner, live = _runner(config, poll)
        _follow(runner, runner.last_run(), live, follow)
    except K2mError as exc:
        raise fail(exc) from exc


@modal_app.command("status")
def status_command(config: ConfigOption = Path(CONFIG_FILENAME)) -> None:
    """Show whether the run is going on Modal, its latest step and its cost."""
    try:
        runner, _ = _runner(config, 10.0)
        run = runner.last_run()
        end = runner.launcher.poll(run.call.call_id)
        if end is None:
            out.print(f"running · {describe_progress(runner.progress(run))}", highlight=False)
        else:
            outcome = runner.collect(run, end).outcome
            assert outcome is not None
            print_outcome(outcome)
            out.print(
                f"Cost so far: {format_usd(runner.ledger.spent_usd)} (estimate)", highlight=False
            )
        if run.url:
            out.print(escape(run.url), highlight=False)
    except K2mError as exc:
        raise fail(exc) from exc


@modal_app.command("stop")
def stop_command(config: ConfigOption = Path(CONFIG_FILENAME)) -> None:
    """Ask the run to save a checkpoint and stop."""
    try:
        runner, _ = _runner(config, 10.0)
        run = runner.last_run()
        if runner.launcher.poll(run.call.call_id) is not None:
            out.print("The run is not going on Modal; nothing to stop.")
            return
        runner.stop(run)
    except K2mError as exc:
        raise fail(exc) from exc
    out.print("Asked the run to stop. It saves a checkpoint first; check with `k2m modal status`.")
