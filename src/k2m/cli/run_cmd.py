"""``k2m run``, ``resume``, ``status`` and ``stop``: one run across both platforms.

* ``k2m run``: train on Kaggle and move to Modal when Kaggle cannot go on.
  Running it again continues where the run stands.
* ``k2m resume``: the same, but only for a run that exists.
* ``k2m status``: where the run stands and what happened so far.
* ``k2m stop``: save a checkpoint and stop, on either platform.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape
from rich.table import Table

from k2m.cli.app import app
from k2m.cli.live import ConfigOption, LiveLog, LiveWait, fail, out
from k2m.cli.modal_cmd import describe_progress
from k2m.config.loader import CONFIG_FILENAME, load_config
from k2m.config.models import K2mConfig
from k2m.controller.machine import Controller
from k2m.controller.state import Attempt, Phase, RunState, StateStore
from k2m.errors import K2mError
from k2m.exitcodes import ExitCode
from k2m.kaggle.runner import KaggleRunner
from k2m.modal_runner.cost import format_usd
from k2m.modal_runner.ledger import Ledger
from k2m.modal_runner.runner import WORK_DIR as MODAL_DIR
from k2m.modal_runner.runner import ModalRunner, Progress
from k2m.runtime.heartbeat import read_step
from k2m.runtime.owner import request_stop

#: Build the runners; tests replace them.
make_kaggle: Callable[..., KaggleRunner] = KaggleRunner
make_modal: Callable[..., ModalRunner] = ModalRunner

FollowOption = Annotated[
    bool, typer.Option("--follow/--no-follow", help="Stream the run's log while it runs.")
]
PollOption = Annotated[float, typer.Option(help="Seconds between checks.", min=2)]

_STYLES = {
    Phase.COMPLETE: "bold green",
    Phase.FAILED: "bold red",
    Phase.CAPPED: "bold yellow",
    Phase.STOPPED: "bold yellow",
}


def attempt_log_command(attempt: Attempt, run_name: str, kaggle: str) -> list[str]:
    """The command that streams an attempt's log; ``kaggle`` is the Kaggle CLI's path."""
    if attempt.platform == "kaggle":
        return [kaggle, "kernels", "logs", "-f", attempt.reference]
    return [
        sys.executable, "-m", "modal", "app", "logs", f"k2m-{run_name}",
        "--follow", "--function-call", attempt.reference,
    ]  # fmt: skip


def exit_code(state: RunState) -> int:
    """The process exit code for a run that has ended."""
    if state.phase is Phase.COMPLETE:
        return ExitCode.SUCCESS
    if state.phase is Phase.CAPPED:
        return ExitCode.BUDGET_REACHED
    if state.phase is Phase.STOPPED:
        return ExitCode.INTERRUPTED
    last = state.attempts[-1].kind if state.attempts else None
    return ExitCode.USER_ERROR if last == "user_error" else ExitCode.K2M_ERROR


def _control(config: Path, follow: bool, poll: float, *, only_resume: bool) -> None:
    """Run the controller with a live display, and exit with the run's code."""
    status = out.status("starting", spinner="dots")
    live = LiveWait(status, "Kaggle")

    @contextmanager
    def view(attempt: Attempt) -> Iterator[None]:
        """Show the status line and the log while an attempt is followed."""
        logs: list[LiveLog] = []
        live.begin(attempt.platform.capitalize(), attempt.started_unix)
        if follow:
            command = attempt_log_command(attempt, cfg.run_name, kaggle.cli.executable)
            live.follow = lambda: logs.append(LiveLog(command))
        try:
            with status:
                yield
            for log in logs:
                log.stop(drain=5.0)
        finally:
            for log in logs:
                log.stop()

    def show(step: int | None, progress: Progress | None) -> None:
        """Put the latest step, and on Modal the cost, in the status line."""
        if progress is not None:
            live.detail = describe_progress(progress)
        else:
            live.detail = f"step {step}" if step is not None else ""

    try:
        cfg = load_config(config)
        common = {"on_event": live.on_event, "poll": poll, "sleep": live.sleep}
        kaggle = make_kaggle(cfg, config, **common)
        controller = Controller(
            cfg,
            config,
            kaggle=kaggle,
            make_modal=lambda: make_modal(cfg, config, show_build=True, **common),
            on_event=live.on_event,
            on_progress=show,
            view=view,
        )
        state = controller.run(only_resume=only_resume)
    except KeyboardInterrupt:
        out.print(
            "\nStopped following. Training goes on where it is, but k2m can only move it to "
            "Modal while it is following: `k2m resume` continues, `k2m stop` stops the run."
        )
        raise typer.Exit(code=0) from None
    except K2mError as exc:
        raise fail(exc) from exc
    _print_end(cfg, config, state)
    raise typer.Exit(code=exit_code(state))


def _print_end(cfg: K2mConfig, config: Path, state: RunState) -> None:
    """Show how the run ended and what it cost."""
    out.print(
        f"[{_STYLES[state.phase]}]{state.phase.value.upper()}[/] {escape(state.reason)}",
        highlight=False,
    )
    spent = _spent(cfg, config)
    if spent:
        out.print(f"Modal cost: {format_usd(spent)} (estimate)", highlight=False)


def _spent(cfg: K2mConfig, config: Path) -> float:
    """Estimated Modal cost of the run so far."""
    return Ledger(config.resolve().parent / MODAL_DIR / cfg.run_name / "calls.json").spent_usd


@app.command("run")
def run_command(
    config: ConfigOption = Path(CONFIG_FILENAME),
    follow: FollowOption = True,
    poll: PollOption = 15.0,
) -> None:
    """Train on Kaggle, and move to Modal from the last checkpoint when Kaggle cannot go on.

    Running it again continues the run where it stands.
    """
    _control(config, follow, poll, only_resume=False)


@app.command("resume")
def resume_command(
    config: ConfigOption = Path(CONFIG_FILENAME),
    follow: FollowOption = True,
    poll: PollOption = 15.0,
) -> None:
    """Continue controlling a run, for example after closing the terminal."""
    _control(config, follow, poll, only_resume=True)


@app.command("status")
def status_command(config: ConfigOption = Path(CONFIG_FILENAME)) -> None:
    """Show where the run stands, and every attempt so far."""
    try:
        cfg = load_config(config)
        state = StateStore(config.resolve().parent, cfg.run_name).load()
        if state is None:
            out.print(f"Run {escape(repr(cfg.run_name))} has not been started. Start: `k2m run`")
            return
        step = None
        if state.live is not None:
            storage = make_kaggle(cfg, config).storage
            step = read_step(storage, cfg.run_name, state.live.started_unix)
        spent = _spent(cfg, config)
    except K2mError as exc:
        raise fail(exc) from exc
    line = f"{cfg.run_name}: [bold]{state.phase.value}[/]"
    if step is not None:
        line += f" · step {step}"
    out.print(line + (f" · {escape(state.reason)}" if state.reason else ""), highlight=False)
    table = Table("#", "platform", "started", "length", "ended", "step")
    for number, attempt in enumerate(state.attempts, 1):
        end = attempt.ended_unix if attempt.ended_unix is not None else time.time()
        table.add_row(
            str(number),
            attempt.platform,
            time.strftime("%Y-%m-%d %H:%M", time.localtime(attempt.started_unix)),
            _length(end - attempt.started_unix),
            escape(attempt.message) if attempt.ended_unix is not None else "[green]going[/]",
            "" if attempt.resume_step is None else str(attempt.resume_step),
        )
    out.print(table)
    if spent:
        out.print(f"Modal cost: {format_usd(spent)} (estimate)", highlight=False)
    if state.live is not None and state.live.url:
        out.print(escape(state.live.url), highlight=False)


@app.command("stop")
def stop_command(config: ConfigOption = Path(CONFIG_FILENAME)) -> None:
    """Save a checkpoint and stop the run, on Kaggle or Modal."""
    try:
        cfg = load_config(config)
        state = StateStore(config.resolve().parent, cfg.run_name).load()
        if state is None or not state.phase.active:
            out.print("The run is not going; nothing to stop.")
            return
        request_stop(make_kaggle(cfg, config).storage, cfg.run_name)
        if state.live is not None and state.live.platform == "modal":
            modal = make_modal(cfg, config)
            modal.stop(modal.find_run(state.live.reference))
            where = "Modal saves a checkpoint and stops within seconds."
        else:
            # Kaggle has no cancel command; the script checks for this request itself.
            wait = f"{cfg.checkpoint.heartbeat_seconds:.0f} seconds"
            where = f"Kaggle's script sees this within about {wait}, saves and stops."
    except K2mError as exc:
        raise fail(exc) from exc
    out.print(f"Asked the run to stop. {where}")
    out.print("`k2m resume` shows how it ended; `k2m run` afterwards continues training.")


def _length(seconds: float) -> str:
    """Seconds as hours and minutes.

    Example:
        >>> _length(75), _length(7500)
        ('1m 15s', '2h 05m')
    """
    minutes, secs = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {secs:02d}s"
