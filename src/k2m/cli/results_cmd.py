"""``k2m list``, ``logs`` and ``download``: look at runs and get their results.

* ``k2m list``: every run started from a folder.
* ``k2m logs``: a run's training log, live while it is going.
* ``k2m download``: a run's newest checkpoint, or only the model's weights.
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape
from rich.table import Table

from k2m.cli.app import app
from k2m.cli.live import ConfigOption, fail, out
from k2m.cli.run_cmd import attempt_log_command
from k2m.config.loader import CONFIG_FILENAME, load_config
from k2m.controller.state import Attempt, ControllerError, StateStore
from k2m.errors import K2mError
from k2m.kaggle.cli import KaggleCli
from k2m.kaggle.output import LogFilter, LogFollower, log_lines
from k2m.modal_runner.cost import format_usd
from k2m.results import (
    download_checkpoint,
    extract_model,
    find_checkpoint,
    list_runs,
    pick_attempt,
    saved_log,
)
from k2m.storage.base import Storage
from k2m.storage.factory import make_storage

#: Connect to the platforms; tests replace them.
open_storage: Callable[..., Storage] = make_storage
make_cli: Callable[[], KaggleCli] = KaggleCli
follow_log: Callable[..., LogFollower] = LogFollower
run_command: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run


@app.command("list")
def list_command(
    folder: Annotated[Path, typer.Argument(help="The project folder.")] = Path(),
) -> None:
    """List the runs started from a folder, newest first."""
    runs = list_runs(folder)
    if not runs:
        out.print(f"No runs in {escape(str(folder.resolve()))}. Start one: `k2m run`")
        return
    table = Table("run", "state", "platforms", "step", "Modal cost", "last change")
    for run in runs:
        if run.state is None:
            table.add_row(escape(run.name), "[red]unreadable[/]", "", "", "", "")
            continue
        platforms: list[str] = []
        for attempt in run.state.attempts:
            if not platforms or platforms[-1] != attempt.platform:
                platforms.append(attempt.platform)
        table.add_row(
            escape(run.name),
            run.state.phase.value + (" (going)" if run.state.live is not None else ""),
            " → ".join(platforms),
            "" if run.step is None else str(run.step),
            "?" if run.usd is None else format_usd(run.usd),
            time.strftime("%Y-%m-%d %H:%M", time.localtime(run.updated_unix)),
        )
    out.print(table)


def modal_log_command(attempt: Attempt, run_name: str, tail: int) -> list[str]:
    """The command that prints an ended Modal attempt's log."""
    command = [
        sys.executable, "-m", "modal", "app", "logs", f"k2m-{run_name}",
        "--function-call", attempt.reference, "--tail", str(tail),
        "--since", _utc(attempt.started_unix),
    ]  # fmt: skip
    if attempt.ended_unix is not None:
        command += ["--until", _utc(attempt.ended_unix + 60)]
    return command


def _utc(unix: float) -> str:
    """A time as Modal's CLI reads it.

    Example:
        >>> _utc(0)
        '1970-01-01T00:00:00+00:00'
    """
    return datetime.fromtimestamp(int(unix), timezone.utc).isoformat()


@app.command("logs")
def logs_command(
    config: ConfigOption = Path(CONFIG_FILENAME),
    attempt: Annotated[
        int | None,
        typer.Option("--attempt", "-a", help="Attempt number from `k2m status`.", min=1),
    ] = None,
    tail: Annotated[
        int, typer.Option("--tail", "-n", help="Show at most this many last lines.", min=1)
    ] = 1000,
) -> None:
    """Show the training log of the newest attempt, live if it is still going."""
    try:
        cfg = load_config(config)
        project = config.resolve().parent
        state = StateStore(project, cfg.run_name).load()
        if state is None:
            raise ControllerError(
                f"run {cfg.run_name!r} has not been started from this folder",
                hint="Start it with: k2m run",
            )
        number, chosen = pick_attempt(state, attempt)
        # Goes to stderr, so `k2m logs > train.log` holds only the log.
        typer.echo(f"attempt {number}, on {chosen.platform.capitalize()}", err=True)
        if chosen is state.live:
            _stream(chosen, cfg.run_name)
            return
        lines = saved_log(project, cfg.run_name, chosen)
        if not lines:
            lines = _fetch(chosen, cfg.run_name, tail)
    except K2mError as exc:
        raise fail(exc) from exc
    if not lines:
        typer.echo("The log is empty.", err=True)
    for line in lines[-tail:]:
        typer.echo(line)


def _stream(attempt: Attempt, run_name: str) -> None:
    """Print a running attempt's log until it ends or the user presses Ctrl+C."""
    kaggle = make_cli().executable if attempt.platform == "kaggle" else ""
    keep = LogFilter()
    follower = follow_log(
        attempt_log_command(attempt, run_name, kaggle),
        lambda line: typer.echo(line) if keep(line) else None,
    )
    try:
        while follower.thread.is_alive() and not keep.ended:
            time.sleep(0.2)
    except KeyboardInterrupt:
        typer.echo("\nStopped showing the log; the run goes on.", err=True)
    finally:
        follower.stop()


def _fetch(attempt: Attempt, run_name: str, tail: int) -> list[str]:
    """Ask the platform for an ended attempt's log.

    Raises:
        K2mError: If the platform does not have it.
    """
    if not attempt.reference:
        raise ControllerError("this attempt never started, so it has no log")
    if attempt.platform == "kaggle":
        version = f"/{attempt.version}" if attempt.version else ""
        done = make_cli().check(
            "kernels", "logs", f"{attempt.reference}{version}", timeout=300, attempts=3
        )
        return log_lines(done.output)
    result = run_command(
        modal_log_command(attempt, run_name, tail), capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise ControllerError(
            f"Modal did not return the log: {(result.stderr or result.stdout).strip()}",
            hint="Modal keeps logs for a limited time, and only while the app exists. "
            f"See the run's page: {attempt.url or 'https://modal.com/apps'}",
        )
    return log_lines(result.stdout)


@app.command("download")
def download_command(
    config: ConfigOption = Path(CONFIG_FILENAME),
    step: Annotated[
        int | None, typer.Option(help="Step to download (default: the newest checkpoint).", min=0)
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Where to put it (default: checkpoints/<run_name>)."),
    ] = None,
    model_only: Annotated[
        bool,
        typer.Option("--model-only", help="Also write model.pt with only the model's weights."),
    ] = False,
) -> None:
    """Download a checkpoint of the run, for example the trained model."""
    try:
        cfg = load_config(config)
        folder = output or config.resolve().parent / "checkpoints" / cfg.run_name
        with out.status("looking for checkpoints") as status:
            storage = open_storage(cfg.storage)
            manifest, key = find_checkpoint(storage, cfg.run_name, step)
            status.update(f"downloading step {manifest.step} ({manifest.size_bytes / 1e6:.1f} MB)")
            path = download_checkpoint(storage, manifest, key, folder)
            if model_only:
                path = extract_model(path)
    except K2mError as exc:
        raise fail(exc) from exc
    metrics = ", ".join(f"{name} {value:.4g}" for name, value in manifest.metrics.items())
    out.print(
        f"[green]✓[/] step {manifest.step}, saved on {manifest.platform.capitalize()}"
        + (f" ({escape(metrics)})" if metrics else ""),
        highlight=False,
    )
    typer.echo(path)
    load = f'torch.load("{path.name}")' + ("" if model_only else '["model"]')
    out.print(f"Load the weights with: model.load_state_dict({escape(load)})", highlight=False)
