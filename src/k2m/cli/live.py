"""Terminal output shared by ``k2m kaggle`` and ``k2m modal``.

Progress events, errors with hints, the status line that keeps moving while k2m
waits, the streamed log, and the final outcome look the same on both platforms.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.status import Status

from k2m.errors import K2mError
from k2m.exitcodes import ExitCode
from k2m.kaggle.output import LogFilter, LogFollower
from k2m.runs import Event, Outcome, OutcomeKind

out = Console()
err = Console(stderr=True)

ConfigOption = Annotated[Path, typer.Option("--config", "-c", help="Path to the k2m config file.")]

_STYLES = {
    OutcomeKind.COMPLETE: "bold green",
    OutcomeKind.HANDOFF: "bold yellow",
    OutcomeKind.CAP_REACHED: "bold yellow",
    OutcomeKind.USER_ERROR: "bold red",
    OutcomeKind.K2M_ERROR: "bold red",
}


def fail(exc: K2mError) -> typer.Exit:
    """Print a k2m error and its hint, and return the exit to raise."""
    err.print(f"[bold red]Error:[/] {escape(exc.message)}", highlight=False)
    if exc.hint:
        err.print(f"[yellow]Hint:[/] {escape(exc.hint)}", highlight=False)
    return typer.Exit(code=ExitCode.K2M_ERROR)


def print_event(event: Event) -> None:
    """Show one progress event."""
    mark = {"warning": "[yellow]![/]", "info": "[dim]·[/]"}.get(event.kind, "[green]✓[/]")
    out.print(f"{mark} {escape(event.message)}", highlight=False)


def print_outcome(outcome: Outcome) -> None:
    """Show how the run ended."""
    label = outcome.kind.value.upper()
    out.print(f"[{_STYLES[outcome.kind]}]{label}[/] {escape(outcome.message)}", highlight=False)


class LiveLog:
    """Stream a log command under the status line, without the platform's noise.

    Args:
        command: A command that prints the log as it grows.
    """

    def __init__(self, command: list[str]) -> None:
        """Start streaming."""
        self.keep = LogFilter()
        self.follower = LogFollower(command, self._show)

    def _show(self, line: str) -> None:
        """Print one line, unless it is noise."""
        if self.keep(line):
            out.print(f"  [dim]│[/] {escape(line)}", highlight=False)

    def stop(self, drain: float = 0.0) -> None:
        """Stop streaming, first waiting up to ``drain`` seconds for the last lines."""
        end = time.monotonic() + drain
        while not self.keep.ended and self.follower.thread.is_alive() and time.monotonic() < end:
            time.sleep(0.1)
        self.follower.stop()


class LiveWait:
    """Keep a status line moving while waiting, and start the log when the run starts.

    The platform is polled every few seconds, but the line redraws every second
    with the state and the time since the start, so the terminal never looks frozen.

    Args:
        status: The status line.
        platform: ``Kaggle`` or ``Modal``.
        follow: Starts log streaming, or ``None`` for no log.
    """

    def __init__(
        self, status: Status, platform: str, follow: Callable[[], None] | None = None
    ) -> None:
        """Remember the status line and the function that starts log streaming."""
        self.status = status
        self.platform = platform
        self.state = "starting"
        self.detail = ""
        self.started = time.monotonic()
        self.follow = follow

    def begin(self, platform: str, started_unix: float) -> None:
        """Start showing another attempt, with the time it has already been going."""
        self.platform = platform
        self.state = "starting"
        self.detail = ""
        self.started = time.monotonic() - max(0.0, time.time() - started_unix)

    def on_event(self, event: Event) -> None:
        """Print events; start streaming the log once the run is running."""
        print_event(event)
        if event.state is not None:
            self.state = event.state
            if event.state == "running" and self.follow is not None:
                self.follow()
                self.follow = None

    def sleep(self, seconds: float) -> None:
        """Wait ``seconds``, redrawing the status line once a second."""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            minutes, secs = divmod(int(time.monotonic() - self.started), 60)
            detail = f"{self.detail} · " if self.detail else ""
            self.status.update(
                f"{self.platform}: [bold]{self.state}[/] · {minutes}m {secs:02d}s · "
                f"{detail}next check in {left:.0f}s"
            )
            time.sleep(min(1.0, left))
