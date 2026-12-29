"""The root ``k2m`` Typer application and its global options.

Running ``k2m`` with no arguments prints help. ``k2m --version`` prints the
installed version and exits.
"""

from __future__ import annotations

from typing import Annotated

import typer

from k2m import __version__

app = typer.Typer(
    name="k2m",
    help="Train on Kaggle's free GPU and fail over to Modal from the last checkpoint.",
    no_args_is_help=True,
    add_completion=False,
    # Typer's pretty tracebacks print local variables, which could include
    # tokens loaded from the environment. Keep plain tracebacks.
    pretty_exceptions_show_locals=False,
)


def _print_version(value: bool) -> None:
    """Print the version and stop when ``--version`` is passed.

    Args:
        value: ``True`` when the flag was given on the command line.

    Raises:
        typer.Exit: Always, after printing, when ``value`` is ``True``.
    """
    if value:
        typer.echo(f"k2m {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            help="Show the k2m version and exit.",
            callback=_print_version,
            is_eager=True,  # handle before any command runs or validates
        ),
    ] = False,
) -> None:
    """Train on Kaggle's free GPU and fail over to Modal from the last checkpoint."""


# Command modules register themselves on `app` when imported, in the order `k2m --help`
# lists them. Import them last, after `app` exists, so `k2m.cli.app:app` (the console
# script) has every command.
from k2m.cli import login_cmd as _login_cmd  # noqa: E402, F401, I001
from k2m.cli import setup_cmd as _setup_cmd  # noqa: E402, F401
from k2m.cli import validate as _validate  # noqa: E402, F401
from k2m.cli import run_cmd as _run_cmd  # noqa: E402, F401
from k2m.cli import results_cmd as _results_cmd  # noqa: E402, F401
from k2m.cli import kaggle_cmd as _kaggle_cmd  # noqa: E402, F401
from k2m.cli import modal_cmd as _modal_cmd  # noqa: E402, F401
