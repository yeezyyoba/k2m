"""``k2m init`` and ``k2m check``: from an empty folder to a project that can run.

* ``k2m init``: ask a few questions and write ``k2m.yaml``. In a folder without a
  training script it also writes a small one that works. Then run the checks.
* ``k2m check``: is everything ready for ``k2m run``? Shows every problem, each
  with its fix, and starts nothing.
"""

from __future__ import annotations

import contextlib
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from k2m.checks import Check, Level, run_checks
from k2m.cli.app import app
from k2m.cli.live import ConfigOption, fail, out
from k2m.config.loader import CONFIG_FILENAME, load_config
from k2m.config.models import K2mConfig
from k2m.errors import ConfigError, K2mError
from k2m.exitcodes import ExitCode
from k2m.kaggle.auth import find_username, signed_in_username
from k2m.project import STARTER, Answers, config_text, guess_script, slug

#: Runs the checks; tests replace it.
check_project: Callable[[K2mConfig, Path], Iterator[Check]] = run_checks

_MARKS = {
    Level.OK: "[green]✓[/]",
    Level.WARNING: "[yellow]![/]",
    Level.PROBLEM: "[bold red]✗[/]",
}


def _show_checks(config: Path) -> int:
    """Run the checks and print each result; returns the number of problems."""
    problems = 0
    checks = check_project(load_config(config), config)
    while True:
        with out.status("checking"):
            check = next(checks, None)
        if check is None:
            return problems
        out.print(f"{_MARKS[check.level]} {check.name}: {escape(check.detail)}", highlight=False)
        if check.hint and check.level is not Level.OK:
            out.print(f"    [yellow]Fix:[/] {escape(check.hint)}", highlight=False)
        problems += check.level is Level.PROBLEM


@app.command("init")
def init_command(
    folder: Annotated[
        Path, typer.Argument(help="The project folder; created if it does not exist.")
    ] = Path(),
    script: Annotated[
        str | None, typer.Option(help="Training script, relative to the folder.")
    ] = None,
    run_name: Annotated[str | None, typer.Option(help="Name of the run.")] = None,
    username: Annotated[str | None, typer.Option(help="Your Kaggle username.")] = None,
    modal_gpu: Annotated[
        str | None, typer.Option(help="GPU on Modal (T4, L4, A10, A100...), or none for CPU.")
    ] = None,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Ask nothing; use the options and the defaults.")
    ] = False,
    force: Annotated[bool, typer.Option("--force", help="Replace an existing k2m.yaml.")] = False,
    check: Annotated[
        bool, typer.Option("--check/--no-check", help="Check the accounts afterwards.")
    ] = True,
) -> None:
    """Set up a project: write k2m.yaml, and a small training script if there is none."""

    def ask(question: str, given: str | None, default: str | None) -> str | None:
        """An option if given, the default with ``--yes``, otherwise the user's answer."""
        if given is not None or yes:
            return given if given is not None else default
        answer = typer.prompt(question, default=default or "", show_default=bool(default))
        return str(answer).strip() or None

    config = folder / CONFIG_FILENAME
    try:
        if config.exists() and not force:
            raise ConfigError(
                f"{config} already exists",
                hint="Edit it, or replace it with `k2m init --force`. `k2m check` checks it.",
            )
        found = guess_script(folder) if folder.is_dir() else None
        chosen = ask("Training script", script, found or "train.py") or "train.py"
        starter = not (folder / chosen).exists()
        name = ask("Name of this run", run_name, slug(folder.resolve().name))
        known = None
        with contextlib.suppress(K2mError):
            known = find_username()
        account = username or signed_in_username()  # a browser sign-in knows it
        if account is None:
            account = ask("Your Kaggle username (as in kaggle.com/<username>)", None, known)
        gpu = ask(
            "GPU on Modal (none = CPU, needs no payment method)",
            modal_gpu,
            "none" if starter else "L4",
        )
        text = config_text(
            Answers(
                run_name=name or "",
                script=chosen,
                username=account,
                kaggle_gpu=not starter,
                modal_gpu=gpu or "none",
                requirements=(folder / "requirements.txt").is_file(),
                spend_cap_usd=1.0 if starter else 10.0,
                every_steps=50 if starter else 500,
            )
        )
        (folder / chosen).parent.mkdir(parents=True, exist_ok=True)
        if starter:
            shutil.copyfile(STARTER, folder / chosen)
            out.print(
                f"[green]✓[/] wrote {escape(chosen)}, a small training script that works as it is"
            )
        config.write_text(text, encoding="utf-8")
        out.print(f"[green]✓[/] wrote {escape(str(config))}", highlight=False)
        problems = 0
        if check:
            out.print("\nIs everything ready?")
            problems = _show_checks(config)
    except K2mError as exc:
        raise fail(exc) from exc

    out.print("\n[bold]Next[/]")
    if folder.resolve() != Path.cwd():
        out.print(f"  cd {escape(str(folder))}", highlight=False)
    if problems:
        out.print("  k2m login    # if an account is marked ✗", highlight=False)
    if problems or not check:
        out.print("  k2m check    # after fixing what is marked ✗", highlight=False)
    out.print("  k2m run", highlight=False)


@app.command("check")
def check_command(config: ConfigOption = Path(CONFIG_FILENAME)) -> None:
    """Check that everything is ready for `k2m run`, without starting anything."""
    try:
        problems = _show_checks(config)
    except K2mError as exc:
        raise fail(exc) from exc
    if problems:
        out.print(f"[bold]{problems} to fix[/], then run `k2m check` again.")
        raise typer.Exit(code=ExitCode.K2M_ERROR)
    out.print("[bold green]Ready.[/] Train with: `k2m run`")
