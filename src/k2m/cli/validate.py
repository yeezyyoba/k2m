"""``k2m validate``: check a ``k2m.yaml`` without starting anything.

Prints a short summary of the run when the file is valid, or every problem
found when it is not. It never contacts Kaggle or Modal, so it is safe to run
any time, for example in CI or a pre-commit hook.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from k2m.cli.app import app
from k2m.config.loader import CONFIG_FILENAME, load_config
from k2m.config.models import K2mConfig
from k2m.errors import ConfigError
from k2m.exitcodes import ExitCode

# Problems go to stderr so `k2m validate > summary.txt` keeps only the summary.
_out = Console()
_err = Console(stderr=True)


@app.command()
def validate(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to the k2m config file."),
    ] = Path(CONFIG_FILENAME),
) -> None:
    """Check a k2m.yaml file and print a summary of the run it describes."""
    try:
        cfg = load_config(config)
    except ConfigError as exc:
        # Escape the message: config errors can contain square brackets (regex
        # patterns, YAML lists) that Rich would otherwise treat as markup tags.
        _err.print(f"[bold red]Invalid config:[/] {escape(exc.message)}", highlight=False)
        if exc.hint:
            _err.print(f"[yellow]Hint:[/] {escape(exc.hint)}", highlight=False)
        raise typer.Exit(code=ExitCode.K2M_ERROR) from exc

    _out.print(_summary(cfg))
    _out.print(f"[green]✓[/] {config} is valid.")


def _summary(cfg: K2mConfig) -> Table:
    """Build a two-column table describing the run.

    Args:
        cfg: A validated configuration.

    Returns:
        A Rich table ready to print.
    """
    table = Table(title=f"k2m run: {cfg.run_name}", show_header=False)
    table.add_column("setting", style="bold")
    table.add_column("value")
    table.add_row("script", str(cfg.script))
    table.add_row("storage", _describe_storage(cfg))
    table.add_row(
        "checkpoints",
        f"every {cfg.checkpoint.every_steps} steps, keep last {cfg.checkpoint.keep_last}",
    )
    if cfg.kaggle.enabled:
        kaggle = f"{cfg.kaggle.accelerator}, hand off after {cfg.kaggle.time_budget_hours} h"
    else:
        kaggle = "disabled (start on Modal)"
    table.add_row("kaggle", kaggle)
    table.add_row(
        "modal",
        f"{cfg.modal.gpu}, {cfg.modal.time_budget_hours} h per call, "
        f"spend cap ${cfg.modal.spend_cap_usd:g}",
    )
    return table


def _describe_storage(cfg: K2mConfig) -> str:
    """Describe the storage backend in one line."""
    storage = cfg.storage
    if storage.backend == "modal_volume":
        return f"Modal Volume '{storage.volume}'"
    if storage.backend == "hf_hub":
        return f"Hugging Face repo '{storage.repo_id}'"
    return f"local folder {storage.path}"
