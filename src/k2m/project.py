"""Create a project's ``k2m.yaml``, for ``k2m init``."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError

from k2m.config.loader import format_errors
from k2m.config.models import K2mConfig
from k2m.errors import ConfigError

#: The script a new project starts with.
STARTER = Path(__file__).parent / "templates" / "train.py"


@dataclass(frozen=True)
class Answers:
    """What ``k2m init`` found out about the project.

    Attributes:
        run_name: Name of the run.
        script: The training script, relative to the project folder.
        username: Kaggle username, if known.
        kaggle_gpu: Train on a GPU on Kaggle.
        modal_gpu: GPU type on Modal, or ``none``.
        volume: Modal Volume for checkpoints.
        requirements: Whether the project has a ``requirements.txt``.
        spend_cap_usd: The most the run may cost on Modal.
        every_steps: Steps between checkpoints.
    """

    run_name: str
    script: str = "train.py"
    username: str | None = None
    kaggle_gpu: bool = True
    modal_gpu: str = "L4"
    volume: str = "k2m-checkpoints"
    requirements: bool = False
    spend_cap_usd: float = 10.0
    every_steps: int = 500


def slug(name: str) -> str:
    """Turn a folder name into a valid run name.

    Example:
        >>> slug("My Project_v2"), slug("ሙከራ")
        ('my-project-v2', 'my-run')
    """
    cleaned = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:50].strip("-")
    return cleaned or "my-run"


def guess_script(folder: Path) -> str | None:
    """The project's training script: ``train.py``, or the only ``.py`` file; else ``None``."""
    scripts = sorted(path.name for path in folder.glob("*.py"))
    if "train.py" in scripts:
        return "train.py"
    return scripts[0] if len(scripts) == 1 else None


def config_text(answers: Answers) -> str:
    """The contents of ``k2m.yaml``, with a comment on every line that matters.

    Raises:
        ConfigError: If an answer is not valid, listing every problem.
    """

    def quoted(text: str) -> str:
        """Quote free text so YAML cannot read it as something else, such as a number."""
        return json.dumps(text, ensure_ascii=False)

    requirements = (
        "requirements: requirements.txt  # installed on both platforms\n"
        if answers.requirements
        else "# requirements: requirements.txt  # packages your script needs, on both platforms\n"
    )
    username = (
        f"  username: {quoted(answers.username)}\n"
        if answers.username
        else "  # username: your-name    # needed: your Kaggle username\n"
    )
    text = (
        "# Settings for k2m. Every option: https://github.com/yeezyyoba/k2m/blob/main/docs/config.md\n"
        "# Train with:  k2m run\n"
        f"run_name: {quoted(answers.run_name)}  # change it to train again from the beginning\n"
        f"script: {quoted(answers.script)}\n"
        f"{requirements}"
        "\n"
        "# data:\n"
        "#   local_path: ./data      # copied to both platforms; see K2M_DATA_DIR in the docs\n"
        "\n"
        "storage:                    # where checkpoints are kept, so both platforms reach them\n"
        "  backend: modal_volume\n"
        f"  volume: {quoted(answers.volume)}\n"
        "\n"
        "checkpoint:\n"
        f"  every_steps: {answers.every_steps}\n"
        "  keep_last: 3\n"
        "\n"
        "kaggle:\n"
        f"{username}"
        f"  accelerator: {'gpu' if answers.kaggle_gpu else 'none'}\n"
        "  time_budget_hours: 11.5   # move on before Kaggle's 12-hour limit\n"
        "  queue_timeout_minutes: 30 # move on if Kaggle has not started by then\n"
        "\n"
        "modal:\n"
        f"  gpu: {quoted(answers.modal_gpu)}  # none = CPU; GPUs need a payment method on Modal\n"
        f"  spend_cap_usd: {answers.spend_cap_usd:g}  # the run stops before it costs more\n"
    )
    try:
        K2mConfig.model_validate(yaml.safe_load(text))
    except ValidationError as exc:
        raise ConfigError(
            f"these answers do not make a valid k2m.yaml:\n{format_errors(exc)}"
        ) from exc
    return text
