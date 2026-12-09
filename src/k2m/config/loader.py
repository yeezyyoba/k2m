"""Read a ``k2m.yaml`` file and turn it into a :class:`~k2m.config.models.K2mConfig`.

Relative paths in the file (``script``, ``requirements``, ``data.local_path``
and ``storage.path``) are resolved against the folder that holds the config
file, not the folder you run ``k2m`` from. That way the same config works
wherever you call it from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from k2m.config.models import K2mConfig
from k2m.errors import ConfigError

#: File name ``k2m`` looks for when no config path is given.
CONFIG_FILENAME = "k2m.yaml"


def load_config(path: Path | str = CONFIG_FILENAME) -> K2mConfig:
    """Load and validate a k2m config file.

    Args:
        path: Path to the YAML file. Defaults to ``k2m.yaml`` in the current
            folder.

    Returns:
        The validated configuration, with relative paths made absolute.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, is not a
            mapping at the top level, or fails validation. The message lists
            every problem found, one per line.

    Example:
        >>> cfg = load_config("examples/k2m.example.yaml")  # doctest: +SKIP
        >>> cfg.run_name  # doctest: +SKIP
        'mnist-demo'
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(
            f"config file not found: {config_path}",
            hint=f"create one, or point to it with --config (expected '{CONFIG_FILENAME}')",
        )

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{config_path} is not valid YAML:\n{exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(
            f"{config_path} must contain a YAML mapping (key: value pairs) at the top level"
        )

    try:
        config = K2mConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(
            f"{config_path} has {exc.error_count()} problem(s):\n{_format_errors(exc)}"
        ) from exc

    return _resolve_paths(config, base_dir=config_path.resolve().parent)


#: Prefix pydantic adds to messages from our own ``ValueError``s. It adds nothing
#: for the reader, so it is removed.
_VALUE_ERROR_PREFIX = "Value error, "


def _format_errors(exc: ValidationError) -> str:
    """Turn pydantic's errors into ``  - field.path: message`` lines."""
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "(top level)"
        message = error["msg"].removeprefix(_VALUE_ERROR_PREFIX)
        lines.append(f"  - {location}: {message}")
    return "\n".join(lines)


def _resolve_paths(config: K2mConfig, *, base_dir: Path) -> K2mConfig:
    """Return a copy of ``config`` with relative paths anchored at ``base_dir``."""

    def anchor(p: Path) -> Path:
        """Make ``p`` absolute relative to ``base_dir``; keep it if already absolute."""
        return p if p.is_absolute() else (base_dir / p).resolve()

    update: dict[str, Any] = {"script": anchor(config.script)}
    if config.requirements is not None:
        update["requirements"] = anchor(config.requirements)
    if config.data.local_path is not None:
        update["data"] = config.data.model_copy(
            update={"local_path": anchor(config.data.local_path)}
        )
    if config.storage.path is not None:
        update["storage"] = config.storage.model_copy(update={"path": anchor(config.storage.path)})
    return config.model_copy(update=update)
