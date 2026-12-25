"""Upload ``data.local_path`` as a private Kaggle dataset, only when it changed.

Training data is usually large and rarely changes, so it does not travel in the
kernel script (:mod:`k2m.kaggle.package`). It is uploaded once as a private
dataset and attached to every kernel. On Kaggle its folder is in the
``K2M_DATA_DIR`` environment variable.

To skip unchanged uploads, k2m hashes the folder (every file's path and
contents) and remembers the hash of the last upload in ``.k2m/state.json``
next to ``k2m.yaml``. The upload is skipped when the hash matches **and** the
dataset still exists on Kaggle.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from pathlib import Path

from k2m.config.models import K2mConfig
from k2m.errors import KaggleError
from k2m.kaggle.cli import KaggleCli
from k2m.kaggle.datasets import dataset_status, upload, wait_until_ready, write_metadata
from k2m.kaggle.metadata import data_dataset_slug

logger = logging.getLogger(__name__)

#: Local record of uploaded hashes, relative to the project folder.
STATE_FILE = Path(".k2m") / "state.json"


def folder_hash(folder: Path) -> str:
    """A SHA-256 over every file's relative path and contents, in sorted order.

    Renaming, adding, removing or editing any file changes it; touching a file
    does not.
    """
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode("utf-8") + b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _read_state(path: Path) -> dict[str, dict[str, str]]:
    """The saved state, or an empty one if the file is missing or damaged."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _remember(path: Path, ref: str, digest: str) -> None:
    """Record that ``ref`` now holds the data with hash ``digest``."""
    state = _read_state(path)
    state.setdefault("kaggle_datasets", {})[ref] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def data_dataset_ref(config: K2mConfig, username: str) -> str | None:
    """The dataset to attach for the run's data, or ``None`` if it has none.

    ``data.kaggle_dataset`` wins; otherwise ``data.local_path`` is uploaded to
    ``<username>/k2m-<run_name>-data``.
    """
    if config.data.kaggle_dataset:
        return config.data.kaggle_dataset
    if config.data.local_path is not None:
        return f"{username}/{data_dataset_slug(config.run_name)}"
    return None


def sync_data(
    cli: KaggleCli, config: K2mConfig, project_dir: Path, username: str
) -> tuple[str | None, str]:
    """Make sure the run's data is on Kaggle, uploading only if it changed.

    Args:
        cli: The Kaggle CLI.
        config: The loaded config (paths absolute).
        project_dir: Folder holding ``k2m.yaml``, where ``.k2m/state.json`` lives.
        username: The Kaggle account.

    Returns:
        ``(dataset ref or None, what happened)``, where what happened is
        ``none``, ``attached``, ``unchanged``, ``created`` or ``versioned``.

    Raises:
        KaggleError: If the data folder is missing or empty, or the upload fails.
    """
    ref = data_dataset_ref(config, username)
    local = config.data.local_path
    if ref is None:
        return None, "none"
    if local is None:
        return ref, "attached"  # an existing dataset, used as it is
    if not local.is_dir() or not any(local.iterdir()):
        raise KaggleError(
            f"data.local_path {local} is missing or empty",
            hint="Point data.local_path at the folder that holds your training data.",
        )
    if ref.split("/", 1)[0] != username:
        raise KaggleError(
            f"cannot upload {local} to {ref}: that dataset belongs to another account",
            hint="Remove data.kaggle_dataset to let k2m create its own, or use your username.",
        )
    state_path = project_dir / STATE_FILE
    digest = folder_hash(local)
    known = _read_state(state_path).get("kaggle_datasets", {}).get(ref)
    if known == digest and dataset_status(cli, ref) is not None:
        logger.info("data unchanged since the last upload; using %s as it is", ref)
        return ref, "unchanged"

    with tempfile.TemporaryDirectory(prefix="k2m-data-") as tmp:
        staging = Path(tmp)
        # Links instead of copies: the CLI reads through them, and large data is not copied.
        for child in sorted(local.iterdir()):
            (staging / child.name).symlink_to(child.resolve())
        write_metadata(staging, ref)
        action = upload(cli, staging, ref, message=f"k2m: data {digest[:12]}")
    wait_until_ready(cli, ref)
    _remember(state_path, ref, digest)
    return ref, action
