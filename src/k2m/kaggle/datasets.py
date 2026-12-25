"""Create, update and wait for private Kaggle datasets.

Shared by the data upload (:mod:`k2m.kaggle.dataset`) and the secrets dataset
(:mod:`k2m.kaggle.secrets`). A dataset is uploaded from a folder that holds
the files and a ``dataset-metadata.json``; k2m builds that folder in a
temporary place so nothing is written into the user's own folders.

A new dataset or version is not usable straight away: Kaggle processes it
first. :func:`wait_until_ready` polls ``kaggle datasets status`` so a kernel
is never pushed against a dataset that is still being processed.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

from k2m.errors import KaggleError
from k2m.kaggle.cli import KaggleCli, classify_failure, looks_like_error

logger = logging.getLogger(__name__)

#: Processing states ``kaggle datasets status`` prints.
_STATUSES = {"ready", "pending", "running", "error", "unknown"}

#: Seconds to wait for Kaggle to finish processing a dataset.
READY_TIMEOUT = 15 * 60.0


def dataset_status(cli: KaggleCli, ref: str) -> str | None:
    """The dataset's processing status (``ready``, ``pending``, ``error``), or ``None`` if missing.

    Raises:
        KaggleError: For failures other than "not found" (for example a bad token).
    """
    result = cli.run("datasets", "status", ref, timeout=60)
    text = result.output.strip()
    lowered = text.lower()
    word = lowered.strip("\"' ")
    if result.ok and word in _STATUSES:
        return word  # checked first: "error" alone is a status, not a failed command
    if any(word in lowered for word in ("404", "not found", "does not exist")):
        return None
    if not result.ok or looks_like_error(text):
        raise classify_failure(result)
    return lowered.split()[-1].strip("\"'") if lowered else "unknown"


def write_metadata(folder: Path, ref: str) -> None:
    """Write the ``dataset-metadata.json`` Kaggle needs to create ``ref``."""
    slug = ref.split("/", 1)[1]
    metadata = {"title": slug, "id": ref, "licenses": [{"name": "CC0-1.0"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def upload(cli: KaggleCli, folder: Path, ref: str, *, message: str) -> str:
    """Create ``ref`` from ``folder``, or add a new version if it already exists.

    New datasets are private: ``kaggle datasets create`` makes private datasets
    unless ``--public`` is passed. Sub-folders are uploaded as zip files, which
    Kaggle unpacks.

    Args:
        cli: The Kaggle CLI.
        folder: Files plus ``dataset-metadata.json``.
        ref: ``owner/slug``.
        message: Version note shown on Kaggle.

    Returns:
        ``"created"`` or ``"versioned"``.
    """
    if dataset_status(cli, ref) is None:
        cli.check("datasets", "create", "-p", str(folder), "--dir-mode", "zip", timeout=3600)
        logger.info("created private dataset %s", ref)
        return "created"
    cli.check(
        "datasets", "version", "-p", str(folder), "-m", message, "--dir-mode", "zip",
        timeout=3600,
    )  # fmt: skip
    logger.info("uploaded a new version of %s", ref)
    return "versioned"


def wait_until_ready(
    cli: KaggleCli,
    ref: str,
    *,
    timeout: float = READY_TIMEOUT,
    poll: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Wait until Kaggle has processed the dataset.

    Raises:
        KaggleError: If processing fails, or takes longer than ``timeout``.
    """
    deadline = clock() + timeout
    while True:
        status = dataset_status(cli, ref)
        if status == "ready":
            return
        if status is not None and "error" in status:
            raise KaggleError(
                f"Kaggle could not process dataset {ref} (status {status})",
                hint=f"Open https://www.kaggle.com/datasets/{ref} to see what went wrong.",
            )
        if clock() >= deadline:
            raise KaggleError(
                f"dataset {ref} was still {status or 'missing'} after {timeout / 60:.0f} minutes",
                hint="Kaggle may be busy; run the command again later.",
                kind="timeout",
            )
        sleep(poll)
