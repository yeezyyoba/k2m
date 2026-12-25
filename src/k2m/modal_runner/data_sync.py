"""Copy the training data to a Modal Volume, once per version of the data.

The data goes to its own Volume, ``k2m-<run_name>-data``, in a folder named after
the hash of its contents. A folder that is already there is complete and needs
no upload, whichever computer it came from; changed data gets a new folder, so a
call that is still running keeps the data it started with. A marker file is
uploaded last, in a separate batch, so an interrupted upload is never mistaken
for a complete one.

The container mounts the Volume read-only at ``/k2m-data`` and finds its data
folder in ``K2M_DATA_DIR``, the same variable as on Kaggle.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from k2m.config.models import K2mConfig
from k2m.errors import ModalError
from k2m.kaggle.cli import KaggleCli
from k2m.kaggle.dataset import folder_hash
from k2m.kaggle.metadata import data_dataset_slug
from k2m.modal_runner.sdk import call_modal, error_name

logger = logging.getLogger(__name__)

#: File that marks a data folder on the Volume, or a local download, as complete.
COMPLETE_MARKER = ".k2m_complete"


def data_volume_name(run_name: str) -> str:
    """The Volume that holds a run's data.

    Example:
        >>> data_volume_name("mnist-demo")
        'k2m-mnist-demo-data'
    """
    return data_dataset_slug(run_name)


def local_data(
    config: K2mConfig, project_dir: Path, make_cli: Callable[[], KaggleCli]
) -> Path | None:
    """The folder on this computer that holds the run's data, or ``None`` without data.

    ``data.local_path`` is used as it is. With only ``data.kaggle_dataset``, the
    dataset is downloaded once to ``.k2m/data/`` and reused.

    Raises:
        ModalError: If the folder is missing or empty.
        KaggleError: If the download fails.
    """
    if config.data.local_path is not None:
        folder = config.data.local_path
        if not folder.is_dir() or not any(folder.iterdir()):
            raise ModalError(
                f"data.local_path {folder} is missing or empty",
                hint="Point data.local_path at the folder that holds your training data.",
            )
        return folder
    ref = config.data.kaggle_dataset
    if ref is None:
        return None
    folder = project_dir / ".k2m" / "data" / ref.replace("/", "--")
    done = folder.with_name(folder.name + COMPLETE_MARKER)
    if not done.exists():
        folder.mkdir(parents=True, exist_ok=True)
        make_cli().check(
            "datasets", "download", ref, "-p", str(folder), "--unzip", timeout=6 * 3600, attempts=3
        )
        done.touch()
    return folder


def sync_folder(volume: Any, folder: Path) -> tuple[str, str]:
    """Upload ``folder`` to the data Volume unless this exact content is already there.

    Args:
        volume: The ``modal.Volume``.
        folder: Local data folder.

    Returns:
        ``(folder name on the Volume, "uploaded" or "unchanged")``.
    """
    name = folder_hash(folder)[:16]
    if _is_complete(volume, name):
        return name, "unchanged"
    files = sorted(p for p in folder.rglob("*") if p.is_file())

    def upload() -> None:
        """Upload every data file in one batch."""
        with volume.batch_upload(force=True) as batch:
            for path in files:
                batch.put_file(str(path), f"/{name}/{path.relative_to(folder).as_posix()}")

    call_modal(upload, what="upload the training data")
    with tempfile.TemporaryDirectory(prefix="k2m-data-") as tmp:
        marker = Path(tmp) / COMPLETE_MARKER
        marker.write_text(f"{len(files)} files\n", encoding="utf-8")

        def finish() -> None:
            """Add the marker that says the upload is complete."""
            with volume.batch_upload(force=True) as batch:
                batch.put_file(str(marker), f"/{name}/{COMPLETE_MARKER}")

        call_modal(finish, what="finish the data upload")
    return name, "uploaded"


def _is_complete(volume: Any, name: str) -> bool:
    """Whether the Volume holds a finished upload called ``name``."""

    def look() -> bool:
        """List the data folder and look for the marker."""
        try:
            entries = list(volume.listdir(f"/{name}"))
        except Exception as exc:
            if error_name(exc) == "NotFoundError":
                return False
            raise
        return any(Path(entry.path).name == COMPLETE_MARKER for entry in entries)

    return call_modal(look, what="check the training data")
