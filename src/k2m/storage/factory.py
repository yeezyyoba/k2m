"""Create the storage backend described by the ``storage`` section of ``k2m.yaml``.

==================  ===========================================================
``backend``         Backend used
==================  ===========================================================
``local``           :class:`~k2m.storage.local.LocalStorage` on ``storage.path``.
``modal_volume``    Inside a Modal function whose Volume is mounted (the k2m
                    Modal runner sets :data:`MODAL_MOUNT_ENV`):
                    :class:`~k2m.storage.local.LocalStorage` on the mount, with
                    ``commit()`` calling ``volume.commit()``. Everywhere else
                    (Kaggle, your machine):
                    :class:`~k2m.storage.modal_volume.ModalVolumeStorage`.
``hf_hub``          :class:`~k2m.storage.hf_hub.HfHubStorage` on ``storage.repo_id``.
==================  ===========================================================

The storage covers the whole backend; the :class:`~k2m.ckpt.manager.Checkpointer`
keeps each run in its own folder through its ``prefix`` (the run name).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from k2m.config.models import StorageConfig
from k2m.errors import StorageError
from k2m.storage.base import Storage
from k2m.storage.hf_hub import HfHubStorage
from k2m.storage.local import LocalStorage
from k2m.storage.modal_volume import ModalVolumeStorage

#: Environment variable holding the folder where the Modal Volume is mounted
#: inside a Modal function. Set by k2m's Modal runner; absent everywhere else.
MODAL_MOUNT_ENV = "K2M_MODAL_VOLUME_MOUNT"


def make_storage(config: StorageConfig, *, environ: Mapping[str, str] | None = None) -> Storage:
    """Build the storage backend for a ``storage`` config section.

    Args:
        config: The validated ``storage`` section.
        environ: Environment variables to inspect; defaults to ``os.environ``.

    Returns:
        A ready-to-use storage backend.

    Raises:
        StorageError: If the backend's package is missing or it cannot be reached.
    """
    env = os.environ if environ is None else environ
    if config.backend == "local":
        assert config.path is not None  # guaranteed by StorageConfig validation
        return LocalStorage(config.path)
    if config.backend == "hf_hub":
        assert config.repo_id is not None
        return HfHubStorage.from_repo(config.repo_id)

    assert config.volume is not None
    mount = env.get(MODAL_MOUNT_ENV)
    if mount:
        return _mounted_modal_volume(config.volume, Path(mount))
    return ModalVolumeStorage.from_name(config.volume)


def _mounted_modal_volume(name: str, mount: Path) -> LocalStorage:
    """Use a Volume mounted inside a Modal function as a folder, committing through Modal."""
    try:
        import modal
    except ImportError as exc:  # pragma: no cover - Modal is always installed inside Modal
        raise StorageError(
            "running with a mounted Modal Volume but modal is not installed"
        ) from exc
    volume = modal.Volume.from_name(name)
    return LocalStorage(mount, on_commit=volume.commit)
