"""The manifest: a small JSON file that describes a checkpoint and marks it complete.

Each checkpoint lives in its own folder::

    step-00001500/
        state.pt         # written first (see k2m.ckpt.io)
        manifest.json    # written last

The manifest is written only after ``state.pt`` is fully on disk, so **a folder
without a valid manifest is an unfinished checkpoint** and is ignored. This
makes saving crash-safe even on storage where several files cannot be written
atomically together.

The manifest also lets k2m choose a checkpoint without opening the (possibly
large) state file: step, time and metrics are all here, and the checksum lets
the loader detect a damaged file.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from k2m import __version__
from k2m.errors import CheckpointError
from k2m.utils.files import atomic_write_bytes

#: File name of the manifest inside a checkpoint folder.
MANIFEST_NAME = "manifest.json"

#: File name of the state inside a checkpoint folder.
STATE_NAME = "state.pt"

#: Version of the manifest format. Bump on incompatible changes.
MANIFEST_SCHEMA = 1


def _torch_version() -> str:
    """The PyTorch version writing a checkpoint.

    Imported here, not at the top: manifests are also read on computers without
    PyTorch, by ``k2m run`` and ``k2m download``.
    """
    import torch

    return str(torch.__version__)


class Manifest(BaseModel):
    """Description of one complete checkpoint.

    Attributes:
        schema_version: Manifest format version (:data:`MANIFEST_SCHEMA`).
        step: Optimizer steps completed when the checkpoint was taken. Training
            resumes at this step.
        epoch: Epoch in progress (0-based).
        samples_in_epoch: Samples of the current epoch already used, so the
            data loader can skip them on resume.
        created_unix: Time the checkpoint was completed (seconds since 1970).
        platform: Where it was written: ``kaggle``, ``modal`` or ``local``.
        state_file: Name of the state file in the same folder.
        size_bytes: Size of the state file.
        sha256: SHA-256 of the state file.
        metrics: Numbers the training script reported, e.g. ``{"loss": 0.31}``.
        k2m_version: k2m version that wrote it.
        torch_version: PyTorch version that wrote it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = MANIFEST_SCHEMA
    step: int = Field(ge=0)
    epoch: int = Field(default=0, ge=0)
    samples_in_epoch: int = Field(default=0, ge=0)
    created_unix: float = Field(default_factory=time.time)
    platform: Literal["kaggle", "modal", "local"] = "local"
    state_file: str = STATE_NAME
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metrics: dict[str, float] = Field(default_factory=dict)
    k2m_version: str = __version__
    torch_version: str = Field(default_factory=_torch_version)


def write_manifest(manifest: Manifest, folder: Path) -> Path:
    """Write ``manifest.json`` into a checkpoint folder atomically.

    Call this only after the state file is completely written: the manifest's
    presence is what marks the checkpoint as complete.

    Args:
        manifest: The manifest to write.
        folder: The checkpoint folder.

    Returns:
        Path of the written manifest.
    """
    path = folder / MANIFEST_NAME
    text = json.dumps(manifest.model_dump(), indent=2, sort_keys=True) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))
    return path


def read_manifest(folder: Path) -> Manifest:
    """Read and validate the manifest of a checkpoint folder.

    Args:
        folder: The checkpoint folder.

    Returns:
        The validated manifest.

    Raises:
        CheckpointError: If the manifest is missing (an unfinished checkpoint),
            is not valid JSON, fails validation, or uses a newer format.
    """
    path = folder / MANIFEST_NAME
    if not path.is_file():
        raise CheckpointError(f"{folder} has no {MANIFEST_NAME}: the checkpoint is incomplete")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"cannot read {path}: {exc}") from exc
    if isinstance(data, dict) and data.get("schema_version", 0) > MANIFEST_SCHEMA:
        raise CheckpointError(
            f"{path} uses manifest format {data['schema_version']}, newer than this k2m "
            f"supports ({MANIFEST_SCHEMA})",
            hint="upgrade k2m to read this checkpoint",
        )
    try:
        return Manifest.model_validate(data)
    except ValidationError as exc:
        raise CheckpointError(f"{path} is not a valid manifest:\n{exc}") from exc
