"""Pydantic models describing a valid ``k2m.yaml``.

Every model is frozen (read-only after creation) and forbids unknown keys, so
a typo such as ``time_budget_hour`` fails loudly instead of being ignored.

Example ``k2m.yaml``::

    run_name: mnist-demo
    script: train.py
    requirements: requirements.txt
    data:
      local_path: ./data
      kaggle_dataset: yeezyyoba/mnist-demo
    storage:
      backend: modal_volume
      volume: k2m-checkpoints
    checkpoint:
      every_steps: 500
      keep_last: 3
    kaggle:
      time_budget_hours: 11.5
    modal:
      gpu: L4
      time_budget_hours: 23.5
      spend_cap_usd: 25
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Kaggle dataset references look like "owner/dataset-slug".
_KAGGLE_DATASET_RE = re.compile(r"^[A-Za-z0-9_-]+/[a-z0-9][a-z0-9-]*$")

# Kaggle usernames: letters, digits, hyphens and underscores.
_KAGGLE_USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Run names end up in Kaggle kernel slugs and storage paths, so keep them to
# characters that are safe in both. 50 characters leaves room for prefixes.
_RUN_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,49}$")

# Hugging Face repo ids look like "owner/repo-name".
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

# Kaggle caps GPU sessions at 12 hours and Modal caps a single function call at
# 24 hours. Budgets above these caps could never be reached, so reject them.
KAGGLE_MAX_HOURS = 12.0
MODAL_MAX_HOURS = 24.0


class _Section(BaseModel):
    """Shared settings for every config model: read-only, no unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class DataConfig(_Section):
    """Where the training data comes from.

    Attributes:
        local_path: Folder on your machine holding the dataset. k2m uploads it
            to Kaggle (as a Kaggle Dataset) and to Modal (to the Volume).
        kaggle_dataset: Existing Kaggle Dataset to attach instead of, or as the
            upload target for, ``local_path``. Format ``owner/slug``.
    """

    local_path: Path | None = None
    kaggle_dataset: str | None = None

    @field_validator("kaggle_dataset")
    @classmethod
    def _check_kaggle_dataset(cls, value: str | None) -> str | None:
        """Reject dataset references that are not ``owner/slug``."""
        if value is not None and not _KAGGLE_DATASET_RE.match(value):
            raise ValueError(f"must look like 'owner/dataset-slug' (lowercase slug), got {value!r}")
        return value


class StorageConfig(_Section):
    """Where checkpoints are stored so both platforms can reach them.

    Attributes:
        backend: ``modal_volume`` (default), ``hf_hub`` or ``local``. ``local``
            only works for runs on your own machine and is meant for testing.
        volume: Modal Volume name. Required when ``backend`` is
            ``modal_volume``.
        repo_id: Hugging Face repo id (``owner/name``). Required when
            ``backend`` is ``hf_hub``. k2m creates it as a private repo.
        path: Folder for checkpoints. Required when ``backend`` is ``local``.
    """

    backend: Literal["modal_volume", "hf_hub", "local"] = "modal_volume"
    volume: str | None = None
    repo_id: str | None = None
    path: Path | None = None

    @model_validator(mode="after")
    def _check_backend_fields(self) -> StorageConfig:
        """Make sure the field each backend needs is filled in."""
        if self.backend == "modal_volume" and not self.volume:
            raise ValueError("storage.volume is required when backend is 'modal_volume'")
        if self.backend == "hf_hub":
            if not self.repo_id:
                raise ValueError("storage.repo_id is required when backend is 'hf_hub'")
            if not _HF_REPO_RE.match(self.repo_id):
                raise ValueError(
                    f"storage.repo_id must look like 'owner/name', got {self.repo_id!r}"
                )
        if self.backend == "local" and self.path is None:
            raise ValueError("storage.path is required when backend is 'local'")
        return self


class CheckpointConfig(_Section):
    """How often to save checkpoints and how many to keep.

    Attributes:
        every_steps: Save a checkpoint every this many optimizer steps.
        keep_last: Number of most recent checkpoints to keep in storage. Older
            ones are deleted. At least 1.
        safety_margin_seconds: When a time budget applies, training stops this
            much earlier than the measured step and save times require, to
            absorb upload hiccups. See :mod:`k2m.runtime.guard`.
        heartbeat_seconds: Write the progress file at most this often.
    """

    every_steps: int = Field(default=500, gt=0)
    keep_last: int = Field(default=3, ge=1)
    safety_margin_seconds: float = Field(default=120.0, ge=0)
    heartbeat_seconds: float = Field(default=60.0, gt=0)


class KaggleConfig(_Section):
    """Settings for the Kaggle part of a run.

    Attributes:
        enabled: Set to ``false`` to skip Kaggle and start directly on Modal.
        username: Your Kaggle username. Needed when you use an access token
            (``~/.kaggle/access_token``), which does not include it; otherwise
            ``KAGGLE_USERNAME``, ``kaggle.json`` or the account of ``k2m login`` is used.
        accelerator: ``gpu`` or ``none`` (CPU only).
        time_budget_hours: Stop and hand off after this many hours. Kept below
            Kaggle's 12-hour cap so there is time to save a final checkpoint.
        queue_timeout_minutes: ``k2m run`` moves to Modal when Kaggle has not
            started the run after this many minutes.
    """

    enabled: bool = True
    username: str | None = None
    accelerator: Literal["gpu", "none"] = "gpu"
    time_budget_hours: float = Field(default=11.5, gt=0, le=KAGGLE_MAX_HOURS)
    queue_timeout_minutes: float = Field(default=30.0, gt=0, le=24 * 60)

    @field_validator("username")
    @classmethod
    def _check_username(cls, value: str | None) -> str | None:
        """Kaggle usernames are letters, digits, hyphens and underscores."""
        if value is not None and not _KAGGLE_USERNAME_RE.match(value):
            raise ValueError(f"is not a valid Kaggle username: {value!r}")
        return value


class ModalConfig(_Section):
    """Settings for the Modal part of a run.

    Attributes:
        gpu: Modal GPU type, for example ``T4``, ``L4``, ``A10``, ``A100``, or
            ``none`` for CPU only (works without a payment method on Modal).
            ``"A100:2"`` asks for two.
        cpu: CPU cores for the container (one core is two vCPUs).
        memory_gb: Memory for the container, in GiB.
        gpu_usd_per_hour: Price of one GPU, if it is not in k2m's price table or
            has changed. See :mod:`k2m.modal_runner.cost`.
        time_budget_hours: Stop and resume in a fresh call after this many
            hours. Kept below Modal's 24-hour cap per function call.
        spend_cap_usd: k2m stops the run (after a checkpoint) before the
            estimated Modal cost passes this amount.
    """

    gpu: str = "L4"
    cpu: float = Field(default=2.0, ge=0.125, le=64)
    memory_gb: float = Field(default=16.0, ge=0.5, le=336)
    gpu_usd_per_hour: float | None = Field(default=None, gt=0)
    time_budget_hours: float = Field(default=23.5, gt=0, le=MODAL_MAX_HOURS)
    spend_cap_usd: float = Field(default=25.0, gt=0)


class K2mConfig(_Section):
    """A complete ``k2m.yaml``.

    Attributes:
        run_name: Short name for the run. Lowercase letters, digits and
            hyphens; used in Kaggle kernel slugs and storage paths.
        script: Training script to run, relative to the config file.
        requirements: Optional ``requirements.txt`` installed on both platforms.
        data: Dataset settings.
        storage: Checkpoint storage settings.
        checkpoint: Checkpoint frequency and retention.
        kaggle: Kaggle settings.
        modal: Modal settings.
    """

    run_name: str
    script: Path
    requirements: Path | None = None
    data: DataConfig = DataConfig()
    storage: StorageConfig
    checkpoint: CheckpointConfig = CheckpointConfig()
    kaggle: KaggleConfig = KaggleConfig()
    modal: ModalConfig = ModalConfig()

    @field_validator("run_name")
    @classmethod
    def _check_run_name(cls, value: str) -> str:
        """Explain the naming rule in plain words instead of showing a regex."""
        if not _RUN_NAME_RE.match(value):
            raise ValueError(
                "use 1-50 lowercase letters, digits and hyphens, starting with a letter "
                f"or digit (for example 'mnist-demo'), got {value!r}"
            )
        return value

    @field_validator("script")
    @classmethod
    def _check_script_is_python(cls, value: Path) -> Path:
        """Only ``.py`` scripts are supported for now (notebooks come later)."""
        if value.suffix != ".py":
            raise ValueError(f"must be a .py file, got {str(value)!r}")
        return value
