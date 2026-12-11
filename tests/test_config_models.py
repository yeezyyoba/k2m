"""Tests for the k2m.yaml models in k2m.config.models."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from k2m.config.models import (
    CheckpointConfig,
    K2mConfig,
    KaggleConfig,
    ModalConfig,
    StorageConfig,
)


def minimal() -> dict[str, Any]:
    """Smallest valid config, as it would come out of YAML."""
    return {
        "run_name": "mnist-demo",
        "script": "train.py",
        "storage": {"backend": "modal_volume", "volume": "k2m-ckpts"},
    }


def test_minimal_config_gets_defaults() -> None:
    cfg = K2mConfig.model_validate(minimal())
    assert cfg.script == Path("train.py")
    assert cfg.checkpoint == CheckpointConfig(
        every_steps=500, keep_last=3, safety_margin_seconds=120.0, heartbeat_seconds=60.0
    )
    assert cfg.kaggle == KaggleConfig()
    assert cfg.kaggle.time_budget_hours == 11.5
    assert cfg.modal == ModalConfig()
    assert cfg.modal.spend_cap_usd == 25.0


def test_unknown_key_is_rejected() -> None:
    data = minimal() | {"time_budget_hour": 3}
    with pytest.raises(ValidationError, match="time_budget_hour"):
        K2mConfig.model_validate(data)


def test_config_is_read_only() -> None:
    cfg = K2mConfig.model_validate(minimal())
    with pytest.raises(ValidationError):
        cfg.run_name = "other"


@pytest.mark.parametrize("name", ["MNIST", "-leading-dash", "has space", "", "x" * 51])
def test_bad_run_names_are_rejected(name: str) -> None:
    with pytest.raises(ValidationError, match="run_name"):
        K2mConfig.model_validate(minimal() | {"run_name": name})


def test_script_must_be_python() -> None:
    with pytest.raises(ValidationError, match=r"\.py"):
        K2mConfig.model_validate(minimal() | {"script": "train.ipynb"})


def test_kaggle_budget_cannot_exceed_kaggle_cap() -> None:
    with pytest.raises(ValidationError):
        KaggleConfig(time_budget_hours=12.5)


def test_modal_budget_cannot_exceed_modal_cap() -> None:
    with pytest.raises(ValidationError):
        ModalConfig(time_budget_hours=25)


@pytest.mark.parametrize("field", ["every_steps", "keep_last"])
def test_checkpoint_numbers_must_be_positive(field: str) -> None:
    with pytest.raises(ValidationError):
        CheckpointConfig.model_validate({field: 0})


def test_modal_volume_backend_needs_volume() -> None:
    with pytest.raises(ValidationError, match=r"storage\.volume"):
        StorageConfig(backend="modal_volume")


def test_hf_hub_backend_needs_repo_id() -> None:
    with pytest.raises(ValidationError, match=r"storage\.repo_id"):
        StorageConfig(backend="hf_hub")


def test_hf_hub_repo_id_format() -> None:
    with pytest.raises(ValidationError, match="owner/name"):
        StorageConfig(backend="hf_hub", repo_id="no-slash")
    assert StorageConfig(backend="hf_hub", repo_id="yeezyyoba/k2m-ckpts").repo_id


def test_local_backend_needs_path() -> None:
    with pytest.raises(ValidationError, match=r"storage\.path"):
        StorageConfig(backend="local")


@pytest.mark.parametrize("ref", ["no-slash", "owner/Upper", "owner/slug/extra"])
def test_bad_kaggle_dataset_refs_are_rejected(ref: str) -> None:
    data = minimal() | {"data": {"kaggle_dataset": ref}}
    with pytest.raises(ValidationError, match="owner/dataset-slug"):
        K2mConfig.model_validate(data)


def test_good_kaggle_dataset_ref() -> None:
    data = minimal() | {"data": {"kaggle_dataset": "yeezyyoba/mnist-demo"}}
    assert K2mConfig.model_validate(data).data.kaggle_dataset == "yeezyyoba/mnist-demo"
