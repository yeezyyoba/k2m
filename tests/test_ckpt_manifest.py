"""Tests for k2m.ckpt.manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

import k2m
from k2m.ckpt.manifest import (
    MANIFEST_NAME,
    MANIFEST_SCHEMA,
    Manifest,
    read_manifest,
    write_manifest,
)
from k2m.errors import CheckpointError

SHA = "a" * 64


def test_round_trip_with_defaults(tmp_path: Path) -> None:
    manifest = Manifest(step=1500, size_bytes=10, sha256=SHA, metrics={"loss": 0.5})
    write_manifest(manifest, tmp_path)
    loaded = read_manifest(tmp_path)
    assert loaded == manifest
    assert loaded.platform == "local"
    assert loaded.k2m_version == k2m.__version__
    assert loaded.torch_version == str(torch.__version__)
    assert loaded.schema_version == MANIFEST_SCHEMA


def test_written_file_is_readable_json(tmp_path: Path) -> None:
    write_manifest(Manifest(step=1, size_bytes=1, sha256=SHA), tmp_path)
    data = json.loads((tmp_path / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert data["step"] == 1
    assert data["state_file"] == "state.pt"


def test_missing_manifest_means_incomplete(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="incomplete"):
        read_manifest(tmp_path)


def test_invalid_json(tmp_path: Path) -> None:
    (tmp_path / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    with pytest.raises(CheckpointError, match="cannot read"):
        read_manifest(tmp_path)


def test_invalid_fields(tmp_path: Path) -> None:
    (tmp_path / MANIFEST_NAME).write_text(
        json.dumps({"step": 1, "size_bytes": 1, "sha256": "not-a-hash"}), encoding="utf-8"
    )
    with pytest.raises(CheckpointError, match="not a valid manifest"):
        read_manifest(tmp_path)


def test_newer_format_asks_for_an_upgrade(tmp_path: Path) -> None:
    data = {"schema_version": MANIFEST_SCHEMA + 1, "step": 1, "size_bytes": 1, "sha256": SHA}
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CheckpointError, match="newer") as info:
        read_manifest(tmp_path)
    assert info.value.hint == "upgrade k2m to read this checkpoint"


def test_unknown_keys_and_negative_steps_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Manifest.model_validate({"step": 1, "size_bytes": 1, "sha256": SHA, "surprise": 1})
    with pytest.raises(ValidationError):
        Manifest(step=-1, size_bytes=1, sha256=SHA)
