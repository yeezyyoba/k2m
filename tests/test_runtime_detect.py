"""Tests for k2m.runtime.detect."""

from __future__ import annotations

import pytest

from k2m.runtime.detect import detect_platform


def test_kaggle_is_recognised_by_its_kernel_variable() -> None:
    assert detect_platform({"KAGGLE_KERNEL_RUN_TYPE": "Batch"}) == "kaggle"


def test_modal_is_recognised_by_its_remote_variable() -> None:
    assert detect_platform({"MODAL_IS_REMOTE": "1"}) == "modal"


def test_anything_else_is_local() -> None:
    assert detect_platform({}) == "local"
    assert detect_platform({"KAGGLE_KERNEL_RUN_TYPE": ""}) == "local"  # empty does not count


def test_override_wins() -> None:
    env = {"KAGGLE_KERNEL_RUN_TYPE": "Batch", "K2M_PLATFORM": "modal"}
    assert detect_platform(env) == "modal"


def test_invalid_override_is_rejected() -> None:
    with pytest.raises(ValueError, match="K2M_PLATFORM"):
        detect_platform({"K2M_PLATFORM": "colab"})


def test_defaults_to_the_real_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.delenv("MODAL_IS_REMOTE", raising=False)
    monkeypatch.setenv("K2M_PLATFORM", "kaggle")
    assert detect_platform() == "kaggle"
