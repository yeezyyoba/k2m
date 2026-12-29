"""Shared by all tests: nothing depends on the accounts of whoever runs them."""

from __future__ import annotations

from pathlib import Path

import pytest

#: Marks tests that talk to the real platforms, and need the real sign-ins.
REAL_ACCOUNTS = ("integration", "e2e")


@pytest.fixture(autouse=True)
def no_real_accounts(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Give each test an empty home folder and no Kaggle or Modal variables."""
    if any(request.node.get_closest_marker(name) for name in REAL_ACCOUNTS):
        return
    home: Path = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_PROFILE"):
        monkeypatch.delenv(name, raising=False)
