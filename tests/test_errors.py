"""Tests for k2m.errors."""

import pytest

from k2m.errors import ConfigError, K2mError


def test_k2m_error_keeps_message_and_hint() -> None:
    err = K2mError("volume missing", hint="create it first")
    assert str(err) == "volume missing"
    assert err.message == "volume missing"
    assert err.hint == "create it first"


def test_hint_defaults_to_none() -> None:
    assert K2mError("boom").hint is None


def test_config_error_is_a_k2m_error() -> None:
    with pytest.raises(K2mError):
        raise ConfigError("bad config")
