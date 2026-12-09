"""Smoke tests: the package imports and reports its version."""

from importlib.metadata import version

import k2m


def test_version_is_a_non_empty_string() -> None:
    assert isinstance(k2m.__version__, str)
    assert k2m.__version__


def test_version_matches_installed_metadata() -> None:
    assert k2m.__version__ == version("k2m")
