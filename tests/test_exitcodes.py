"""Tests for k2m.exitcodes: the values are a contract and must not drift."""

import pytest

from k2m.exitcodes import ExitCode


def test_exit_code_values_are_stable() -> None:
    assert int(ExitCode.SUCCESS) == 0
    assert int(ExitCode.USER_ERROR) == 1
    assert int(ExitCode.K2M_ERROR) == 2
    assert int(ExitCode.BUDGET_REACHED) == 75
    assert int(ExitCode.INTERRUPTED) == 76
    assert int(ExitCode.SUPERSEDED) == 77


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (ExitCode.SUCCESS, False),
        (ExitCode.USER_ERROR, False),
        (ExitCode.K2M_ERROR, False),
        (ExitCode.BUDGET_REACHED, True),
        (ExitCode.INTERRUPTED, True),
        (ExitCode.SUPERSEDED, False),
    ],
)
def test_should_resume(code: ExitCode, expected: bool) -> None:
    assert code.should_resume is expected
