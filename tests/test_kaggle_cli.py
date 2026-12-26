"""Tests for k2m.kaggle.cli."""

from __future__ import annotations

import sys

import pytest

from k2m.errors import KaggleError
from k2m.kaggle.cli import CliResult, KaggleCli, classify_failure, subprocess_runner
from tests.kaggle_fakes import FakeKaggle


@pytest.mark.parametrize(
    ("output", "kind"),
    [
        ("401 - Unauthorized", "auth"),
        ("Could not find kaggle.json. Make sure it's located in ~/.kaggle", "auth"),
        ("403 - Forbidden: Maximum weekly GPU quota exceeded", "quota"),
        ("429 - Too Many Requests", "rate_limit"),
        ("409 - Conflict: The requested title is already in use", "conflict"),
        ("404 - Not Found", "not_found"),
        ("Dataset not found", "not_found"),
        ("something odd happened", "other"),
    ],
)
def test_failures_are_classified(output: str, kind: str) -> None:
    error = classify_failure(CliResult(("kernels", "push"), 1, output))
    assert error.kind == kind
    assert output in error.message
    assert "kaggle kernels push" in error.message
    if kind != "other":
        assert error.hint


def test_failure_without_output_mentions_the_exit_code() -> None:
    assert "exit code 3" in classify_failure(CliResult(("x",), 3, "")).message


def test_check_raises_on_a_failed_call() -> None:
    fake = FakeKaggle().on("datasets", output="401 - Unauthorized", code=1)
    with pytest.raises(KaggleError) as info:
        fake.cli().check("datasets", "list")
    assert info.value.kind == "auth"


def test_check_catches_errors_printed_with_exit_code_zero() -> None:
    fake = FakeKaggle().on("status", output="404 - Not Found")
    with pytest.raises(KaggleError):
        fake.cli().check("kernels", "status", "me/k")


def test_run_returns_failures_without_raising() -> None:
    fake = FakeKaggle().on("status", output="nope", code=1)
    result = fake.cli().run("kernels", "status", "me/k")
    assert not result.ok
    assert fake.calls == [("kernels", "status", "me/k")]


def test_missing_executable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name, path=None: None)
    with pytest.raises(KaggleError) as info:
        KaggleCli()
    assert info.value.kind == "missing_cli"
    assert "k2m[kaggle]" in (info.value.hint or "")


def test_subprocess_runner_joins_stdout_and_stderr() -> None:
    script = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(4)"
    result = subprocess_runner([sys.executable, "-c", script], 30)
    assert result.returncode == 4
    assert result.output == "out\nerr"
    assert result.args == ("-c", script)


def test_subprocess_runner_times_out() -> None:
    with pytest.raises(KaggleError) as info:
        subprocess_runner([sys.executable, "-c", "import time; time.sleep(5)"], 0.2)
    assert info.value.kind == "timeout"


UPGRADE = (
    "Warning: Looks like you're using an outdated `kaggle` version (installed: 2.2.5), "
    "please consider upgrading to the latest version (2.2.6)"
)


def test_upgrade_warning_is_removed_from_output() -> None:
    script = f"import sys; print({UPGRADE!r}, file=sys.stderr); print('ready')"
    assert subprocess_runner([sys.executable, "-c", script], 30).output == "ready"


@pytest.mark.parametrize(
    "output",
    [
        "('Connection aborted.', RemoteDisconnected('Remote end closed connection without "
        "response'))",  # seen in the first real Phase 6 run
        "503 - Service Unavailable",
        "HTTPSConnectionPool: Max retries exceeded with url",
    ],
)
def test_network_failures_are_classified(output: str) -> None:
    assert classify_failure(CliResult(("kernels", "output"), 1, output)).kind == "network"


def test_reads_are_retried_after_a_dropped_connection() -> None:
    answers = iter(
        [
            CliResult((), 1, "('Connection aborted.', RemoteDisconnected('closed'))"),
            CliResult((), 1, "429 - Too Many Requests"),
            CliResult((), 0, "ok"),
        ]
    )
    sleeps: list[float] = []
    fake = FakeKaggle().on_call("output", answer=lambda args: next(answers))
    cli = KaggleCli("kaggle", runner=fake, sleep=sleeps.append)
    assert cli.check("kernels", "output", "me/k", attempts=4).output == "ok"
    assert len(fake.calls) == 3
    assert len(sleeps) == 2


def test_retries_run_out() -> None:
    fake = FakeKaggle().on("output", output="502 Bad Gateway", code=1)
    cli = KaggleCli("kaggle", runner=fake, sleep=lambda s: None)
    with pytest.raises(KaggleError) as info:
        cli.check("kernels", "output", "me/k", attempts=3)
    assert info.value.kind == "network"
    assert len(fake.calls) == 3


def test_lasting_failures_are_not_retried() -> None:
    fake = FakeKaggle().on("output", output="401 - Unauthorized", code=1)
    with pytest.raises(KaggleError):
        KaggleCli("kaggle", runner=fake, sleep=lambda s: None).check(
            "kernels", "output", attempts=4
        )
    assert len(fake.calls) == 1


def test_writes_are_tried_once_by_default() -> None:
    fake = FakeKaggle().on("push", output="503 - Service Unavailable", code=1)
    with pytest.raises(KaggleError):
        fake.cli().check("kernels", "push")
    assert len(fake.calls) == 1
