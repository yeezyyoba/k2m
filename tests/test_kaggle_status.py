"""Tests for k2m.kaggle.kernel, k2m.kaggle.status and k2m.kaggle.output."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from k2m.errors import KaggleError
from k2m.kaggle.cli import CliResult, KaggleCli
from k2m.kaggle.kernel import GPU_ACCELERATOR, kaggle_timeout, push
from k2m.kaggle.output import (
    LogFilter,
    LogFollower,
    download_output,
    read_log,
    read_output_marker,
)
from k2m.kaggle.status import (
    KernelState,
    OutcomeKind,
    choose_marker,
    decide_outcome,
    describe,
    parse_status,
    wait_until_stopped,
)
from k2m.runtime.marker import RunMarker
from tests.kaggle_fakes import FakeKaggle

PUSHED = (
    "Kernel version 3 successfully pushed.  Please check progress at "
    "https://www.kaggle.com/code/me/k2m-demo."
)


def test_push_gpu_with_timeout(tmp_path: Path) -> None:
    fake = FakeKaggle().on("push", output=PUSHED)
    result = push(fake.cli(), tmp_path, "me/k2m-demo", gpu=True, timeout_seconds=4800)
    assert result.version == 3
    assert result.url == "https://www.kaggle.com/code/me/k2m-demo"
    args = fake.calls[0]
    assert args[args.index("--timeout") + 1] == "4800"
    assert args[args.index("--accelerator") + 1] == GPU_ACCELERATOR


def test_push_cpu_has_no_accelerator(tmp_path: Path) -> None:
    fake = FakeKaggle().on("push", output="pushed")
    result = push(fake.cli(), tmp_path, "me/k", gpu=False, timeout_seconds=60)
    assert "--accelerator" not in fake.calls[0]
    assert result.version is None and result.url is None


@pytest.mark.parametrize(
    ("output", "code", "kind"),
    [("Kernel push error: Maximum weekly GPU quota", 0, "quota"),
     ("409 - Conflict", 1, "conflict")],
)  # fmt: skip
def test_push_refused(tmp_path: Path, output: str, code: int, kind: str) -> None:
    fake = FakeKaggle().on("push", output=output, code=code)
    with pytest.raises(KaggleError) as info:
        push(fake.cli(), tmp_path, "me/k", gpu=True, timeout_seconds=60)
    assert info.value.kind == kind


def test_kaggle_timeout_is_capped() -> None:
    assert kaggle_timeout(0.5) == 1800 + 1200
    assert kaggle_timeout(12.0) == 43200


@pytest.mark.parametrize(
    ("raw", "state"),
    [
        ('me/k has status "KernelWorkerStatus.QUEUED"', KernelState.QUEUED),
        ('me/k has status "running"', KernelState.RUNNING),
        ("me/k has status complete", KernelState.COMPLETE),
        ('me/k has status "KernelWorkerStatus.ERROR"', KernelState.ERROR),
        ('me/k has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"', KernelState.CANCELLED),
        ('me/k has status "KernelWorkerStatus.SOMETHING_NEW"', KernelState.UNKNOWN),
        ("no status here", KernelState.UNKNOWN),
    ],
)
def test_parse_status(raw: str, state: KernelState) -> None:
    assert parse_status(raw) is state


def test_wait_until_stopped_reports_changes() -> None:
    states = iter(["queued", "queued", "running", "running", "error"])
    fake = FakeKaggle().on_call(
        "status", answer=lambda a: CliResult(a, 0, f'me/k has status "{next(states)}"')
    )
    changes: list[KernelState] = []
    ticks: list[KernelState] = []
    sleeps: list[float] = []
    final = wait_until_stopped(fake.cli(), "me/k", poll=5, on_change=changes.append,
                               on_tick=ticks.append, sleep=sleeps.append)  # fmt: skip
    assert final is KernelState.ERROR
    assert changes == [KernelState.QUEUED, KernelState.RUNNING, KernelState.ERROR]
    assert len(ticks) == 5
    assert sleeps == [5, 5, 5, 5]


def marker(code: int, *, step: int | None = 10, at: float = 100.0, message: str = "") -> RunMarker:
    """A marker with the given exit code and time."""
    return RunMarker(exit_code=code, reason="x", step=step, finished_unix=at, message=message)


def test_choose_marker() -> None:
    output, storage = marker(75, step=None, at=200), marker(75, step=40, at=200)
    assert choose_marker(output, storage, started_unix=150) is storage  # fuller, same run
    assert choose_marker(output, marker(0, at=100), started_unix=150) is output  # stale storage
    disagree = marker(2, at=200)
    assert choose_marker(disagree, storage, started_unix=150) is disagree
    assert choose_marker(None, storage, started_unix=150) is storage
    assert choose_marker(None, None, started_unix=150) is None


@pytest.mark.parametrize(
    ("given", "latest", "kind", "code", "step"),
    [
        (marker(0, step=64), None, OutcomeKind.COMPLETE, 0, 64),
        (marker(75, step=31), 31, OutcomeKind.HANDOFF, 75, 31),
        (marker(76, step=None), 20, OutcomeKind.HANDOFF, 75, 20),
        (marker(1, message="ValueError: x"), None, OutcomeKind.USER_ERROR, 1, None),
        (marker(137), None, OutcomeKind.USER_ERROR, 1, None),
        (marker(2, message="pip failed"), None, OutcomeKind.K2M_ERROR, 2, None),
        (None, 50, OutcomeKind.HANDOFF, 75, 50),
        (None, None, OutcomeKind.K2M_ERROR, 2, None),
    ],
)
def test_decide_outcome(
    given: RunMarker | None, latest: int | None, kind: OutcomeKind, code: int, step: int | None
) -> None:
    outcome = decide_outcome(KernelState.ERROR, given, latest)
    assert outcome.kind is kind
    assert outcome.exit_code == code
    assert outcome.resume_step == step


def test_outcome_messages() -> None:
    assert (
        "continue from step 31"
        in decide_outcome(KernelState.ERROR, marker(75, step=31), None).message
    )
    assert "signal" in decide_outcome(KernelState.ERROR, marker(76, step=None), None).message
    assert (
        "ValueError: x"
        in decide_outcome(KernelState.ERROR, marker(1, message="ValueError: x"), None).message
    )


def test_download_output(tmp_path: Path) -> None:
    fake = FakeKaggle().on("output")
    assert download_output(fake.cli(), "me/k", tmp_path / "out") == tmp_path / "out"
    assert fake.calls == [("kernels", "output", "me/k", "-p", str(tmp_path / "out"))]


NOISE = "SyntaxWarning: invalid escape sequence '\\d'"


def test_read_log_cuts_kaggle_noise(tmp_path: Path) -> None:
    entries = [
        {"stream_name": "stdout", "time": 1.0, "data": "[k2m] running train.py\n"},
        {"stream_name": "stdout", "time": 2.0, "data": '{"step": 1}\n{"step": 2}\n'},
        {
            "stream_name": "stderr",
            "time": 2.5,
            "data": "<string>:1: SyntaxWarning: invalid escape sequence '\\d'\n",
        },
        {"stream_name": "stdout", "time": 3.0, "data": "[k2m] train.py exited with code 75\n"},
        {"stream_name": "stderr", "time": 4.0, "data": "[NbConvertApp] Converting notebook\n"},
        {"stream_name": "stderr", "time": 4.1, "data": "/usr/local/lib/x.py:1: SyntaxWarning: y\n"},
    ]
    (tmp_path / "k2m-demo.log").write_text(json.dumps(entries))
    assert read_log(tmp_path) == [
        "[k2m] running train.py",
        '{"step": 1}',
        '{"step": 2}',
        "[k2m] train.py exited with code 75",
    ]


def test_read_log_without_json_or_file(tmp_path: Path) -> None:
    assert read_log(tmp_path) == []
    (tmp_path / "k.log").write_text("plain\ntext\n")
    assert read_log(tmp_path) == ["plain", "text"]


def test_read_output_marker(tmp_path: Path) -> None:
    assert read_output_marker(tmp_path) is None
    (tmp_path / "k2m_exit.json").write_text(marker(75).model_dump_json())
    found = read_output_marker(tmp_path)
    assert found is not None and found.exit_code == 75
    (tmp_path / "k2m_exit.json").write_text("{bad")
    assert read_output_marker(tmp_path) is None


def test_log_follower_streams_lines() -> None:
    lines: list[str] = []
    follower = LogFollower([sys.executable, "-c", "print('one'); print('two')"], lines.append)
    follower.thread.join(timeout=30)
    follower.stop()
    assert lines == ["one", "two"]


def test_log_follower_can_be_stopped_early() -> None:
    lines: list[str] = []
    script = "import time\nprint('start', flush=True)\ntime.sleep(30)\n"
    follower = LogFollower([sys.executable, "-c", script], lines.append)
    deadline = time.monotonic() + 30
    while not lines and time.monotonic() < deadline:
        time.sleep(0.05)
    follower.stop()
    assert lines == ["start"]
    assert follower.process.returncode is not None


def test_complete_without_marker_is_a_success() -> None:
    outcome = decide_outcome(KernelState.COMPLETE, None, None)
    assert outcome.kind is OutcomeKind.COMPLETE
    assert outcome.exit_code == 0
    assert "exited with code 0" in outcome.message


def test_waiting_survives_short_outages() -> None:
    answers = iter(
        [
            CliResult((), 1, "('Connection aborted.', RemoteDisconnected('closed'))"),
            CliResult((), 0, 'me/k has status "running"'),
            CliResult((), 1, "503 - Service Unavailable"),
            CliResult((), 0, 'me/k has status "complete"'),
        ]
    )
    fake = FakeKaggle().on_call("status", answer=lambda args: next(answers))
    # One retry per status call, so each scripted failure reaches the wait loop.
    cli = KaggleCli("kaggle", runner=fake, sleep=lambda s: None)
    monkey = pytest.MonkeyPatch()
    monkey.setattr("k2m.kaggle.status.get_status",
                   lambda c, k: parse_status(c.check("kernels", "status", k).output))  # fmt: skip
    try:
        assert wait_until_stopped(cli, "me/k", sleep=lambda s: None) is KernelState.COMPLETE
    finally:
        monkey.undo()


def test_waiting_gives_up_after_too_many_failures() -> None:
    fake = FakeKaggle().on("status", output="503 - Service Unavailable", code=1)
    with pytest.raises(KaggleError) as info:
        wait_until_stopped(fake.cli(), "me/k", sleep=lambda s: None, max_failures=2)
    assert info.value.kind == "network"


def test_waiting_stops_at_once_on_a_lasting_failure() -> None:
    fake = FakeKaggle().on("status", output="401 - Unauthorized", code=1)
    with pytest.raises(KaggleError):
        wait_until_stopped(fake.cli(), "me/k", sleep=lambda s: None)
    assert len(fake.calls) == 1


def test_log_filter_matches_the_real_kaggle_log() -> None:
    """Lines as they came from the first real Phase 6 run."""
    lines = [
        "Warning: Looks like you're using an outdated `kaggle` version (installed: 2.2.5), "
        "please consider upgrading to the latest version (2.2.6)",
        "[k2m] run kaggle-quickstart: setting up",
        '{"already_finished": true, "steps": 160}',
        "[k2m] train.py exited with code 0",
        "/usr/local/lib/python3.13/dist-packages/mistune.py:435: SyntaxWarning: invalid escape",
        "  cells[i][c] = re.sub('\\\\\\\\\\|', '|', cell)",
        "[NbConvertApp] Converting notebook __script__.ipynb to html",
    ]
    keep = LogFilter()
    assert [line for line in lines if keep(line)] == lines[1:4]


def test_a_planned_stop_is_not_shown_as_an_error() -> None:
    assert describe(KernelState.ERROR) == "stopped"
    assert describe(KernelState.RUNNING) == "running"
