"""End-to-end: the example script stops itself before its time budget, then continues.

This is the local stand-in for a Kaggle run reaching its time budget: the real
script runs as a separate process with a budget of under a second, must stop on
its own with exit code 75 after saving, leave a ``k2m_exit.json`` that says
"resume", and finish when started again, with every step's loss equal to a run
that was never stopped. A SIGTERM case checks the same for exit code 76, which
is what Modal sends before it shuts a container down.
"""

from __future__ import annotations

import json
import signal
import subprocess
from pathlib import Path

import pytest

from k2m.exitcodes import ExitCode
from k2m.runtime.marker import RunMarker
from tests.test_kill_resume import command, losses, parse, run_to_completion


def read_marker_file(ckpt_dir: Path) -> RunMarker:
    """The exit marker the script left in its checkpoint folder."""
    return RunMarker.model_validate_json((ckpt_dir / "k2m_exit.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory: pytest.TempPathFactory) -> dict[int, float]:
    """Losses of a run that was never stopped."""
    return losses(run_to_completion(tmp_path_factory.mktemp("uninterrupted")))


def test_budget_stop_then_resume_matches_an_uninterrupted_run(
    tmp_path: Path, uninterrupted: dict[int, float]
) -> None:
    first = subprocess.run(
        command(tmp_path, "--budget-seconds", "0.6", "--step-delay", "0.02"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert first.returncode == ExitCode.BUDGET_REACHED, first.stderr
    before = parse(first.stdout.splitlines())
    stopped_at = max(losses(before))
    marker = read_marker_file(tmp_path)
    assert marker.should_resume
    assert marker.reason == "budget_reached"
    assert marker.step == stopped_at  # saved at the step it stopped on, not an older one

    after = run_to_completion(tmp_path)
    assert after[0] == {"resumed_from_step": stopped_at}
    assert {**losses(before), **losses(after)} == uninterrupted
    assert read_marker_file(tmp_path).finished

    # A third run has nothing left to do.
    again = run_to_completion(tmp_path)
    assert again == [{"already_finished": True, "steps": max(uninterrupted)}]


def test_sigterm_saves_and_exits_76(tmp_path: Path, uninterrupted: dict[int, float]) -> None:
    lines = []
    with subprocess.Popen(
        command(tmp_path, "--step-delay", "0.02"),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line)
            if json.loads(line).get("step", 0) >= 13:
                process.send_signal(signal.SIGTERM)
                lines.extend(process.stdout)  # read to the end
                break
        process.wait(timeout=60)
    assert process.returncode == ExitCode.INTERRUPTED
    before = parse(lines)
    marker = read_marker_file(tmp_path)
    assert marker.reason == "interrupted"
    assert marker.step == max(losses(before))

    after = run_to_completion(tmp_path)
    assert after[0] == {"resumed_from_step": marker.step}
    assert {**losses(before), **losses(after)} == uninterrupted
