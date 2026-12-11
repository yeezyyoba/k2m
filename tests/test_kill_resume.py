"""End-to-end: kill the example training script with SIGKILL, restart it, and compare.

This is the closest local stand-in for Kaggle stopping a run abruptly (spike 5
showed Kaggle's stop gives no chance to clean up). The script is started as a
real separate process, killed without warning part-way through, possibly in the
middle of writing a checkpoint, and started again with the same command. Every
step's loss must match a run that was never interrupted.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "quickstart" / "train.py"
EVERY = 10  # checkpoint interval used below


def command(ckpt_dir: Path, *extra: str) -> list[str]:
    """The command line that runs the example."""
    return [
        sys.executable,
        str(EXAMPLE),
        "--ckpt-dir",
        str(ckpt_dir),
        "--every-steps",
        str(EVERY),
        *extra,
    ]


def parse(lines: list[str]) -> list[dict[str, Any]]:
    """Parse the script's JSON-lines output."""
    return [json.loads(line) for line in lines if line.strip()]


def losses(records: list[dict[str, Any]]) -> dict[int, float]:
    """Map each step to its loss; a later record for the same step replaces an earlier one."""
    return {int(r["step"]): float(r["loss"]) for r in records if "loss" in r}


def run_to_completion(ckpt_dir: Path) -> list[dict[str, Any]]:
    """Run the example until it finishes and return its records."""
    result = subprocess.run(
        command(ckpt_dir), capture_output=True, text=True, check=True, timeout=300
    )
    return parse(result.stdout.splitlines())


def run_and_kill(ckpt_dir: Path, kill_after_step: int) -> list[dict[str, Any]]:
    """Start the example, SIGKILL it once it reports ``kill_after_step``, return its records."""
    lines = []
    # The `with` block closes the output pipe even though the process is killed.
    with subprocess.Popen(
        command(ckpt_dir, "--step-delay", "0.02"),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line)
            if json.loads(line).get("step", 0) >= kill_after_step:
                process.kill()  # SIGKILL on POSIX: no cleanup, no chance to save
                break
        process.wait(timeout=30)
    assert process.returncode != 0, "the script should have been killed, not finished"
    return parse(lines)


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory: pytest.TempPathFactory) -> dict[int, float]:
    """Losses of a run that was never stopped (computed once for all cases)."""
    return losses(run_to_completion(tmp_path_factory.mktemp("uninterrupted")))


# 5: before the first checkpoint; 27: between checkpoints; 40: on a checkpoint
# step, so the kill can land while that checkpoint is being written.
@pytest.mark.parametrize("kill_after_step", [5, 27, 40])
def test_killed_run_resumes_to_identical_results(
    tmp_path: Path, uninterrupted: dict[int, float], kill_after_step: int
) -> None:
    before = run_and_kill(tmp_path, kill_after_step)
    after = run_to_completion(tmp_path)

    resumes = [r["resumed_from_step"] for r in after if "resumed_from_step" in r]
    # The newest checkpoint certainly finished is the one before the kill step:
    # the step's line is printed before its own checkpoint is saved, so a kill
    # at a save step can land in the middle of that save.
    certainly_saved = ((kill_after_step - 1) // EVERY) * EVERY
    if certainly_saved == 0 and not resumes:
        pass  # killed before the first checkpoint finished: starts from scratch
    else:
        assert len(resumes) == 1
        assert resumes[0] % EVERY == 0
        assert resumes[0] >= certainly_saved

    assert after[-1] == {"done": True, "steps": max(uninterrupted)}
    combined = losses(before) | losses(after)
    assert combined == uninterrupted  # every step, exactly
