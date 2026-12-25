"""Tests for k2m.modal_runner.remote, the function that runs on Modal.

Training scripts run as real subprocesses. The last test rehearses the whole
point of k2m: a run that starts on Kaggle and finishes on Modal.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from k2m.kaggle.package import build_bundle, kernel_script
from k2m.modal_runner import remote
from tests.test_kaggle_entry import TRAIN, launch_for, project, run_kernel
from tests.test_kaggle_entry import marker as kaggle_marker


def modal_launch(tmp_path: Path, proj: Path, seconds: float, **overrides: Any) -> dict[str, Any]:
    """Launch settings for a call that may run ``seconds``, unpacking under tmp_path."""
    launch = launch_for(tmp_path, proj)
    now = time.time()
    launch.update(
        project_dir=str(tmp_path / "on-modal"),
        data_dir=None,
        launched_unix=now,
        deadline_unix=now + seconds,
        **overrides,
    )
    return launch


def test_exit_code_and_environment(tmp_path: Path) -> None:
    script = (
        "import json, os, sys, k2m\n"
        "keys = ['K2M_CONFIG', 'K2M_PLATFORM', 'K2M_DATA_DIR', 'K2M_MODAL_VOLUME_MOUNT']\n"
        "seen = {k: os.environ[k] for k in keys}\n"
        "seen['k2m'] = k2m.__file__\n"
        "seen['budget'] = float(os.environ['K2M_TIME_BUDGET_SECONDS'])\n"
        f"open({str(tmp_path / 'seen.json')!r}, 'w').write(json.dumps(seen))\n"
        "sys.exit(3)\n"
    )
    proj = project(tmp_path / "p", script)
    launch = modal_launch(tmp_path, proj, 500, ckpt_mount="/k2m-ckpts")
    launch["data_dir"] = str(tmp_path)
    result = remote.train(launch, build_bundle(proj).encoded())
    assert result["exit_code"] == 3
    assert result["seconds"] >= 0
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["K2M_PLATFORM"] == "modal"
    assert seen["K2M_MODAL_VOLUME_MOUNT"] == "/k2m-ckpts"
    assert seen["K2M_DATA_DIR"] == str(tmp_path)
    assert seen["k2m"].startswith(str(tmp_path / "on-modal" / "_k2m_src"))
    assert 490 < seen["budget"] <= 500


def test_deadline_counts_from_the_launch(tmp_path: Path) -> None:
    launch = {"config": "k2m.yaml", "deadline_unix": 1000.0}
    env = remote.build_env(launch, tmp_path, now=900.0)
    assert env["K2M_TIME_BUDGET_SECONDS"] == "100.0"
    late = remote.build_env(launch, tmp_path, now=2000.0)  # restarted after the deadline
    assert late["K2M_TIME_BUDGET_SECONDS"] == "1.0"


def test_setup_failures_are_k2m_errors(tmp_path: Path) -> None:
    proj = project(tmp_path / "p", "")
    launch = modal_launch(tmp_path, proj, 60)
    assert remote.train(launch, "bm90IGEgdGFy")["exit_code"] == 2
    launch["data_dir"] = str(tmp_path / "missing")
    result = remote.train(launch, build_bundle(proj).encoded())
    assert result["exit_code"] == 2
    assert "training data is not at" in result["message"]


def interrupt_when(path: Path) -> None:
    """Send this process SIGINT once ``path`` exists, as Modal does before preempting."""

    def watch() -> None:
        while not path.exists():
            time.sleep(0.02)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=watch, daemon=True).start()


def test_stop_request_reaches_the_script(tmp_path: Path) -> None:
    script = (
        "import pathlib, signal, sys, time\n"
        f"root = pathlib.Path({str(tmp_path)!r})\n"
        "def stop(*_):\n    (root / 'saved').touch()\n    sys.exit(76)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "(root / 'ready').touch()\n"
        "time.sleep(60)\n"
    )
    interrupt_when(tmp_path / "ready")
    with pytest.raises(KeyboardInterrupt):  # Modal must see it, to start the call again
        remote.run_script([sys.executable, "-c", script], tmp_path, dict(os.environ), 20)
    assert (tmp_path / "saved").exists()


def test_script_that_ignores_the_stop_request_is_killed(tmp_path: Path) -> None:
    script = (
        "import pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"pathlib.Path({str(tmp_path / 'ready')!r}).touch()\n"
        "time.sleep(60)\n"
    )
    interrupt_when(tmp_path / "ready")
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        remote.run_script([sys.executable, "-c", script], tmp_path, dict(os.environ), 0.3)
    assert time.monotonic() - started < 30


def test_run_that_starts_on_kaggle_finishes_on_modal(tmp_path: Path) -> None:
    budget = "kaggle:\n  time_budget_hours: 0.0002\ncheckpoint:\n  safety_margin_seconds: 0\n"
    proj = project(tmp_path / "p", TRAIN, yaml_extra=budget)
    bundle = build_bundle(proj)
    script = tmp_path / "k2m_kernel.py"
    script.write_text(kernel_script(launch_for(tmp_path, proj), bundle))
    kaggle = run_kernel(script, {**os.environ, "KAGGLE_KERNEL_RUN_TYPE": "Batch"})
    assert kaggle.returncode == 75, kaggle.stdout + kaggle.stderr
    stopped_at = kaggle_marker(tmp_path)["step"]

    # A first, very short Modal call moves on from Kaggle's checkpoint and stops again.
    storage_marker = tmp_path / "ckpts" / "demo" / "k2m_exit.json"
    first = remote.train(modal_launch(tmp_path, proj, 1.0), bundle.encoded())
    middle = json.loads(storage_marker.read_text())
    assert middle["platform"] == "modal"
    assert middle["step"] >= stopped_at + 1
    if first["exit_code"] == 75:  # a very fast machine may finish within the second
        assert middle["step"] < 60
        second = remote.train(modal_launch(tmp_path, proj, 600), bundle.encoded())
        assert second["exit_code"] == 0
    final = json.loads(storage_marker.read_text())
    assert (final["reason"], final["step"], final["platform"]) == ("finished", 60, "modal")
