"""Tests for ``k2m list``, ``k2m logs`` and ``k2m download``."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from click import unstyle
from typer.testing import CliRunner

from k2m.ckpt.manager import Checkpointer
from k2m.cli import results_cmd
from k2m.cli.app import app
from k2m.controller.state import Attempt, Phase, RunState, StateStore
from k2m.modal_runner.ledger import CallRecord, Ledger
from k2m.storage.memory import MemoryStorage
from tests.kaggle_fakes import FakeKaggle

cli = CliRunner()


@pytest.fixture
def config(tmp_path: Path) -> Path:
    """A minimal config file."""
    path = tmp_path / "k2m.yaml"
    path.write_text("run_name: demo\nscript: t.py\nstorage:\n  volume: v\n")
    return path


def invoke(*args: str) -> tuple[int, str, str]:
    """Run a command; returns the exit code, standard output, and all output on one line."""
    done = cli.invoke(app, list(args))
    return done.exit_code, done.stdout, " ".join(unstyle(done.output).split())


def save(config: Path, *attempts: Attempt, phase: Phase = Phase.COMPLETE) -> None:
    """Save the state of run ``demo``."""
    state = RunState(run_name="demo", phase=phase, created_unix=5, attempts=list(attempts))
    StateStore(config.parent, "demo").save(state)


def on(platform: Any, **fields: Any) -> Attempt:
    """An attempt that ended, unless ``ended_unix=None``."""
    return Attempt(
        **{
            "platform": platform, "reference": "me/k2m-demo" if platform == "kaggle" else "fc-1",
            "version": 3, "started_unix": 1000.0, "ended_unix": 2000.0, **fields,
        }
    )  # fmt: skip


# ------------------------------------------------------------------- list
def test_list(config: Path) -> None:
    assert "No runs in" in invoke("list", str(config.parent))[2]
    save(config, on("kaggle", resume_step=50), on("modal", resume_step=160), on("modal"))
    ledger = Ledger(config.parent / ".k2m" / "modal" / "demo" / "calls.json")
    ledger.add(CallRecord(call_id="c", app_name="a", launched_unix=0, budget_seconds=9,
                          usd_per_second=0.5, seconds=3))  # fmt: skip
    (config.parent / ".k2m" / "runs" / "broken.json").write_text("{")
    code, _, text = invoke("list", str(config.parent))
    assert code == 0
    assert "demo" in text and "complete" in text and "160" in text and "$1.50" in text
    assert "kaggle → modal" in text and "unreadable" in text
    ledger.path.write_text("{")
    assert "?" in invoke("list", str(config.parent))[2]


# ------------------------------------------------------------------- logs
def test_logs_needs_a_run_and_a_valid_attempt(config: Path) -> None:
    assert "has not been started" in invoke("logs", "-c", str(config))[2]
    save(config)
    assert "no attempts yet" in invoke("logs", "-c", str(config))[2]
    save(config, on("kaggle"))
    code, _, text = invoke("logs", "-c", str(config), "-a", "2")
    assert code == 2 and "Choose 1 to 1" in text


def test_logs_of_an_ended_kaggle_attempt(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save(config, on("kaggle"), on("modal"))
    log = json.dumps([{"data": "one\ntwo\n"}, {"data": "[k2m] t.py exited with code 0\n"},
                      {"data": "[NbConvertApp] noise\n"}])  # fmt: skip
    kaggle = FakeKaggle().on("logs", "me/k2m-demo/3", output=log)
    monkeypatch.setattr(results_cmd, "make_cli", kaggle.cli)
    code, stdout, _ = invoke("logs", "-c", str(config), "-a", "1", "-n", "2")
    assert (code, stdout) == (0, "two\n[k2m] t.py exited with code 0\n")

    # Once downloaded, the saved copy is used and Kaggle is not asked again.
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(1000))
    folder = config.parent / ".k2m" / "kaggle" / "demo" / f"output-v3-{stamp}"
    folder.mkdir(parents=True)
    (folder / "k2m-demo.log").write_text(json.dumps([{"data": "saved\n"}]))
    assert invoke("logs", "-c", str(config), "-a", "1")[1] == "saved\n"
    assert len(kaggle.calls) == 1


def test_logs_of_an_ended_modal_attempt(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save(config, on("kaggle"), on("modal"))
    answers = [
        subprocess.CompletedProcess([], 0, "step 1\nstep 2\n", ""),
        subprocess.CompletedProcess([], 0, "", ""),
        subprocess.CompletedProcess([], 1, "", "app not found"),
    ]
    commands: list[list[str]] = []

    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        """Answer as scripted."""
        commands.append(command)
        return answers.pop(0)

    monkeypatch.setattr(results_cmd, "run_command", run)
    assert invoke("logs", "-c", str(config))[1] == "step 1\nstep 2\n"
    command = " ".join(commands[0])
    assert "app logs k2m-demo --function-call fc-1 --tail 1000" in command
    assert "--since 1970-01-01T00:16:40+00:00 --until 1970-01-01T00:34:20+00:00" in command
    assert "The log is empty" in invoke("logs", "-c", str(config))[2]
    code, _, text = invoke("logs", "-c", str(config))
    assert code == 2 and "app not found" in text and "limited time" in text


def test_an_attempt_that_never_started_has_no_log(config: Path) -> None:
    save(config, on("kaggle", reference="", version=None))
    assert "never started" in invoke("logs", "-c", str(config))[2]


@pytest.mark.parametrize("platform", ["kaggle", "modal"])
def test_logs_of_a_running_attempt_are_live(
    config: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    save(config, on(platform, ended_unix=None), phase=Phase(platform))
    monkeypatch.setattr(results_cmd, "make_cli", FakeKaggle().cli)
    seen: list[list[str]] = []
    real = results_cmd.follow_log

    def follow(command: list[str], on_line: Any) -> Any:
        """Stream a small program instead of the platform's command."""
        seen.append(command)
        return real([sys.executable, "-c", "print('live 1'); print('live 2')"], on_line)

    monkeypatch.setattr(results_cmd, "follow_log", follow)
    code, stdout, _ = invoke("logs", "-c", str(config))
    assert (code, stdout) == (0, "live 1\nlive 2\n")
    assert ("-f" if platform == "kaggle" else "--follow") in seen[0]


def test_ctrl_c_stops_showing_the_log(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save(config, on("modal", ended_unix=None), phase=Phase.MODAL)
    stopped = threading.Event()

    def alive() -> bool:
        """Press Ctrl+C."""
        raise KeyboardInterrupt

    follower = SimpleNamespace(thread=SimpleNamespace(is_alive=alive), stop=stopped.set)
    monkeypatch.setattr(results_cmd, "follow_log", lambda command, on_line: follower)
    code, _, text = invoke("logs", "-c", str(config))
    assert code == 0 and "the run goes on" in text and stopped.is_set()


# --------------------------------------------------------------- download
@pytest.fixture
def storage(monkeypatch: pytest.MonkeyPatch) -> MemoryStorage:
    """Storage with checkpoints of run ``demo`` at steps 10 and 20."""
    stored = MemoryStorage()
    monkeypatch.setattr(results_cmd, "open_storage", lambda config: stored)
    return stored


def fill(storage: MemoryStorage) -> torch.nn.Module:
    """Save two checkpoints; returns the model."""
    model = torch.nn.Linear(2, 2)
    ckpt = Checkpointer(storage, prefix="demo", platform="modal")
    ckpt.resume_or_start(model=model)
    ckpt.save(step=10)
    ckpt.save(step=20, metrics={"loss": 0.25})
    return model


def test_download_newest_and_by_step(config: Path, storage: MemoryStorage) -> None:
    code, _, text = invoke("download", "-c", str(config))
    assert code == 2 and "no checkpoint yet" in text
    model = fill(storage)
    code, _, text = invoke("download", "-c", str(config), "--model-only")
    assert code == 0, text
    assert "step 20, saved on Modal (loss 0.25)" in text
    folder = config.parent / "checkpoints" / "demo"
    weights = torch.load(folder / "step-0000000020" / "model.pt")
    assert torch.equal(weights["weight"], model.state_dict()["weight"])

    out = config.parent / "elsewhere"
    assert invoke("download", "-c", str(config), "--step", "10", "-o", str(out))[0] == 0
    files = sorted(path.name for path in (out / "step-0000000010").iterdir())
    assert files == ["manifest.json", "state.pt"]
    assert "Stored steps: 10, 20" in invoke("download", "-c", str(config), "--step", "15")[2]


def test_a_complete_download_is_not_repeated(config: Path, storage: MemoryStorage) -> None:
    fill(storage)
    assert invoke("download", "-c", str(config))[0] == 0
    del storage.files["demo/step-0000000020/state.pt"]
    storage.files["demo/step-0000000020/state.pt"] = b"changed"
    assert invoke("download", "-c", str(config))[0] == 0  # the local copy is right


def test_a_damaged_download_is_refused(config: Path, storage: MemoryStorage) -> None:
    fill(storage)
    storage.files["demo/step-0000000020/state.pt"] = b"damaged"
    code, _, text = invoke("download", "-c", str(config))
    assert code == 2 and "damaged" in text and "--step" in text
    assert list((config.parent / "checkpoints").rglob("state.pt*")) == []


def test_model_only_without_pytorch(
    config: Path, storage: MemoryStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    fill(storage)
    monkeypatch.setitem(sys.modules, "torch", None)
    code, _, text = invoke("download", "-c", str(config), "--model-only")
    assert code == 2 and "pip install torch" in text
