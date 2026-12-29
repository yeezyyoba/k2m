"""Tests for ``k2m run``, ``resume``, ``status`` and ``stop``."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click import unstyle
from typer.testing import CliRunner

from k2m.cli import run_cmd
from k2m.cli.app import app
from k2m.controller.state import Attempt, Phase, StateStore
from k2m.modal_runner.ledger import CallRecord, Ledger
from k2m.runs import OutcomeKind
from k2m.runtime.owner import stop_requested
from tests.test_controller import World, outcome, state

cli = CliRunner()


@pytest.fixture
def config(tmp_path: Path) -> Path:
    """A minimal config file."""
    path = tmp_path / "k2m.yaml"
    path.write_text("run_name: demo\nscript: t.py\nstorage:\n  volume: v\n")
    return path


def use(monkeypatch: pytest.MonkeyPatch, world: World) -> None:
    """Make the commands use scripted runners."""
    world.kaggle.cli = SimpleNamespace(executable="kaggle")
    monkeypatch.setattr(run_cmd, "make_kaggle", lambda *a, **k: world.kaggle)
    monkeypatch.setattr(run_cmd, "make_modal", lambda *a, **k: world.modal)
    progress = SimpleNamespace(step=1, usd=0.0, cap_usd=25.0)
    wait = world.modal.wait

    def wait_with_cost(run: Any, *, on_progress: Any) -> Any:
        """Report a progress the display can show."""
        return wait(run, on_progress=lambda _: on_progress(progress))

    world.modal.wait = wait_with_cost


def invoke(*args: str) -> tuple[int, str]:
    """Run a command; returns the exit code and the output as one line."""
    done = cli.invoke(app, list(args))
    return done.exit_code, " ".join(unstyle(done.output).split())


def test_run_reports_the_failover_and_the_end(
    tmp_path: Path, config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World(tmp_path, [outcome("handoff", 52)], [outcome("complete", 160)])
    use(monkeypatch, world)
    code, text = invoke("run", "-c", str(config), "--no-follow")
    assert code == 0, text
    assert "checking that Modal could take over" in text
    assert "moving from Kaggle to Modal: it was handoff" in text
    assert "COMPLETE it was complete" in text


@pytest.mark.parametrize(
    ("kaggle", "modal", "code", "word"),
    [
        ([outcome("user_error")], [], 1, "FAILED"),
        ([outcome("k2m_error")], [], 2, "FAILED"),
        ([outcome("handoff", 5)], [outcome("cap_reached", 9)], 75, "CAPPED"),
    ],
)
def test_exit_codes(
    tmp_path: Path, config: Path, monkeypatch: pytest.MonkeyPatch,
    kaggle: list[Any], modal: list[Any], code: int, word: str,
) -> None:  # fmt: skip
    use(monkeypatch, World(tmp_path, kaggle, modal))
    found, text = invoke("run", "-c", str(config), "--no-follow")
    assert (found, word in text) == (code, True), text


def test_ctrl_c_then_status_then_resume(
    tmp_path: Path, config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World(tmp_path, [outcome("handoff", 5)], [KeyboardInterrupt(), outcome("complete", 9)])
    use(monkeypatch, world)
    code, text = invoke("run", "-c", str(config), "--no-follow")
    assert code == 0 and "`k2m resume` continues" in text
    text = invoke("status", "-c", str(config))[1]
    assert "demo: modal" in text and "going" in text and "it was handoff" in text
    code, text = invoke("resume", "-c", str(config), "--no-follow")
    assert code == 0 and "continuing to follow the run on Modal" in text


def test_nothing_to_resume_or_stop(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, World(config.parent, [], []))
    code, text = invoke("resume", "-c", str(config), "--no-follow")
    assert code == 2 and "k2m run" in text
    assert "has not been started" in invoke("status", "-c", str(config))[1]
    assert "nothing to stop" in invoke("stop", "-c", str(config))[1]


def test_stop_reaches_each_platform(
    tmp_path: Path, config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World(tmp_path, [outcome("complete")], [])
    use(monkeypatch, world)
    stopped: list[str] = []
    world.modal.stop = lambda run: stopped.append(run.call.call_id)
    store = StateStore(tmp_path, "demo")
    going = state("kaggle")
    going.attempts.append(Attempt(platform="kaggle", reference="me/k", started_unix=time.time()))
    store.save(going)
    world.kaggle.push(Path(), "me/k")  # claims the run
    text = invoke("stop", "-c", str(config))[1]
    assert "Kaggle's script sees this within about 60 seconds" in text
    assert stop_requested(world.storage, "demo") and stopped == []

    going.phase = Phase.MODAL
    going.attempts[-1] = Attempt(platform="modal", reference="fc-9", started_unix=time.time())
    store.save(going)
    world.modal.start("prepared")
    assert "Modal saves a checkpoint" in invoke("stop", "-c", str(config))[1]
    assert stop_requested(world.storage, "demo") and stopped == ["fc-9"]


def test_status_shows_steps_and_cost(
    tmp_path: Path, config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use(monkeypatch, World(tmp_path, [], []))
    StateStore(tmp_path, "demo").save(
        state("complete", ("kaggle", "handoff", 52, False), ("modal", "complete", 160, False))
    )
    Ledger(tmp_path / ".k2m" / "modal" / "demo" / "calls.json").add(
        CallRecord(call_id="fc-1", app_name="a", launched_unix=0, budget_seconds=9,
                   usd_per_second=0.5, seconds=3)
    )  # fmt: skip
    text = invoke("status", "-c", str(config))[1]
    assert "demo: complete" in text
    assert "52" in text and "160" in text
    assert "Modal cost: $1.50 (estimate)" in text


def test_log_commands() -> None:
    kaggle = Attempt(platform="kaggle", reference="me/k", started_unix=0, kind=OutcomeKind.HANDOFF)
    assert run_cmd.attempt_log_command(kaggle, "demo", "/bin/kaggle")[0] == "/bin/kaggle"
    modal = Attempt(platform="modal", reference="fc-1", started_unix=0)
    assert run_cmd.attempt_log_command(modal, "demo", "kaggle")[-1] == "fc-1"


def test_commands_are_visible_in_help() -> None:
    text = invoke("--help")[1]
    for name in (
        "login",
        "init",
        "check",
        "run",
        "resume",
        "status",
        "stop",
        "list",
        "logs",
        "download",
    ):
        assert name in text
