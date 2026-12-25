"""Tests for k2m.modal_runner.runner and the hidden ``k2m modal`` commands."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from click import unstyle
from torch import nn
from typer.testing import CliRunner

from k2m.ckpt.manager import Checkpointer
from k2m.cli import modal_cmd
from k2m.cli.app import app
from k2m.config.loader import load_config
from k2m.errors import ModalError, StorageError
from k2m.modal_runner.runner import ModalRunner
from k2m.runs import Event, OutcomeKind
from k2m.runtime.marker import RunMarker, write_marker
from k2m.storage.memory import MemoryStorage
from tests import fake_modal_sdk as fake
from tests.fake_modal_sdk import PENDING, FakeModal

NOW = 1_000_000.0


def make_project(tmp_path: Path, modal: str = "  gpu: L4\n", extra: str = "") -> Path:
    """A project with a k2m.yaml for Modal; returns the config path."""
    root = tmp_path / "project"
    root.mkdir(parents=True, exist_ok=True)
    (root / "train.py").write_text("print('train')\n")
    path = root / "k2m.yaml"
    path.write_text(
        f"run_name: demo\nscript: train.py\nstorage:\n  volume: vol\nmodal:\n{modal}{extra}"
    )
    return path


def result(code: int, seconds: float = 100.0, message: str = "") -> dict[str, Any]:
    """What the function on Modal returns."""
    return {"exit_code": code, "message": message, "started_unix": NOW + 5, "seconds": seconds}


def make(
    config: Path, sdk: FakeModal, storage: MemoryStorage | None = None, **kwargs: Any
) -> tuple[ModalRunner, list[Event]]:
    """A runner wired to fakes, and the list its events go to."""
    events: list[Event] = []
    options: dict[str, Any] = {
        "environ": {}, "on_event": events.append, "poll": 0,
        "sleep": lambda s: None, "clock": lambda: NOW, **kwargs,
    }  # fmt: skip
    runner = ModalRunner(
        load_config(config), config, sdk=sdk, storage=storage or MemoryStorage(), **options
    )
    return runner, events


def put_marker(storage: MemoryStorage, code: int, step: int | None, at: float = NOW + 50) -> None:
    """Leave a marker in storage, as the Session does."""
    marker = RunMarker(exit_code=code, reason="x", step=step, platform="modal", finished_unix=at)
    write_marker(marker, storage=storage, prefix="demo")


def test_complete_run(tmp_path: Path) -> None:
    storage = MemoryStorage()
    put_marker(storage, 0, 160)
    sdk = FakeModal(PENDING, result(0))
    runner, events = make(make_project(tmp_path), sdk, storage)
    run = runner.run()
    assert run.outcome is not None and run.outcome.kind is OutcomeKind.COMPLETE
    assert run.outcome.resume_step == 160
    launch, bundle = sdk.spawned[0]
    assert launch["script"] == "train.py" and launch["ckpt_mount"] == "/k2m-ckpts"
    assert launch["launched_unix"] == NOW
    assert launch["deadline_unix"] == NOW + 23.5 * 3600
    assert bundle
    assert [e.state for e in events if e.state] == ["running", "stopped"]
    assert runner.ledger.spent_usd == pytest.approx(100 * run.call.usd_per_second)


def test_time_budget_hands_off_and_spend_cap_does_not(tmp_path: Path) -> None:
    storage = MemoryStorage()
    put_marker(storage, 75, 52)
    by_time = make(make_project(tmp_path), FakeModal(result(75)), storage)[0].run()
    assert by_time.outcome is not None and by_time.outcome.kind is OutcomeKind.HANDOFF

    capped = make_project(tmp_path / "b", "  gpu: L4\n  spend_cap_usd: 1\n")
    by_money = make(capped, FakeModal(result(75)), storage)[0].run()
    assert by_money.call.limited_by == "spend_cap"
    assert by_money.outcome is not None
    assert by_money.outcome.kind is OutcomeKind.CAP_REACHED
    assert by_money.outcome.exit_code == 75
    assert "saved at step 52; raise modal.spend_cap_usd" in by_money.outcome.message


def test_cap_covers_all_calls_of_a_run(tmp_path: Path) -> None:
    config = make_project(tmp_path, "  gpu: L4\n  spend_cap_usd: 1\n")
    first = make(config, FakeModal(result(75, seconds=1800)))[0].run()
    again, _ = make(config, FakeModal(result(75)))
    budget = again.prepare().budget
    spent = 1800 * first.call.usd_per_second
    assert budget.spent_usd == pytest.approx(spent)
    assert budget.max_usd == pytest.approx(1 - spent)


def test_script_failure_before_any_session(tmp_path: Path) -> None:
    storage = MemoryStorage()
    put_marker(storage, 0, 10, at=NOW - 100)  # left over from an earlier run
    run = make(make_project(tmp_path), FakeModal(result(1)), storage)[0].run()
    assert run.outcome is not None and run.outcome.kind is OutcomeKind.USER_ERROR


def test_container_lost(tmp_path: Path) -> None:
    lost = fake.RemoteError("worker lost")
    nothing = make(make_project(tmp_path), FakeModal(lost))[0].run()
    assert nothing.outcome is not None and nothing.outcome.kind is OutcomeKind.K2M_ERROR
    assert "worker lost" in nothing.outcome.message

    storage = MemoryStorage()
    ckpt = Checkpointer(storage, prefix="demo", every_steps=1, scratch=tmp_path / "s")
    ckpt.resume_or_start(model=nn.Linear(1, 1))
    ckpt.save(step=7)
    saved = make(make_project(tmp_path / "b"), FakeModal(lost), storage)[0].run()
    assert saved.outcome is not None and saved.outcome.kind is OutcomeKind.HANDOFF
    assert saved.outcome.resume_step == 7


def test_second_call_is_refused_while_one_is_running(tmp_path: Path) -> None:
    config = make_project(tmp_path)
    runner, _ = make(config, FakeModal(PENDING))
    runner.start(runner.prepare())
    with pytest.raises(ModalError) as info:
        make(config, FakeModal(PENDING))[0].prepare()
    assert info.value.kind == "already_running"
    # Once it has ended, its cost is recorded and the next call may start.
    later, _ = make(config, FakeModal(result(75, seconds=40)))
    later.prepare()
    assert later.ledger.last is not None and later.ledger.last.seconds == 40


def test_waiting_survives_outages_but_not_forever(tmp_path: Path) -> None:
    blip = fake.ServiceError("blip")
    run = make(make_project(tmp_path), FakeModal(blip, blip, result(0)))[0].run()
    assert run.outcome is not None and run.outcome.kind is OutcomeKind.COMPLETE
    runner, _ = make(make_project(tmp_path / "b"), FakeModal(blip))
    with pytest.raises(ModalError):
        runner.wait(runner.start(runner.prepare()), max_failures=3)


def test_progress_reads_the_heartbeat(tmp_path: Path) -> None:
    storage = MemoryStorage()
    runner, _ = make(make_project(tmp_path), FakeModal(PENDING), storage)
    run = runner.start(runner.prepare())
    runner.clock = lambda: NOW + 3600
    assert runner.progress(run).step is None
    storage.files["demo/heartbeat.json"] = json.dumps({"step": 9, "updated_unix": NOW - 1}).encode()
    assert runner.progress(run).step is None  # from an earlier call
    storage.files["demo/heartbeat.json"] = json.dumps({"step": 9, "updated_unix": NOW + 1}).encode()
    progress = runner.progress(run)
    assert progress.step == 9
    assert progress.usd == pytest.approx(3600 * run.call.usd_per_second)
    storage.files["demo/heartbeat.json"] = b"{half"
    assert runner.progress(run).step is None


def test_data_and_requirements(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("1")
    config = make_project(
        tmp_path, extra=f"data:\n  local_path: {data}\nrequirements: requirements.txt\n"
    )
    (config.parent / "requirements.txt").write_text("rich\n")
    sdk = FakeModal(result(0))
    make(config, sdk)[0].run()
    digest = next(iter(sdk.volumes["k2m-demo-data"].files)).split("/")[0]
    assert sdk.spawned[0][0]["data_dir"] == f"/k2m-data/{digest}"
    assert sdk.deployed[0]["volumes"]["/k2m-data"] == ("read-only", "k2m-demo-data")
    steps = [step[0] for step in sdk.deployed[0]["image"].steps]
    assert "pip_install_from_requirements" in steps


def test_checks_before_anything_starts(tmp_path: Path) -> None:
    config = make_project(tmp_path)
    text = config.read_text()
    config.write_text(text.replace("  volume: vol", f"  backend: local\n  path: {tmp_path}"))
    with pytest.raises(ModalError, match="Modal cannot reach"):
        make(config, FakeModal())[0].prepare()
    config.write_text(text.replace("  volume: vol", "  backend: hf_hub\n  repo_id: a/b"))
    with pytest.raises(ModalError, match="HF_TOKEN is not set"):
        make(config, FakeModal())[0].prepare()
    sdk = FakeModal(result(0))
    make(config, sdk, environ={"HF_TOKEN": "hf_x"})[0].run()
    assert sdk.deployed[0]["secrets"] == [{"HF_TOKEN": "hf_x"}]
    assert "ckpt_mount" not in sdk.spawned[0][0]


def test_storage_problem_falls_back_to_the_returned_code(tmp_path: Path) -> None:
    class Broken(MemoryStorage):
        """Storage that cannot be read."""

        def list(self, prefix: str = "") -> list[str]:
            """Always fail."""
            raise StorageError("unreachable")

    runner, events = make(make_project(tmp_path), FakeModal(result(0)), Broken())
    run = runner.run()
    assert run.outcome is not None and run.outcome.kind is OutcomeKind.COMPLETE
    assert any(e.kind == "warning" for e in events)


# ---------------------------------------------------------------- the CLI
cli = CliRunner()


def use(
    monkeypatch: pytest.MonkeyPatch, sdk: FakeModal, storage: MemoryStorage | None = None
) -> None:
    """Make the commands use the fakes, with no real waiting and a fake log."""
    store = storage or MemoryStorage()

    def build(config: Any, path: Path, **kwargs: Any) -> ModalRunner:
        kwargs.update(poll=0, clock=lambda: NOW)
        return ModalRunner(config, path, sdk=sdk, storage=store, environ={}, **kwargs)

    script = (
        "print('[k2m] running train.py'); print('step 9'); "
        "print('[k2m] train.py exited with code 0'); print('after the end')"
    )
    monkeypatch.setattr(modal_cmd, "make_runner", build)
    monkeypatch.setattr(modal_cmd, "log_command", lambda run: [sys.executable, "-c", script])


def invoke(*args: str) -> tuple[int, str]:
    """Run ``k2m modal <args>``; returns the exit code and the output as one line."""
    done = cli.invoke(app, ["modal", *args])
    return done.exit_code, " ".join(unstyle(done.output).split())


def test_cli_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = str(make_project(tmp_path))
    sdk = FakeModal(PENDING, result(0))
    use(monkeypatch, sdk)
    code, text = invoke("run", "-c", config, "--dry-run")
    assert code == 0 and "nothing was started" in text and not sdk.spawned
    code, text = invoke("run", "-c", config)
    assert code == 0, text
    assert "budget: 23.5 h on L4, about $" in text
    assert "started k2m-demo (fc-1): https://modal.com/id/fc-1" in text
    assert "│ step 9" in text and "after the end" not in text
    assert "COMPLETE training finished" in text
    assert "Cost of this run on Modal so far" in text


def test_cli_detached_run_status_attach_and_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = str(make_project(tmp_path))
    storage = MemoryStorage()
    sdk = FakeModal(PENDING)
    use(monkeypatch, sdk, storage)
    assert "has not been started on Modal" in invoke("status", "-c", config)[1]
    code, text = invoke("run", "-c", config, "--no-wait")
    assert code == 0 and "goes on without this terminal" in text
    assert "running · $0.00 of $25 spent" in invoke("status", "-c", config)[1]
    code, text = invoke("run", "-c", config)
    assert code == 2 and "already has a call going" in text and "k2m modal attach" in text
    assert "saves a checkpoint first" in invoke("stop", "-c", config)[1]
    assert sdk.cancelled == ["fc-1"]

    put_marker(storage, 76, 12)
    sdk.results = [fake.RemoteError("cancelled")]
    code, text = invoke("attach", "-c", config, "--no-follow")
    assert code == 75, text
    assert "HANDOFF stopped by a signal; continue from step 12" in text
    assert "HANDOFF" in invoke("status", "-c", config)[1]
    assert "nothing to stop" in invoke("stop", "-c", config)[1]


def test_cli_ctrl_c_leaves_the_run_going(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = FakeModal(KeyboardInterrupt())
    use(monkeypatch, sdk)
    code, text = invoke("run", "-c", str(make_project(tmp_path)), "--no-follow")
    assert code == 0, text
    assert "the run goes on on Modal" in text
    assert sdk.cancelled == []


def test_cli_missing_payment_method(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = FakeModal()
    sdk.deploy_errors = [RuntimeError("Please add a payment method to use L4 GPU functions.")]
    use(monkeypatch, sdk)
    code, text = invoke("run", "-c", str(make_project(tmp_path)))
    assert code == 2
    assert "gpu: none" in text


def test_log_command(tmp_path: Path) -> None:
    runner, _ = make(make_project(tmp_path), FakeModal(PENDING))
    command = modal_cmd.log_command(runner.start(runner.prepare()))
    assert command[1:] == [
        "-m", "modal", "app", "logs", "k2m-demo", "--follow", "--function-call", "fc-1",
    ]  # fmt: skip
