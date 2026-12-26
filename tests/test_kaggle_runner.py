"""Tests for k2m.kaggle.runner and the hidden ``k2m kaggle`` commands.

Kaggle is the fake from ``kaggle_fakes``; checkpoint storage is in memory.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from click import unstyle
from torch import nn
from typer.testing import CliRunner

from k2m.ckpt.manager import Checkpointer
from k2m.cli import kaggle_cmd
from k2m.cli.app import app
from k2m.cli.live import LiveWait
from k2m.config.loader import load_config
from k2m.errors import KaggleError, StorageError
from k2m.kaggle.cli import CliResult, KaggleCli
from k2m.kaggle.metadata import CODE_FILE
from k2m.kaggle.output import LogFollower
from k2m.kaggle.runner import Event, KaggleRunner
from k2m.kaggle.status import KernelState, OutcomeKind
from k2m.runtime.marker import RunMarker, write_marker
from k2m.storage.memory import MemoryStorage
from tests.kaggle_fakes import FakeKaggle

PUSHED = (
    "Kernel version 4 successfully pushed. Please check progress at "
    "https://www.kaggle.com/code/me/k2m-demo"
)
FINISHED = RunMarker(exit_code=0, reason="finished", step=64).model_dump_json()
HANDOFF_AT_9 = RunMarker(exit_code=75, reason="budget_reached", step=9).model_dump_json()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """A home folder with a Kaggle access token."""
    token = tmp_path / "home" / ".kaggle" / "access_token"
    token.parent.mkdir(parents=True)
    token.write_text("token")
    token.chmod(0o600)
    return tmp_path / "home"


def make_project(tmp_path: Path, extra: str = "") -> Path:
    """A project with a k2m.yaml for Kaggle; returns the config path."""
    project = tmp_path / "project"
    project.mkdir(parents=True)
    (project / "train.py").write_text("print('train')\n")
    config = project / "k2m.yaml"
    config.write_text(
        "run_name: demo\nscript: train.py\nstorage:\n  volume: vol\n"
        "kaggle:\n  username: me\n  time_budget_hours: 1\n" + extra
    )
    return config


def fake_kaggle(
    states: list[str], output: dict[str, str] | None = None, on_output: Any = None
) -> FakeKaggle:
    """A Kaggle that accepts the push, reports ``states`` in turn and returns ``output`` files."""
    sequence = iter(states)

    def status(args: tuple[str, ...]) -> CliResult:
        return CliResult(args, 0, f'me/k2m-demo has status "{next(sequence)}"')

    def download(args: tuple[str, ...]) -> CliResult:
        folder = Path(args[args.index("-p") + 1])
        for name, text in (output or {}).items():
            (folder / name).write_text(text)
        if on_output is not None:
            on_output()
        return CliResult(args, 0, "Output file downloaded")

    return (
        FakeKaggle()
        .on("datasets", "list", output="ref,title")
        .on("datasets", "status", "me/k2m-secrets", output="ready")
        .on("kernels", "push", output=PUSHED)
        .on_call("kernels", "status", answer=status)
        .on_call("kernels", "output", answer=download)
    )


def runner_for(
    config_path: Path, fake: FakeKaggle, home: Path, storage: MemoryStorage, **kwargs: Any
) -> tuple[KaggleRunner, list[Event]]:
    """A runner wired to the fakes, and the list its events go to."""
    events: list[Event] = []
    runner = KaggleRunner(
        load_config(config_path),
        config_path,
        cli=fake.cli(),
        storage=storage,
        environ={},
        home=home,
        on_event=events.append,
        poll=0,
        sleep=lambda seconds: None,
        **kwargs,
    )
    return runner, events


def log_text(*lines: str) -> str:
    """A Kaggle log file with these lines."""
    return json.dumps([{"stream_name": "stdout", "time": 0, "data": line + "\n"} for line in lines])


def test_handoff_run(tmp_path: Path, home: Path) -> None:
    storage = MemoryStorage()
    config = make_project(tmp_path)

    def kernel_writes_marker() -> None:
        marker = RunMarker(exit_code=75, reason="budget_reached", step=31, platform="kaggle")
        write_marker(marker, storage=storage, prefix="demo")

    fake = fake_kaggle(
        ["queued", "running", "error"],
        output={
            "k2m_exit.json": RunMarker(exit_code=75, reason="budget_reached").model_dump_json(),
            "k2m-demo.log": log_text(
                "[k2m] running train.py", "step 31", "[k2m] train.py exited with code 75"
            ),
        },
        on_output=kernel_writes_marker,
    )
    runner, events = runner_for(config, fake, home, storage)
    run = runner.run()

    assert run.kernel_id == "me/k2m-demo"
    assert run.version == 4
    assert run.state is KernelState.ERROR  # how Kaggle reports exit code 75 (spike 3)
    assert run.outcome is not None
    assert run.outcome.kind is OutcomeKind.HANDOFF
    assert run.outcome.resume_step == 31  # from the fuller marker in storage
    assert run.log[-1] == "[k2m] train.py exited with code 75"
    states = [e.state for e in events if e.kind == "state"]
    assert states == [KernelState.QUEUED, KernelState.RUNNING, KernelState.ERROR]

    push_args = fake.called("kernels", "push")[0]
    folder = Path(push_args[push_args.index("-p") + 1])
    metadata = json.loads((folder / "kernel-metadata.json").read_text())
    assert metadata["dataset_sources"] == ["me/k2m-secrets"]
    assert metadata["enable_gpu"] is True
    assert (folder / CODE_FILE).read_text().startswith("# Generated by k2m")
    assert push_args[push_args.index("--timeout") + 1] == str(3600 + 1200)
    assert folder.parent == config.parent / ".k2m" / "kaggle" / "demo"


def test_complete_run(tmp_path: Path, home: Path) -> None:
    config = make_project(tmp_path)
    fake = fake_kaggle(
        ["complete"],
        output={
            "k2m_exit.json": RunMarker(exit_code=0, reason="finished", step=64).model_dump_json()
        },
    )
    run = runner_for(config, fake, home, MemoryStorage())[0].run()
    assert run.outcome is not None and run.outcome.kind is OutcomeKind.COMPLETE
    assert run.outcome.exit_code == 0


def test_killed_without_marker_hands_off_from_a_fresh_checkpoint(
    tmp_path: Path, home: Path
) -> None:
    storage = MemoryStorage()
    config = make_project(tmp_path)

    def kernel_saved_then_died() -> None:
        ckpt = Checkpointer(storage, prefix="demo", every_steps=1, scratch=tmp_path / "s")
        ckpt.resume_or_start(model=nn.Linear(1, 1))
        ckpt.save(step=7)

    fake = fake_kaggle(["cancel_acknowledged"], on_output=kernel_saved_then_died)
    run = runner_for(config, fake, home, storage)[0].run()
    assert run.outcome is not None
    assert run.outcome.kind is OutcomeKind.HANDOFF
    assert run.outcome.resume_step == 7
    assert "cancelled" in run.outcome.message


def test_old_checkpoints_and_markers_do_not_count(tmp_path: Path, home: Path) -> None:
    storage = MemoryStorage()
    ckpt = Checkpointer(storage, prefix="demo", every_steps=1, scratch=tmp_path / "s")
    ckpt.resume_or_start(model=nn.Linear(1, 1))
    ckpt.save(step=3)  # from an earlier run, before this push
    old = RunMarker(exit_code=0, reason="finished", finished_unix=time.time() - 3600)
    write_marker(old, storage=storage, prefix="demo")
    config = make_project(tmp_path)
    time.sleep(0.01)
    run = runner_for(config, fake_kaggle(["error"]), home, storage)[0].run()
    assert run.outcome is not None
    assert run.outcome.kind is OutcomeKind.K2M_ERROR  # nothing from this run: stop and report


class BrokenStorage(MemoryStorage):
    """Storage that cannot be read."""

    def list(self, prefix: str = "") -> list[str]:
        """Always fail."""
        raise StorageError("volume unreachable")

    def get_file(self, key: str, local: Path) -> None:
        """Always fail."""
        raise StorageError("volume unreachable")


def test_storage_problems_fall_back_to_the_output_marker(tmp_path: Path, home: Path) -> None:
    config = make_project(tmp_path)
    fake = fake_kaggle(
        ["error"],
        output={"k2m_exit.json": RunMarker(exit_code=1, reason="error",
                                           message="ValueError: bad").model_dump_json()},
    )  # fmt: skip
    run, events = runner_for(config, fake, home, BrokenStorage())
    result = run.run()
    assert result.outcome is not None and result.outcome.kind is OutcomeKind.USER_ERROR
    assert any("could not read checkpoint storage" in e.message for e in events)


def test_failed_download_is_a_warning(tmp_path: Path, home: Path) -> None:
    config = make_project(tmp_path)
    fake = fake_kaggle(["error"])
    fake.rules.insert(0, (("kernels", "output"), CliResult((), 1, "500 - Server Error"), False))
    runner, events = runner_for(config, fake, home, MemoryStorage())
    run = runner.run()
    assert run.outcome is not None and run.outcome.kind is OutcomeKind.K2M_ERROR
    assert any("could not download" in e.message for e in events)


def test_completed_run_whose_output_cannot_be_downloaded(tmp_path: Path, home: Path) -> None:
    """Replay the first real Phase 6 run, which ended as a false K2M_ERROR.

    The kernel printed already_finished and exited 0, the output download kept
    dropping, and the marker in storage was from an earlier run.
    """
    storage = MemoryStorage()
    old = RunMarker(exit_code=0, reason="finished", step=160, finished_unix=time.time() - 86400)
    write_marker(old, storage=storage, prefix="demo")
    config = make_project(tmp_path)
    fake = fake_kaggle(["running", "complete"])
    dropped = "('Connection aborted.', RemoteDisconnected('Remote end closed connection'))"
    fake.rules.insert(0, (("kernels", "output"), CliResult((), 1, dropped), False))
    runner, events = runner_for(config, fake, home, storage)
    run = runner.run()
    assert len(fake.called("kernels", "output")) == 4  # retried before giving up
    assert run.outcome is not None
    assert run.outcome.kind is OutcomeKind.COMPLETE
    assert run.outcome.exit_code == 0
    assert any("could not download" in e.message for e in events)


def test_no_wait_returns_after_the_push(tmp_path: Path, home: Path) -> None:
    fake = fake_kaggle([])
    run = runner_for(make_project(tmp_path), fake, home, MemoryStorage())[0].run(wait=False)
    assert run.state is None
    assert not fake.called("kernels", "status")


def test_cpu_run_with_an_existing_dataset(tmp_path: Path, home: Path) -> None:
    config = make_project(tmp_path, "data:\n  kaggle_dataset: other/mnist\n")
    config.write_text(
        config.read_text().replace("username: me", "username: me\n  accelerator: none")
    )
    fake = fake_kaggle([])
    runner, events = runner_for(config, fake, home, MemoryStorage())
    folder, _ = runner.prepare()
    metadata = json.loads((folder / "kernel-metadata.json").read_text())
    assert metadata["dataset_sources"] == ["me/k2m-secrets", "other/mnist"]
    assert metadata["enable_gpu"] is False
    assert any("data: other/mnist (attached)" in e.message for e in events)


@pytest.mark.parametrize(
    ("extra", "message"),
    [("", "kaggle.enabled is false"), ("x", "Kaggle cannot reach")],
)
def test_checks_before_anything_is_uploaded(
    tmp_path: Path, home: Path, extra: str, message: str
) -> None:
    config = make_project(tmp_path)
    text = config.read_text()
    if extra:
        text = text.replace("  volume: vol\n", f"  backend: local\n  path: {tmp_path}\n")
    else:
        text = text.replace("username: me", "username: me\n  enabled: false")
    config.write_text(text)
    fake = FakeKaggle()
    with pytest.raises(KaggleError, match=message):
        runner_for(config, fake, home, MemoryStorage())[0].prepare()
    assert fake.calls == []


def test_cli_created_on_first_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/kaggle")
    config = make_project(tmp_path)
    runner = KaggleRunner(load_config(config), config)
    assert runner.cli.executable == "/usr/bin/kaggle"
    assert runner.cli is runner.cli


# ---------------------------------------------------------------- the CLI
cli_runner = CliRunner()


def use_fakes(
    monkeypatch: pytest.MonkeyPatch, fake: FakeKaggle, home: Path, executable: str = "kaggle"
) -> None:
    """Make the commands use the fake Kaggle, in-memory storage and no real waiting."""

    def make(config: Any, path: Path, **kwargs: Any) -> KaggleRunner:
        kwargs.update(poll=0, sleep=lambda seconds: None)
        return KaggleRunner(
            config, path, cli=KaggleCli(executable, runner=fake, sleep=lambda s: None),
            storage=MemoryStorage(),
            environ={}, home=home, **kwargs,
        )  # fmt: skip

    monkeypatch.setattr(kaggle_cmd, "make_runner", make)
    monkeypatch.setattr(
        kaggle_cmd, "KaggleCli", lambda: KaggleCli(executable, runner=fake, sleep=lambda s: None)
    )
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(home / ".kaggle"))
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)


def test_cli_run_reports_a_handoff(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_project(tmp_path)
    fake = fake_kaggle(
        ["running", "error"],
        output={
            "k2m_exit.json": RunMarker(
                exit_code=75, reason="budget_reached", step=9
            ).model_dump_json(),
            "k2m-demo.log": log_text("step 9", "[k2m] train.py exited with code 75"),
        },
    )
    use_fakes(monkeypatch, fake, home)
    result = cli_runner.invoke(app, ["kaggle", "run", "-c", str(config), "--no-follow"])
    out = unstyle(result.stdout)
    assert result.exit_code == 75, out
    assert "pushed me/k2m-demo version 4" in out
    assert "Kaggle: running" in out
    assert "HANDOFF time budget reached; continue from step 9" in out
    assert "│ step 9" in out  # the log tail, since it was not streamed
    assert "Output and log:" in out


def test_cli_run_streams_the_log(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_exe = tmp_path / "kaggle"
    fake_exe.write_text(
        f"#!{sys.executable}\n"
        'print("Warning: Looks like you\'re using an outdated `kaggle` version (2.2.5)")\n'
        "print('live line from kaggle logs -f')\n"
        "print('[k2m] train.py exited with code 0')\n"
        "print('[NbConvertApp] Converting notebook __script__.ipynb to html')\n"
    )
    fake_exe.chmod(0o755)
    config = make_project(tmp_path)
    fake = fake_kaggle(
        ["running", "running", "complete"],
        output={"k2m_exit.json": RunMarker(exit_code=0, reason="finished").model_dump_json()},
    )
    use_fakes(monkeypatch, fake, home, executable=str(fake_exe))
    result = cli_runner.invoke(app, ["kaggle", "run", "-c", str(config)])
    out = unstyle(result.stdout)
    assert result.exit_code == 0, out
    assert "COMPLETE training finished" in out
    assert "outdated" not in out and "NbConvertApp" not in out


def test_cli_dry_run_and_no_wait(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_project(tmp_path)
    fake = fake_kaggle([])
    use_fakes(monkeypatch, fake, home)
    dry = cli_runner.invoke(app, ["kaggle", "run", "-c", str(config), "--dry-run"])
    assert dry.exit_code == 0
    # Join the words again: Rich wraps long lines at the terminal's width.
    assert "(not pushed)" in " ".join(unstyle(dry.stdout).split())
    assert not fake.called("push")
    started = cli_runner.invoke(app, ["kaggle", "run", "-c", str(config), "--no-wait"])
    assert started.exit_code == 0
    assert "k2m kaggle status" in " ".join(unstyle(started.stdout).split())


def test_cli_errors_show_the_hint(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_project(tmp_path)
    fake = FakeKaggle().on("datasets", "list", output="401 - Unauthorized", code=1)
    use_fakes(monkeypatch, fake, home)
    result = cli_runner.invoke(app, ["kaggle", "run", "-c", str(config)])
    assert result.exit_code == 2
    err = unstyle(result.stderr)
    assert "Error:" in err and "401" in err
    assert "Hint:" in err and "access_token" in err


def test_cli_status(tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeKaggle().on("kernels", "status", output='me/k2m-demo has status "running"')
    use_fakes(monkeypatch, fake, home)
    result = cli_runner.invoke(app, ["kaggle", "status", "-c", str(make_project(tmp_path))])
    assert result.exit_code == 0
    assert "me/k2m-demo: running" in unstyle(result.stdout)
    broken = cli_runner.invoke(app, ["kaggle", "status", "-c", str(tmp_path / "missing.yaml")])
    assert broken.exit_code == 2


def test_cli_secrets(tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    uploaded: dict[str, str] = {}

    def create(args: tuple[str, ...]) -> CliResult:
        folder = Path(args[args.index("-p") + 1])
        uploaded.update(json.loads((folder / "k2m_secrets.json").read_text()))
        return CliResult(args, 0, "ok")

    fake = (
        FakeKaggle()
        .on("datasets", "status", output="404", code=1, once=True)
        .on_call("create", answer=create)
        .on("datasets", "status", output="ready")
    )
    use_fakes(monkeypatch, fake, home)
    answers = iter(["ak-123", "as-456"])
    monkeypatch.setattr("getpass.getpass", lambda prompt: next(answers))
    result = cli_runner.invoke(app, ["kaggle", "secrets", "-c", str(make_project(tmp_path))])
    out = unstyle(result.stdout)
    assert result.exit_code == 0, out
    assert "created private dataset me/k2m-secrets" in out
    assert "ak-123" not in out and "as-456" not in out
    assert uploaded == {"MODAL_TOKEN_ID": "ak-123", "MODAL_TOKEN_SECRET": "as-456"}

    answers = iter(["oops", "as-456"])
    bad = cli_runner.invoke(app, ["kaggle", "secrets", "-c", str(make_project(tmp_path / "b"))])
    assert bad.exit_code == 2
    assert "oops" not in unstyle(bad.stderr)


def test_one_platform_commands_are_listed_apart() -> None:
    everyday, apart = unstyle(cli_runner.invoke(app, ["--help"]).stdout).split("One platform")
    assert "k2m kaggle" not in everyday
    assert "kaggle" in apart and "modal" in apart


def test_live_wait_redraws_and_starts_the_log_once(monkeypatch: pytest.MonkeyPatch) -> None:
    updates: list[str] = []

    class FakeStatus:
        """Records status-line text."""

        def update(self, text: str) -> None:
            """Remember the text."""
            updates.append(text)

    started: list[bool] = []
    live = LiveWait(FakeStatus(), "Kaggle", lambda: started.append(True))  # type: ignore[arg-type]
    live.on_event(Event("warning", "storage is slow"))
    live.on_event(Event("state", "Kaggle: running", "running"))
    live.on_event(Event("state", "Kaggle: running", "running"))
    assert started == [True]
    live.sleep(0.05)
    assert updates and "Kaggle: [bold]running[/]" in updates[0]


def test_live_log_text_is_repaired() -> None:
    # What the Kaggle CLI prints for a progress bar and Amharic text.
    garbled = "100%|███| ሰላም".encode().decode("latin-1")
    code = "import sys; sys.stdout.reconfigure(encoding='utf-8'); "
    code += f"print({garbled!r}, 'café', sep='\\n')"
    lines: list[str] = []
    follower = LogFollower([sys.executable, "-c", code], lines.append)
    follower.thread.join(timeout=20)
    follower.stop()
    assert lines == ["100%|███| ሰላም", "café"]
