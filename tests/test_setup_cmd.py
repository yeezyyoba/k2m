"""Tests for ``k2m init``, ``k2m check`` and the checks behind them."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click import unstyle
from typer.testing import CliRunner

from k2m.checks import Check, Level, run_checks
from k2m.cli import setup_cmd
from k2m.cli.app import app
from k2m.config.loader import load_config
from k2m.errors import KaggleError, StorageError
from k2m.project import Answers, config_text, guess_script, slug
from k2m.storage.memory import MemoryStorage
from tests.fake_modal_sdk import AuthError
from tests.kaggle_fakes import FakeKaggle

cli = CliRunner()
READY = [Check("Kaggle", Level.OK, "signed in as me"), Check("Modal", Level.OK, "signed in")]


@pytest.fixture(autouse=True)
def no_account(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Start without Kaggle credentials, whatever this computer has."""
    for name in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "no-kaggle"))


def use_checks(monkeypatch: pytest.MonkeyPatch, checks: list[Check]) -> None:
    """Make the commands show these results."""
    monkeypatch.setattr(setup_cmd, "check_project", lambda cfg, path: iter(checks))


def invoke(*args: str, answers: str | None = None) -> tuple[int, str]:
    """Run a command; returns the exit code and the output as one line."""
    done = cli.invoke(app, list(args), input=answers)
    return done.exit_code, " ".join(unstyle(done.output).split())


# ------------------------------------------------------------------- init
def test_init_in_an_empty_folder_makes_a_project_that_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_checks(monkeypatch, READY)
    folder = tmp_path / "My Demo"
    code, text = invoke("init", str(folder), "--yes", "--username", "me")
    assert code == 0, text
    assert "a small training script" in text and "k2m run" in text and "k2m check #" not in text
    cfg = load_config(folder / "k2m.yaml")
    assert (cfg.run_name, cfg.script.name) == ("my-demo", "train.py")
    assert (cfg.kaggle.username, cfg.kaggle.accelerator, cfg.modal.gpu) == ("me", "none", "none")

    # The script it wrote trains, saves and finishes. Storage: a local folder.
    config = folder / "k2m.yaml"
    config.write_text(
        config.read_text().replace("backend: modal_volume", "backend: local\n  path: ckpts")
    )
    script = folder / "train.py"
    script.write_text(script.read_text().replace("STEP_PAUSE = 0.1", "STEP_PAUSE = 0.0"))
    env = {**os.environ, "K2M_PLATFORM": "local"}
    for expected in ('"step": 160', "already finished"):
        done = subprocess.run(
            [sys.executable, "train.py"], cwd=folder, env=env, capture_output=True, text=True,
            check=False,
        )  # fmt: skip
        assert done.returncode == 0, done.stderr
        assert expected in done.stdout


def test_init_asks_and_keeps_an_existing_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "fit.py").write_text("import k2m\n")
    (tmp_path / "requirements.txt").write_text("einops\n")
    use_checks(monkeypatch, [Check("Kaggle", Level.PROBLEM, "no credentials", "Create a token")])
    code, text = invoke("init", str(tmp_path), answers="\nbig-run\nme\n\n")
    assert code == 0, text
    assert "✗ Kaggle: no credentials Fix: Create a token" in text and "k2m check #" in text
    cfg = load_config(tmp_path / "k2m.yaml")
    assert (cfg.run_name, cfg.script.name, cfg.modal.gpu) == ("big-run", "fit.py", "L4")
    assert cfg.kaggle.accelerator == "gpu" and cfg.requirements is not None
    assert (tmp_path / "fit.py").read_text() == "import k2m\n"


def test_init_does_not_replace_a_config_or_write_a_bad_one(tmp_path: Path) -> None:
    config = tmp_path / "k2m.yaml"
    config.write_text("mine")
    code, text = invoke("init", str(tmp_path), "--yes")
    assert code == 2 and "already exists" in text and config.read_text() == "mine"
    code, text = invoke("init", str(tmp_path), "--yes", "--force", "--run-name", "Bad Name")
    assert code == 2 and "run_name" in text and config.read_text() == "mine"
    assert not (tmp_path / "train.py").exists()  # nothing half-done


def test_config_text_survives_awkward_answers(tmp_path: Path) -> None:
    path = tmp_path / "k2m.yaml"
    path.write_text(config_text(Answers(run_name="123", script="a b.py", username="007")))
    cfg = load_config(path)
    assert (cfg.run_name, cfg.script.name, cfg.kaggle.username) == ("123", "a b.py", "007")


def test_guesses(tmp_path: Path) -> None:
    assert guess_script(tmp_path) is None
    (tmp_path / "a.py").touch()
    assert guess_script(tmp_path) == "a.py"
    (tmp_path / "b.py").touch()
    assert guess_script(tmp_path) is None
    (tmp_path / "train.py").touch()
    assert guess_script(tmp_path) == "train.py"
    assert slug("x" * 80) == "x" * 50 and slug("--") == "my-run"


# ------------------------------------------------------------------ check
def test_check_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "k2m.yaml"
    assert "k2m init" in invoke("check", "-c", str(config))[1]  # no config yet
    config.write_text(config_text(Answers(run_name="demo")))
    use_checks(monkeypatch, [*READY, Check("script", Level.WARNING, "hm", "look")])
    code, text = invoke("check", "-c", str(config))
    assert code == 0 and "! script: hm Fix: look" in text and "Ready." in text
    use_checks(monkeypatch, [Check("Modal", Level.PROBLEM, "not signed in", "modal setup")])
    code, text = invoke("check", "-c", str(config))
    assert code == 2 and "1 to fix" in text


class SignIn:
    """The part of ``modal`` the checks use; ``error`` is what Modal answers."""

    def __init__(self, error: Exception | None = None) -> None:
        """Remember the answer."""
        self.error = error
        self.Volume = SimpleNamespace(from_name=lambda name, create_if_missing: self)

    def hydrate(self) -> None:
        """Contact Modal."""
        if self.error:
            raise self.error


class NotFoundError(Exception):
    """Same name as Modal's."""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project that is ready; returns the config path."""
    (tmp_path / "train.py").write_text("from k2m.session import Session\n")
    path = tmp_path / "k2m.yaml"
    path.write_text(config_text(Answers(run_name="demo", username="me")))
    return path


def results(config: Path, **changes: Any) -> dict[str, Check]:
    """Run the real checks against fakes; returns them by name."""
    kaggle = changes.pop("kaggle", None) or FakeKaggle().on("list").on("status", output="ready")
    options: dict[str, Any] = {
        "make_cli": kaggle.cli,
        "get_sdk": lambda: SignIn(NotFoundError("no volume")),
        "open_storage": lambda storage, environ: MemoryStorage(),
        "environ": {"KAGGLE_API_TOKEN": "x"},
        **changes,
    }
    return {check.name: check for check in run_checks(load_config(config), config, **options)}


def test_everything_ready(project: Path) -> None:
    found = results(project)
    assert {check.level for check in found.values()} == {Level.OK}, found
    assert found["storage token on Kaggle"].detail == "me/k2m-secrets"
    assert "payment method" in found["Modal"].detail


def test_every_problem_is_shown_at_once(project: Path) -> None:
    (project.parent / "train.py").unlink()

    def signed_out() -> SignIn:
        """Modal without a token."""
        return SignIn(AuthError("Token missing"))

    found = results(project, environ={}, home=project.parent, get_sdk=signed_out)
    problems = {name for name, check in found.items() if check.level is Level.PROBLEM}
    assert problems == {"script", "Kaggle", "Modal"}  # storage: the same problem as Modal
    assert "k2m login" in (found["Modal"].hint or "")
    assert all(found[name].hint for name in problems)


def test_missing_storage_token(project: Path) -> None:
    kaggle = FakeKaggle().on("list").on("status", output="404 - Not Found", code=1)
    check = results(project, kaggle=kaggle)["storage token on Kaggle"]
    assert check.level is Level.PROBLEM and "k2m login" in (check.hint or "")


def edit(config: Path, old: str, new: str) -> None:
    """Change the config."""
    text = config.read_text()
    assert old in text
    config.write_text(text.replace(old, new))


def test_problems_in_the_project(project: Path) -> None:
    (project.parent / "train.py").write_text("print('hello')\n")
    assert results(project)["script"].level is Level.WARNING
    edit(project, "# requirements: requirements.txt", "requirements: missing.txt")
    assert "missing.txt does not exist" in results(project)["project"].detail
    edit(project, "requirements: missing.txt", "data:\n  local_path: nowhere")
    assert "data folder" in results(project)["project"].detail
    edit(project, "data:\n  local_path: nowhere", "")
    edit(project, '"train.py"', '"../train.py"')
    assert "outside the project folder" in results(project)["project"].detail


def test_other_setups(project: Path) -> None:
    def broken(storage: Any, environ: Any) -> MemoryStorage:
        """Storage that cannot be reached."""
        raise StorageError("no route")

    assert results(project, open_storage=broken)["checkpoint storage"].detail == "no route"
    edit(project, 'gpu: "L4"', 'gpu: "none"')
    assert "payment" not in results(project)["Modal"].detail
    edit(project, "backend: modal_volume", "backend: hf_hub\n  repo_id: me/ckpts")
    assert "HF_TOKEN" in results(project)["Modal"].detail
    edit(project, "backend: hf_hub\n  repo_id: me/ckpts", "backend: local\n  path: ckpts")
    assert "cannot reach" in results(project)["storage token on Kaggle"].detail
    edit(project, "  accelerator: gpu", "  accelerator: gpu\n  enabled: false")
    assert "Kaggle" not in results(project)


def test_a_missing_package_is_a_problem_not_a_crash(project: Path) -> None:
    def missing() -> Any:
        """No Kaggle CLI."""
        raise KaggleError("not installed", hint="pip install", kind="missing_cli")

    assert results(project, make_cli=missing)["Kaggle"].hint == "pip install"


# ---------------------------------------------------------- a fresh computer
def test_commands_work_without_pytorch(tmp_path: Path) -> None:
    # `pip install k2m` does not install PyTorch: training happens elsewhere.
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import k2m.cli.app as a; import k2m.controller.machine, k2m.runs, k2m.checks\n"
        "sys.argv = ['k2m', *sys.argv[1:]]; a.app()\n"
    )
    for args in (["--version"], ["list", str(tmp_path)]):
        done = subprocess.run(
            [sys.executable, "-c", code, *args], capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, done.stderr


def test_iterating_shows_results_as_they_come(project: Path) -> None:
    checks = run_checks(load_config(project), project)
    assert isinstance(checks, Iterator) and next(checks).name == "script"


def test_config_for_another_account_than_the_sign_in(project: Path) -> None:
    home = project.parent
    (home / ".kaggle").mkdir()
    sign_in = home / ".kaggle" / "credentials.json"
    sign_in.write_text('{"username": "someone-else"}')
    sign_in.chmod(0o600)
    check = results(project, environ={}, home=home)["Kaggle"]
    assert check.level is Level.PROBLEM and "someone-else" in check.detail
    sign_in.write_text('{"username": "ME"}')
    assert results(project, environ={}, home=home)["Kaggle"].level is Level.OK


def test_init_takes_the_username_from_the_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("k2m.cli.setup_cmd.signed_in_username", lambda: "signed-in")
    code, _ = invoke("init", str(tmp_path / "p"), "--yes", "--no-check")
    assert code == 0
    assert load_config(tmp_path / "p" / "k2m.yaml").kaggle.username == "signed-in"
