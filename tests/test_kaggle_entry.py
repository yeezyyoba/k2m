"""Tests for k2m.kaggle.entry, the code that runs on Kaggle.

The training scripts here run as real subprocesses, as on Kaggle. ``/kaggle``
is a temporary folder: ``launch["kaggle_root"]`` points the entry code at it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from k2m.config.loader import load_config
from k2m.kaggle import entry
from k2m.kaggle.package import build_bundle, build_launch, kernel_script


def project(root: Path, script: str, yaml_extra: str = "") -> Path:
    """A project folder with a k2m.yaml and the given training script."""
    root.mkdir(parents=True)
    (root / "k2m.yaml").write_text(
        "run_name: demo\nscript: train.py\nstorage:\n  backend: local\n"
        f"  path: {root.parent / 'ckpts'}\n" + yaml_extra
    )
    (root / "train.py").write_text(script)
    return root


def launch_for(tmp_path: Path, proj: Path, **overrides: Any) -> dict[str, Any]:
    """Launch settings pointing at a fake /kaggle under tmp_path, with no pip installs."""
    launch = build_launch(
        load_config(proj / "k2m.yaml"), proj / "k2m.yaml", data_dataset=None, needs_secrets=False
    )
    launch.update(
        packages=[],
        kaggle_root=str(tmp_path / "kaggle"),
        project_dir=str(tmp_path / "unpacked"),
        **overrides,
    )
    return launch


def marker(tmp_path: Path) -> dict[str, Any]:
    """The marker left in the fake /kaggle/working."""
    data: dict[str, Any] = json.loads(
        (tmp_path / "kaggle" / "working" / "k2m_exit.json").read_text()
    )
    return data


@pytest.fixture(autouse=True)
def _restore_environment() -> Any:
    """Secrets are loaded into os.environ; put it back after each test."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def test_script_exit_code_is_returned_and_recorded(tmp_path: Path) -> None:
    proj = project(tmp_path / "p", "import sys\nprint('hi')\nsys.exit(3)\n")
    code = entry.main(launch_for(tmp_path, proj), build_bundle(proj).encoded())
    assert code == 3
    assert marker(tmp_path)["exit_code"] == 3
    assert marker(tmp_path)["reason"] == "error"
    assert marker(tmp_path)["platform"] == "kaggle"


def test_marker_written_by_the_script_is_kept(tmp_path: Path) -> None:
    script = (
        "import json, os, pathlib\n"
        "w = pathlib.Path(os.environ['K2M_KAGGLE_WORKING']); w.mkdir(parents=True)\n"
        "(w / 'k2m_exit.json').write_text(json.dumps({'exit_code': 75, 'step': 9}))\n"
        "raise SystemExit(75)\n"
    )
    proj = project(tmp_path / "p", script)
    assert entry.main(launch_for(tmp_path, proj), build_bundle(proj).encoded()) == 75
    assert marker(tmp_path) == {"exit_code": 75, "step": 9}


def test_environment_seen_by_the_script(tmp_path: Path) -> None:
    script = (
        "import json, os, k2m\n"
        "keys = ['K2M_CONFIG', 'K2M_DATA_DIR', 'MODAL_TOKEN_ID']\n"
        "out = {k: os.environ.get(k) for k in keys}\n"
        "out['k2m'] = k2m.__file__\n"
        "open(os.environ['OUT'], 'w').write(json.dumps(out))\n"
    )
    proj = project(tmp_path / "p", script)
    secrets = tmp_path / "kaggle" / "input" / "datasets" / "me" / "k2m-secrets"
    secrets.mkdir(parents=True)
    (secrets / "k2m_secrets.json").write_text(json.dumps({"MODAL_TOKEN_ID": "ak-1", "x": 5}))
    data = tmp_path / "kaggle" / "input" / "k2m-demo-data"
    data.mkdir(parents=True)
    os.environ["OUT"] = str(tmp_path / "seen.json")
    launch = launch_for(tmp_path, proj, needs_secrets=True, data_dataset="me/k2m-demo-data")
    assert entry.main(launch, build_bundle(proj).encoded()) == 0
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["MODAL_TOKEN_ID"] == "ak-1"
    assert seen["K2M_DATA_DIR"] == str(data)
    assert seen["K2M_CONFIG"] == str(tmp_path / "unpacked" / "k2m.yaml")
    assert seen["k2m"].startswith(str(tmp_path / "unpacked" / "_k2m_src"))  # the bundled copy
    assert marker(tmp_path)["reason"] == "finished"


@pytest.mark.parametrize(
    ("overrides", "files", "message"),
    [
        ({"needs_secrets": True}, {}, "k2m-secrets dataset is not attached"),
        ({"data_dataset": "me/missing"}, {}, "data dataset me/missing is not attached"),
        ({"needs_secrets": True}, {"s/k2m_secrets.json": "{bad"}, "could not be read"),
        ({"needs_secrets": True}, {"s/k2m_secrets.json": "[1]"}, "must hold a JSON object"),
    ],
)
def test_setup_failures_are_k2m_errors(
    tmp_path: Path, overrides: dict[str, Any], files: dict[str, str], message: str
) -> None:
    for name, text in files.items():
        path = tmp_path / "kaggle" / "input" / name
        path.parent.mkdir(parents=True)
        path.write_text(text)
    proj = project(tmp_path / "p", "raise SystemExit('should not run')\n")
    code = entry.main(launch_for(tmp_path, proj, **overrides), build_bundle(proj).encoded())
    assert code == 2
    assert marker(tmp_path)["reason"] == "k2m_error"
    assert message in marker(tmp_path)["message"]


def test_damaged_bundle(tmp_path: Path) -> None:
    proj = project(tmp_path / "p", "")
    assert entry.main(launch_for(tmp_path, proj), "bm90IGEgdGFyLmd6") == 2
    assert "could not be unpacked" in marker(tmp_path)["message"]


def test_script_killed_by_a_signal(tmp_path: Path) -> None:
    proj = project(tmp_path / "p", "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n")
    assert entry.main(launch_for(tmp_path, proj), build_bundle(proj).encoded()) == 137


def test_pip_install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("subprocess.run", fake_run)
    entry.pip_install(["modal>=1.0"], tmp_path / "requirements.txt")
    assert seen[0][1:4] == ["-m", "pip", "install"]
    assert seen[0][-3:] == ["modal>=1.0", "-r", str(tmp_path / "requirements.txt")]


def test_pip_failure_is_a_setup_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "ERROR: No matching distribution\n")

    monkeypatch.setattr("subprocess.run", fake_run)
    with pytest.raises(entry.SetupError, match="No matching distribution"):
        entry.pip_install(["nope"], None)


def test_marker_cannot_be_written(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    assert not entry.write_marker_if_missing(blocker / "working", 0, "x")
    assert "could not write" in capsys.readouterr().out


def test_find_path_depth_and_kind(tmp_path: Path) -> None:
    deep = tmp_path / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (deep / "target").write_text("")
    assert entry.find_path(tmp_path, "target", want_dir=False) == deep / "target"
    assert entry.find_path(tmp_path, "target", want_dir=True) is None
    assert entry.find_path(tmp_path, "target", want_dir=False, max_depth=1) is None
    assert entry.find_path(tmp_path / "missing", "target", want_dir=False) is None


def test_optional_secrets_missing_is_fine(tmp_path: Path) -> None:
    assert entry.load_secrets(tmp_path, required=False) == []


TRAIN = """
import time
import torch
from k2m.session import Session

torch.manual_seed(0)
model = torch.nn.Linear(2, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
with Session.from_config() as session:
    info = session.resume_or_start(model=model, optimizer=opt)
    if session.already_finished:
        raise SystemExit(0)
    step = info.step
    while step < 60:
        loss = model(torch.ones(1, 2)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        print({"step": step, "w": round(model.weight.sum().item(), 6)}, flush=True)
        time.sleep(0.02)
        session.step(step)
    session.finish(step=step)
"""


def run_kernel(script_path: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run a generated kernel script the way Kaggle does."""
    return subprocess.run(
        [sys.executable, str(script_path)], capture_output=True, text=True, env=env, timeout=300
    )


def test_generated_kernel_hands_off_then_finishes(tmp_path: Path) -> None:
    """Rehearse a whole Kaggle run locally: budget stop (75), then resume to the end (0)."""
    budget = "kaggle:\n  time_budget_hours: 0.0002\ncheckpoint:\n  safety_margin_seconds: 0\n"
    proj = project(tmp_path / "p", TRAIN, yaml_extra=budget)
    script = tmp_path / "k2m_kernel.py"
    script.write_text(kernel_script(launch_for(tmp_path, proj), build_bundle(proj)))
    env = {**os.environ, "KAGGLE_KERNEL_RUN_TYPE": "Batch"}  # what Kaggle sets

    first = run_kernel(script, env)
    assert first.returncode == 75, first.stdout + first.stderr
    handoff = marker(tmp_path)
    assert handoff["reason"] == "budget_reached"
    assert handoff["platform"] == "kaggle"
    stopped_at = handoff["step"]
    assert 0 < stopped_at < 60
    assert (tmp_path / "ckpts" / "demo" / "k2m_exit.json").exists()  # also in storage
    assert "[k2m] running train.py" in first.stdout

    # The next run gets the default budget, so it finishes however fast this machine is
    # (on a fast Mac, the tiny budget also stopped the second run before step 60).
    (proj / "k2m.yaml").write_text((proj / "k2m.yaml").read_text().replace(budget, ""))
    script.write_text(kernel_script(launch_for(tmp_path, proj), build_bundle(proj)))
    # Kaggle gives each new kernel version an empty working folder.
    (tmp_path / "kaggle" / "working" / "k2m_exit.json").unlink()
    second = run_kernel(script, env)
    assert second.returncode == 0, second.stdout + second.stderr
    assert marker(tmp_path)["reason"] == "finished"
    assert marker(tmp_path)["step"] == 60
    steps = [line for line in second.stdout.splitlines() if line.startswith("{'step'")]
    assert steps[0].startswith(f"{{'step': {stopped_at + 1},")  # continued, not restarted
