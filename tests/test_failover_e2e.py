"""``k2m run`` end to end on one machine, with the real code of both platforms.

The controller, both runners, the generated Kaggle kernel script and the Modal
function are the real ones, and training runs in real subprocesses. Only the two
services are stand-ins: "Kaggle" runs the pushed kernel script, "Modal" calls the
spawned function, and a folder plays the Modal Volume.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from k2m.config.loader import load_config
from k2m.controller.machine import Controller
from k2m.controller.state import Phase, RunState
from k2m.kaggle import runner as kaggle_runner
from k2m.kaggle.cli import CliResult
from k2m.kaggle.metadata import CODE_FILE
from k2m.kaggle.package import build_launch
from k2m.kaggle.runner import KaggleRunner
from k2m.modal_runner import remote
from k2m.modal_runner.runner import ModalRunner
from k2m.runtime.marker import read_marker
from k2m.storage.local import LocalStorage
from tests.fake_modal_sdk import FakeModal
from tests.kaggle_fakes import FakeKaggle

STEPS = 60
TRAIN = f"""
import os, time, torch
from k2m.session import Session

torch.manual_seed(0)
model = torch.nn.Linear(2, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
with Session.from_config() as session:
    step = session.resume_or_start(model=model, optimizer=opt).step
    while step < {STEPS}:
        loss = model(torch.ones(1, 2)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        with open(os.environ["STEP_LOG"], "a") as log:
            log.write(f"{{session.platform}} {{step}}\\n")
        time.sleep(0.02)
        session.step(step)
    session.finish(step=step)
"""
# Training code imports `modal` only to commit the mounted Volume.
MODAL_STUB = """
class Volume:
    @staticmethod
    def from_name(name): return Volume()
    def commit(self): pass
"""


class Services:
    """Kaggle and Modal, played by this machine."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Create the project, the "Volume", and the environment both platforms see."""
        self.root = tmp_path
        self.volume = tmp_path / "volume"
        self.volume.mkdir()
        self.step_log = tmp_path / "steps.txt"
        self.kaggle_starts = True
        self.kernel: Path | None = None
        self.kernel_code: int | None = None
        self.now = 1_000_000.0

        project = tmp_path / "project"
        project.mkdir()
        (project / "train.py").write_text(TRAIN)
        self.config = project / "k2m.yaml"
        self.config.write_text(
            "run_name: demo\nscript: train.py\nstorage:\n  volume: vol\n"
            "checkpoint:\n  every_steps: 25\n  safety_margin_seconds: 0\n"
            "kaggle:\n  username: me\n  accelerator: none\n  time_budget_hours: 0.0002\n"
            "modal:\n  gpu: none\n"
        )
        secrets = tmp_path / "kaggle" / "input" / "k2m-secrets" / "k2m_secrets.json"
        secrets.parent.mkdir(parents=True)
        secrets.write_text('{"MODAL_TOKEN_ID": "ak-x"}')
        stub = tmp_path / "stub"
        stub.mkdir()
        (stub / "modal.py").write_text(MODAL_STUB)
        monkeypatch.setenv("PYTHONPATH", str(stub))
        monkeypatch.setenv("STEP_LOG", str(self.step_log))
        monkeypatch.setenv("KAGGLE_API_TOKEN", "t")
        # No pip installs, and a temporary folder for /kaggle.
        monkeypatch.setattr("k2m.kaggle.package._BASE_PACKAGES", [])
        monkeypatch.setitem(__import__("k2m.kaggle.package", fromlist=["x"])._BACKEND_PACKAGES,
                            "modal_volume", [])  # fmt: skip
        monkeypatch.setattr(
            kaggle_runner,
            "build_launch",
            lambda *a, **k: {
                **build_launch(*a, **k),
                "kaggle_root": str(tmp_path / "kaggle"),
                "project_dir": str(tmp_path / "on-kaggle"),
            },
        )

    # ------------------------------------------------------------- Kaggle
    def run_kernel(self) -> int:
        """What Kaggle does when a kernel's turn comes."""
        assert self.kernel is not None
        shutil.rmtree(self.root / "kaggle" / "working", ignore_errors=True)
        env = {
            **os.environ,
            "KAGGLE_KERNEL_RUN_TYPE": "Batch",
            "K2M_MODAL_VOLUME_MOUNT": str(self.volume),
        }
        done = subprocess.run(
            [sys.executable, str(self.kernel)], env=env, capture_output=True, text=True, timeout=300
        )
        assert "setup failed" not in done.stdout, done.stdout + done.stderr
        return done.returncode

    def push(self, args: tuple[str, ...]) -> CliResult:
        """Accept a kernel, and run it unless the queue is stuck."""
        self.kernel = self.root / "pushed.py"
        shutil.copy(Path(args[args.index("-p") + 1]) / CODE_FILE, self.kernel)
        if self.kaggle_starts:
            self.kernel_code = self.run_kernel()
        return CliResult(args, 0, "Kernel version 1 successfully pushed.")

    def status(self, args: tuple[str, ...]) -> CliResult:
        """Kaggle's view of the kernel: any non-zero exit code is an error."""
        self.now += 600
        code = self.kernel_code
        word = "QUEUED" if code is None else "COMPLETE" if code == 0 else "ERROR"
        return CliResult(args, 0, f'me/k2m-demo has status "KernelWorkerStatus.{word}"')

    def output(self, args: tuple[str, ...]) -> CliResult:
        """Hand over what the kernel left in /kaggle/working."""
        shutil.copytree(
            self.root / "kaggle" / "working", args[args.index("-p") + 1], dirs_exist_ok=True
        )
        return CliResult(args, 0, "ok")

    # -------------------------------------------------------------- k2m
    def controller(self) -> Controller:
        """The real controller and runners, connected to the stand-ins."""
        kaggle = (
            FakeKaggle()
            .on("datasets", "list", output="ref,title")
            .on("datasets", "status", output="ready")
            .on_call("kernels", "push", answer=self.push)
            .on_call("kernels", "status", answer=self.status)
            .on_call("kernels", "output", answer=self.output)
        )
        sdk = FakeModal()
        find = sdk.Function.from_name

        def from_name(app: str, name: str) -> Any:
            function = find(app, name)
            spawn = function.spawn

            def spawn_and_run(launch: dict[str, Any], bundle: str) -> Any:
                call = spawn(launch, bundle)
                here = {"ckpt_mount": str(self.volume), "project_dir": str(self.root / "on-modal")}
                sdk.results = [remote.train({**launch, **here}, bundle)]
                return call

            function.spawn = spawn_and_run
            return function

        sdk.Function.from_name = from_name
        config = load_config(self.config)
        storage = LocalStorage(self.volume)
        options: dict[str, Any] = {"poll": 0, "sleep": lambda s: None}
        return Controller(
            config,
            self.config,
            kaggle=KaggleRunner(
                config, self.config, cli=kaggle.cli(), storage=storage, clock=self.clock, **options
            ),
            make_modal=lambda: ModalRunner(
                config, self.config, sdk=sdk, storage=storage, environ={}, **options
            ),
            clock=self.clock,
            sleep=lambda s: None,
        )

    def clock(self) -> float:
        """Real time, until Kaggle's queue is stuck; then ten minutes per check."""
        import time

        return time.time() if self.kaggle_starts else time.time() + self.now - 1_000_000.0

    def steps(self) -> list[tuple[str, int]]:
        """Every training step taken, as ``(platform, step)``."""
        lines = [line.split() for line in self.step_log.read_text().splitlines()]
        return [(platform, int(step)) for platform, step in lines]


def files(folder: Path) -> dict[str, bytes]:
    """Every file under a folder."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def check_finished(services: Services, final: RunState) -> None:
    """The run is complete and every step was trained exactly once, in order."""
    assert final.phase is Phase.COMPLETE, final
    assert [step for _, step in services.steps()] == list(range(1, STEPS + 1))
    marker = read_marker(LocalStorage(services.volume), "demo")
    assert marker is not None and marker.finished and marker.step == STEPS


def test_kaggle_runs_out_of_time_and_modal_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    services = Services(tmp_path, monkeypatch)
    final = services.controller().run()
    check_finished(services, final)
    assert [a.platform for a in final.attempts] == ["kaggle", "modal"]
    used = [platform for platform, _ in services.steps()]
    switch = used.index("modal")
    assert 0 < switch < STEPS
    assert set(used[:switch]) == {"kaggle"} and set(used[switch:]) == {"modal"}
    assert final.attempts[0].resume_step == switch


def test_kernel_that_leaves_the_queue_late_does_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    services = Services(tmp_path, monkeypatch)
    services.kaggle_starts = False
    final = services.controller().run()
    check_finished(services, final)
    assert "queue" in final.attempts[0].message

    before = files(services.volume)
    assert services.run_kernel() == 77  # Kaggle finally starts it
    assert files(services.volume) == before
    check_finished(services, final)
