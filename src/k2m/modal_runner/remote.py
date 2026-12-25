"""The function that runs on Modal, around the user's training script.

Modal imports this module inside the container and calls :func:`train` with the
run's settings and the packed project (ADR-0007). It uses only the standard
library and :mod:`k2m.kaggle.entry`, which does too.

The training script runs as a **child process**, so its exit code is its own and
a crash in it cannot take this function down. This function:

* unpacks the project and sets the environment the ``Session`` reads: the config,
  the mounted checkpoint Volume, the data folder, and the time budget;
* turns the call's deadline into that time budget. The deadline counts from the
  launch, not from the start of this container, so it also holds when Modal
  preempts the container and starts the call again elsewhere (ADR-0008);
* passes a stop request on. When Modal preempts the container or the call is
  cancelled, it raises an exception here; the script then gets ``SIGTERM``, saves
  a checkpoint at the end of its step and exits;
* returns the exit code and how long the call took.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from k2m.kaggle.entry import K2M_SETUP_FAILED, K2M_SOURCE_DIR, SetupError, extract_bundle, log

#: Where the checkpoint Volume is mounted.
CKPT_MOUNT = "/k2m-ckpts"
#: Where the data Volume is mounted.
DATA_MOUNT = "/k2m-data"
#: Where the project is unpacked.
PROJECT_DIR = "/tmp/k2m-project"
#: Seconds the script gets to save after a stop request. Modal allows about 30.
STOP_GRACE = 25.0


def build_env(launch: dict[str, Any], project: Path, now: float) -> dict[str, str]:
    """The environment for the training script.

    Args:
        launch: Settings from :meth:`k2m.modal_runner.runner.ModalRunner.prepare`.
        project: Where the project was unpacked.
        now: The current time.

    Raises:
        SetupError: If the data folder is missing.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(project / K2M_SOURCE_DIR), env.get("PYTHONPATH", "")) if part
    )
    env["K2M_CONFIG"] = str(project / launch["config"])
    env["K2M_PLATFORM"] = "modal"
    # At least one second: the guard then stops after the first step and saves.
    env["K2M_TIME_BUDGET_SECONDS"] = f"{max(1.0, launch['deadline_unix'] - now):.1f}"
    if launch.get("attempt_id"):
        env["K2M_ATTEMPT_ID"] = launch["attempt_id"]
    if launch.get("ckpt_mount"):
        env["K2M_MODAL_VOLUME_MOUNT"] = launch["ckpt_mount"]
    if launch.get("data_dir"):
        if not Path(launch["data_dir"]).is_dir():
            raise SetupError(f"the training data is not at {launch['data_dir']}")
        env["K2M_DATA_DIR"] = launch["data_dir"]
    return env


def run_script(command: list[str], cwd: Path, env: dict[str, str], grace: float) -> int:
    """Run the training script and return its exit code, passing stop requests on.

    Args:
        command: The full command.
        cwd: Folder to run in.
        env: Its environment.
        grace: Seconds it gets to save after a stop request.

    Returns:
        The exit code, as a shell would report it (128 + N for signal N).
    """
    with subprocess.Popen(command, cwd=cwd, env=env) as process:
        try:
            code = process.wait()
        except BaseException as exc:  # KeyboardInterrupt (preempted), InputCancellation
            log(f"asked to stop ({type(exc).__name__}); saving a checkpoint")
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                log(f"the script did not stop within {grace:.0f} s; stopping it now")
                process.kill()
                process.wait()
            raise
    return code if code >= 0 else 128 - code


def train(launch: dict[str, Any], bundle: str) -> dict[str, Any]:
    """Set up and run the training script; this is the Modal function.

    Args:
        launch: Settings from :meth:`k2m.modal_runner.runner.ModalRunner.prepare`.
        bundle: The packed project, base64.

    Returns:
        ``exit_code``, ``message``, ``started_unix`` (by Modal's clock) and
        ``seconds`` since the launch.
    """
    started = time.time()
    project = Path(launch.get("project_dir", PROJECT_DIR))
    message = ""
    log(f"run {launch['run_name']}: setting up on Modal")
    try:
        shutil.rmtree(project, ignore_errors=True)
        extract_bundle(bundle, project)
        env = build_env(launch, project, started)
        log(f"running {launch['script']} for at most {float(env['K2M_TIME_BUDGET_SECONDS']):.0f} s")
        code = run_script(
            [sys.executable, "-u", str(project / launch["script"])],
            project,
            env,
            launch.get("stop_grace", STOP_GRACE),
        )
        log(f"{launch['script']} exited with code {code}")
    except SetupError as exc:
        log(f"setup failed: {exc}")
        code, message = K2M_SETUP_FAILED, f"k2m setup failed: {exc}"
    return {
        "exit_code": code,
        "message": message,
        "started_unix": started,
        "seconds": max(0.0, time.time() - launch["launched_unix"]),
    }
