"""The code that runs on Kaggle, before and around the user's training script.

:mod:`k2m.kaggle.package` copies this module's source into the kernel script
it pushes, followed by the run's settings (``LAUNCH``) and the packed project
(``BUNDLE``). On Kaggle, :func:`main` then:

1. unpacks the project and k2m's own source to a scratch folder outside
   ``/kaggle/working`` (whose contents Kaggle keeps and k2m downloads);
2. loads the storage token from the private ``k2m-secrets`` dataset into the
   environment (ADR-0003), searching ``/kaggle/input`` because the mount path
   is not guaranteed (spike 4);
3. finds the attached data dataset and puts its folder in ``K2M_DATA_DIR``;
4. installs what the storage backend and ``requirements`` need;
5. runs the training script with k2m on ``PYTHONPATH`` and returns its exit code;
6. writes ``/kaggle/working/k2m_exit.json`` if the script did not write one, so the
   controller always learns how the run ended (ADR-0002). A failure in steps 1-4
   is recorded as exit code 2, a k2m problem, not the user's.

This module uses **only the standard library**: it runs before k2m and its
dependencies are installed. It never prints secret values, only their names.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

MARKER_NAME = "k2m_exit.json"
SECRETS_FILE = "k2m_secrets.json"
#: Folder inside the bundle that holds k2m's own source.
K2M_SOURCE_DIR = "_k2m_src"
#: Exit codes the k2m runtime uses, and the marker reason for each (k2m.exitcodes).
REASONS = {
    0: "finished",
    1: "error",
    2: "k2m_error",
    75: "budget_reached",
    76: "interrupted",
    77: "superseded",
}
K2M_SETUP_FAILED = 2


class SetupError(Exception):
    """Something k2m does before the training script failed."""


def log(message: str) -> None:
    """Print a k2m line to the kernel log, where ``k2m logs`` will show it."""
    print(f"[k2m] {message}", flush=True)


def find_path(root: Path, name: str, *, want_dir: bool, max_depth: int = 5) -> Path | None:
    """Find the shallowest file or folder called ``name`` under ``root``.

    Args:
        root: Where to search, usually ``/kaggle/input``.
        name: Exact file or folder name.
        want_dir: Look for a folder (``True``) or a file (``False``).
        max_depth: How many folder levels to go down.

    Returns:
        The path, or ``None`` if there is none.
    """
    level = [root]
    for _ in range(max_depth + 1):
        next_level: list[Path] = []
        for folder in level:
            try:
                children = sorted(folder.iterdir())
            except OSError:
                continue
            for child in children:
                if child.name == name and child.is_dir() == want_dir:
                    return child
                if child.is_dir():
                    next_level.append(child)
        level = next_level
    return None


def extract_bundle(encoded: str, destination: Path) -> None:
    """Unpack the base64 ``tar.gz`` made by :func:`k2m.kaggle.package.build_bundle`.

    Raises:
        SetupError: If the bundle is damaged.
    """
    try:
        data = base64.b64decode(encoded)
        destination.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            if hasattr(tarfile, "data_filter"):
                # Refuse absolute paths, "..", links outside the folder, devices.
                archive.extractall(destination, filter="data")
            else:  # pragma: no cover - Python before 3.10.12 / 3.11.4
                archive.extractall(destination)
    except (ValueError, tarfile.TarError, OSError) as exc:
        raise SetupError(f"the packed project could not be unpacked: {exc}") from exc


def load_secrets(input_root: Path, *, required: bool) -> list[str]:
    """Put the values from ``k2m_secrets.json`` into ``os.environ``.

    Args:
        input_root: ``/kaggle/input``.
        required: Raise if the file is missing (the storage backend needs a token).

    Returns:
        The names of the variables set (never their values).

    Raises:
        SetupError: If the file is required but missing, or unreadable.
    """
    path = find_path(input_root, SECRETS_FILE, want_dir=False)
    if path is None:
        if required:
            raise SetupError(
                f"{SECRETS_FILE} was not found under {input_root}; the k2m-secrets dataset "
                "is not attached or is empty (run `k2m kaggle secrets`)"
            )
        return []
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SetupError(f"{path} could not be read: {exc}") from exc
    if not isinstance(values, dict):
        raise SetupError(f"{path} must hold a JSON object of NAME: value pairs")
    names = []
    for name, value in values.items():
        if isinstance(name, str) and isinstance(value, str) and value:
            os.environ[name] = value
            names.append(name)
    return sorted(names)


def pip_install(packages: list[str], requirements: Path | None) -> None:
    """Install ``packages`` and the user's requirements file with pip.

    Raises:
        SetupError: If pip fails; the message ends with pip's last lines.
    """
    command = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    command += packages
    if requirements is not None:
        command += ["-r", str(requirements)]
    started = time.monotonic()
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-15:])
        raise SetupError(f"pip install failed (exit code {done.returncode}):\n{tail}")
    log(f"installed packages in {time.monotonic() - started:.1f} s")


def write_marker_if_missing(working: Path, exit_code: int, message: str) -> bool:
    """Write ``k2m_exit.json`` to ``working`` unless the script already wrote one.

    The format matches :class:`k2m.runtime.marker.RunMarker`. ``step`` is left
    empty: only the training script knows which checkpoint exists.

    Returns:
        Whether a marker was written.
    """
    path = working / MARKER_NAME
    if path.exists():
        return False
    marker = {
        "schema_version": 1,
        "exit_code": exit_code,
        "reason": REASONS.get(exit_code, "error"),
        "step": None,
        "platform": "kaggle",
        "finished_unix": time.time(),
        "message": message,
    }
    try:
        working.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(marker, sort_keys=True), encoding="utf-8")
    except OSError as exc:
        log(f"could not write {path}: {exc}")
        return False
    return True


def main(launch: dict[str, Any], bundle: str) -> int:
    """Set up, run the training script, and return its exit code.

    Args:
        launch: Settings from :func:`k2m.kaggle.package.build_launch`.
        bundle: The packed project, base64.

    Returns:
        The training script's exit code, or 2 if k2m's setup failed.
    """
    root = Path(launch.get("kaggle_root", "/kaggle"))
    working, input_root = root / "working", root / "input"
    project = Path(launch.get("project_dir", "/tmp/k2m-project"))
    log(f"run {launch['run_name']}: setting up")
    try:
        extract_bundle(bundle, project)
        names = load_secrets(input_root, required=bool(launch.get("needs_secrets")))
        if names:
            log(f"loaded secrets: {', '.join(names)}")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(project / K2M_SOURCE_DIR), env.get("PYTHONPATH", "")) if part
        )
        env["K2M_CONFIG"] = str(project / launch["config"])
        env["K2M_KAGGLE_WORKING"] = str(working)  # where the Session copies its marker
        if launch.get("attempt_id"):
            env["K2M_ATTEMPT_ID"] = launch["attempt_id"]
        data = launch.get("data_dataset")
        if data:
            folder = find_path(input_root, data.split("/")[-1], want_dir=True)
            if folder is None:
                raise SetupError(f"the data dataset {data} is not attached under {input_root}")
            env["K2M_DATA_DIR"] = str(folder)
            log(f"data is in {folder}")
        packages = list(launch.get("packages", []))
        requirements = launch.get("requirements")
        if packages or requirements:
            pip_install(packages, project / requirements if requirements else None)
    except SetupError as exc:
        log(f"setup failed: {exc}")
        write_marker_if_missing(working, K2M_SETUP_FAILED, f"k2m setup failed: {exc}")
        return K2M_SETUP_FAILED

    script = project / launch["script"]
    log(f"running {launch['script']}")
    command = [sys.executable, "-u", str(script), *launch.get("args", [])]
    returncode = subprocess.run(command, cwd=project, env=env, check=False).returncode
    if returncode < 0:  # killed by a signal: report it the way a shell would
        returncode = 128 - returncode
    log(f"{launch['script']} exited with code {returncode}")
    write_marker_if_missing(
        working, returncode, "the script wrote no marker; recorded from its exit code"
    )
    return returncode
