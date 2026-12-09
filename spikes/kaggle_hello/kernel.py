"""Spike kernel: runs on Kaggle and reports what its environment looks like.

Pushed to Kaggle by ``run_spike.py``. It never prints secret values: for
environment variables it records names, and values only for a short list of
variables known to be harmless.

The report is written to ``/kaggle/working/report.json``, which Kaggle keeps as
the notebook's output so ``kaggle kernels output`` can download it.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Environment variables whose values are safe to record. Everything else is
# recorded by name only, in case a platform injects tokens.
SAFE_VALUES = {
    "KAGGLE_KERNEL_RUN_TYPE",
    "KAGGLE_URL_BASE",
    "KAGGLE_DATA_PROXY_PROJECT",
    "KAGGLE_KERNEL_INTEGRATIONS",
    "KAGGLE_CONTAINER_NAME",
    "KAGGLE_DOCKER_IMAGE",
    "KAGGLE_GCP_ZONE",
    "CUDA_VERSION",
    "HOSTNAME",
}


def run(cmd: list[str]) -> str:
    """Run a command and return its output, or the error if it fails."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"<failed: {exc}>"
    return (result.stdout + result.stderr).strip()


def internet_check(url: str = "https://pypi.org/simple/six/") -> str:
    """Report whether the kernel can reach the internet, and how fast."""
    start = time.monotonic()
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            status = response.status
    except OSError as exc:
        return f"no internet: {exc}"
    return f"ok (HTTP {status}, {time.monotonic() - start:.2f}s)"


def main() -> None:
    """Collect the environment report and save it as the kernel's output."""
    started = time.time()
    env_names = sorted(os.environ)
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
        "kaggle_dir": sorted(p.name for p in Path("/kaggle").iterdir())
        if Path("/kaggle").exists()
        else None,
        "kaggle_input": sorted(p.name for p in Path("/kaggle/input").iterdir())
        if Path("/kaggle/input").exists()
        else None,
        "env_names": env_names,
        "env_safe_values": {k: os.environ[k] for k in env_names if k in SAFE_VALUES},
        "nvidia_smi": run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
        )
        if shutil.which("nvidia-smi")
        else "nvidia-smi not found (no GPU)",
        "internet": internet_check(),
        "disk_working": shutil.disk_usage("/kaggle/working")._asdict()
        if Path("/kaggle/working").exists()
        else None,
        "pip_modal": run([sys.executable, "-m", "pip", "show", "modal"]).splitlines()[:2],
        "started_unix": started,
    }
    out = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
