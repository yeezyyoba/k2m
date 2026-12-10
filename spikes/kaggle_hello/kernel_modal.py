"""Spike kernel: can code on Kaggle write to and read from a Modal Volume?

Used by ``run_spike.py --modal``. It never prints or saves token values, only
whether each one was found.

Token sources tried, in order:

1. Kaggle Secrets (``MODAL_TOKEN_ID`` and ``MODAL_TOKEN_SECRET``), attached to
   the notebook on the Kaggle website.
2. Environment variables with the same names.
3. A ``k2m_secrets.json`` file from an attached private dataset (found by
   searching ``/kaggle/input``), the workaround tested after spike 4 showed
   that Kaggle Secrets do not reach CLI-pushed kernels.

Results go to ``/kaggle/working/report_modal.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

VOLUME_NAME = "k2m-spike"
REMOTE_PATH = "/spike/blob.bin"
SIZE_MB = 64
TOKEN_NAMES = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
SECRETS_FILE = "k2m_secrets.json"


def timed_pip_install(package: str) -> dict[str, Any]:
    """Install a package with pip and report how long it took."""
    start = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", package],
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "package": package,
        "ok": result.returncode == 0,
        "seconds": round(time.monotonic() - start, 1),
        "stderr_tail": result.stderr.strip().splitlines()[-3:],
    }


def find_tokens() -> tuple[dict[str, str], dict[str, str]]:
    """Look for the Modal token in Kaggle Secrets, then in the environment.

    Returns:
        The token values found (kept in memory only) and a report of where each
        name was looked for and what happened, with no values in it.
    """
    found: dict[str, str] = {}
    report: dict[str, str] = {}
    try:
        from kaggle_secrets import UserSecretsClient  # only exists on Kaggle

        client = UserSecretsClient()
        for name in TOKEN_NAMES:
            try:
                found[name] = client.get_secret(name)
                report[f"secrets:{name}"] = "found"
            except Exception as exc:  # the client raises plain Exceptions
                report[f"secrets:{name}"] = f"not available: {type(exc).__name__}: {exc}"
    except ImportError:
        report["secrets"] = "kaggle_secrets not importable (not on Kaggle?)"

    for name in TOKEN_NAMES:
        if name not in found and os.environ.get(name):
            found[name] = os.environ[name]
            report[f"env:{name}"] = "found"

    # Dataset mount paths have changed over time, so search rather than guess.
    matches = (
        sorted(Path("/kaggle/input").rglob(SECRETS_FILE)) if Path("/kaggle/input").exists() else []
    )
    report["dataset_file"] = str(matches[0]) if matches else "not found under /kaggle/input"
    if matches:
        data = json.loads(matches[0].read_text(encoding="utf-8"))
        for name in TOKEN_NAMES:
            if name not in found and data.get(name):
                found[name] = data[name]
                report[f"dataset:{name}"] = "found"
    return found, report


def volume_round_trip(tokens: dict[str, str]) -> dict[str, Any]:
    """Upload a random file to the Modal Volume, read it back and compare."""
    os.environ.update(tokens)  # the Modal client reads its token from these variables
    import modal

    blob = Path("/tmp/k2m_blob.bin")
    data = os.urandom(SIZE_MB * 1024 * 1024)
    blob.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()

    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    start = time.monotonic()
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(blob), REMOTE_PATH)
    upload_s = time.monotonic() - start

    start = time.monotonic()
    digest = hashlib.sha256()
    size = 0
    for chunk in volume.read_file(REMOTE_PATH):
        digest.update(chunk)
        size += len(chunk)
    download_s = time.monotonic() - start

    return {
        "volume": VOLUME_NAME,
        "size_mb": SIZE_MB,
        "upload_seconds": round(upload_s, 2),
        "upload_mb_per_s": round(SIZE_MB / upload_s, 1),
        "download_seconds": round(download_s, 2),
        "download_mb_per_s": round(SIZE_MB / download_s, 1),
        "bytes_read_back": size,
        "sha256_matches": digest.hexdigest() == expected,
        "listing": [entry.path for entry in volume.listdir("/spike")],
    }


def main() -> None:
    """Run every step, recording failures instead of stopping at the first one."""
    report: dict[str, Any] = {"started_unix": time.time()}
    report["pip_modal"] = timed_pip_install("modal")
    tokens, report["token_search"] = find_tokens()
    report["token_found"] = all(name in tokens for name in TOKEN_NAMES)

    if report["pip_modal"]["ok"] and report["token_found"]:
        try:
            report["volume"] = volume_round_trip(tokens)
        except Exception as exc:  # record any failure: finding it is the point
            report["volume"] = {"error": f"{type(exc).__name__}: {exc}"}
    else:
        report["volume"] = "skipped: no Modal SDK or no token"

    out = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    (out / "report_modal.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
