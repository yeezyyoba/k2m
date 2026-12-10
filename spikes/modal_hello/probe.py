"""Spike: what does the Modal side of a handoff look like?

Answers, for the Modal function that resumes training after Kaggle:

* How long from calling the function to code running (cold start), and on a
  second call straight after (warm start)?
* How fast can it read the checkpoint Kaggle wrote to the Volume (spike 4's
  ``/spike/blob.bin``), and write and commit a new one?
* What GPU and environment does it see?
* What does the caller see when the function exits with code 75?

Run from the repository root (venv active, ``modal setup`` done)::

    modal run spikes/modal_hello/probe.py            # CPU only
    modal run spikes/modal_hello/probe.py --gpu      # on a T4 GPU

Results are printed and saved to ``spikes/modal_hello/out/report_<cpu|gpu>.json``.
Cost: a few cents at most (seconds of CPU or T4 time). GPU runs need a payment
method on the Modal account; CPU runs do not.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("k2m-spike")
volume = modal.Volume.from_name("k2m-spike", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12")

VOL = Path("/vol")
FROM_KAGGLE = VOL / "spike" / "blob.bin"  # written by the Kaggle spike (spike 4)
FROM_MODAL = VOL / "spike" / "from_modal.bin"
SIZE_MB = 64


def _probe(sent_at: float) -> dict[str, Any]:
    """Measure start-up, Volume read and write, and describe the environment."""
    started = time.time()
    report: dict[str, Any] = {
        "started_unix": started,
        "startup_seconds": round(started - sent_at, 2),
        "python": sys.version.split()[0],
        "env_names_modal": sorted(k for k in os.environ if k.startswith("MODAL")),
        "nvidia_smi": subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if shutil.which("nvidia-smi")
        else "no GPU",
        "cpu_count": os.cpu_count(),
    }

    if FROM_KAGGLE.exists():
        start = time.monotonic()
        digest = hashlib.sha256(FROM_KAGGLE.read_bytes()).hexdigest()
        seconds = time.monotonic() - start
        report["read_from_kaggle"] = {
            "seconds": round(seconds, 2),
            "mb_per_s": round(SIZE_MB / seconds, 1),
            "sha256_prefix": digest[:16],
        }
    else:
        report["read_from_kaggle"] = "not found: run the Kaggle spike (spike 4) first"

    data = os.urandom(SIZE_MB * 1024 * 1024)
    start = time.monotonic()
    FROM_MODAL.write_bytes(data)
    write_s = time.monotonic() - start
    start = time.monotonic()
    volume.commit()  # make the write visible to other containers and to Kaggle
    commit_s = time.monotonic() - start
    report["write_and_commit"] = {
        "write_seconds": round(write_s, 2),
        "commit_seconds": round(commit_s, 2),
        "mb_per_s_including_commit": round(SIZE_MB / (write_s + commit_s), 1),
    }
    return report


# Defined without a GPU. Modal checks every function in the app before running
# anything, and accounts without a payment method cannot define GPU functions at
# all, so the GPU is chosen at call time with `with_options` instead. k2m does the
# same: the GPU comes from k2m.yaml, not from the code.
@app.function(image=image, volumes={str(VOL): volume}, timeout=600)
def probe(sent_at: float) -> dict[str, Any]:
    """Run the probe; the caller picks CPU or GPU."""
    return _probe(sent_at)


@app.function(image=image, timeout=60)
def exit_75() -> None:
    """Exit with k2m's "time budget reached" code, to see what the caller receives."""
    print("exiting with 75", flush=True)
    sys.exit(75)


@app.local_entrypoint()
def main(gpu: bool = False) -> None:
    """Call the probe twice (cold, then warm) and the exit-75 function once."""
    target = probe.with_options(gpu="T4") if gpu else probe
    runs = []
    for label in ("cold", "warm"):
        sent = time.time()
        result = target.remote(sent)
        result["call"] = label
        result["round_trip_seconds"] = round(time.time() - sent, 2)
        runs.append(result)
        print(json.dumps(result, indent=2))

    try:
        exit_75.remote()
        exit_result = "returned normally"
    except BaseException as exc:  # SystemExit may come back as itself or wrapped
        exit_result = f"{type(exc).__module__}.{type(exc).__name__}: {exc}"
    print("exit_75 ->", exit_result)

    out = Path(__file__).resolve().parent / "out"
    out.mkdir(exist_ok=True)
    report = {"gpu": gpu, "runs": runs, "exit_75": exit_result}
    path = out / f"report_{'gpu' if gpu else 'cpu'}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {path}")
