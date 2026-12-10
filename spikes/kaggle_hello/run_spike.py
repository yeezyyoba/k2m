"""Spike driver: push a Kaggle kernel, watch it run, download its output.

Answers: can k2m run code on Kaggle entirely from the terminal, and what does
``kaggle kernels status`` report along the way?

Usage (from the repository root, venv active)::

    python spikes/kaggle_hello/run_spike.py --username YOUR_KAGGLE_USERNAME
    python spikes/kaggle_hello/run_spike.py --username YOUR_KAGGLE_USERNAME --fail
    python spikes/kaggle_hello/run_spike.py --username YOUR_KAGGLE_USERNAME --exit75
    python spikes/kaggle_hello/run_spike.py --username YOUR_KAGGLE_USERNAME --modal
    python spikes/kaggle_hello/run_spike.py --username USER --modal --secrets-dataset

It creates (or updates) a private kernel named ``k2m-spike-hello`` in your
Kaggle account. With ``--fail`` it pushes ``kernel_fail.py`` instead, as a
separate kernel named ``k2m-spike-fail``, and writes to ``out-fail/``.
``--exit75`` does the same with ``kernel_exit75.py`` (``k2m-spike-exit75``,
``out-exit75/``), and ``--modal`` with ``kernel_modal.py`` (``k2m-spike-modal``,
``out-modal/``).

Results land in ``spikes/kaggle_hello/out/``:

* ``report.json``: what the kernel saw (from ``kernel.py``).
* ``timeline.json``: every distinct status, with seconds since the push.
* ``*.log``: the kernel's log, as downloaded by the Kaggle CLI.

Copy the findings into ``docs/spikes.md``. ``out/`` is git-ignored.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Kaggle derives the slug from the title, so each pair must stay in step.
KERNELS = {
    "hello": ("k2m-spike-hello", "k2m spike hello", "kernel.py"),
    "fail": ("k2m-spike-fail", "k2m spike fail", "kernel_fail.py"),
    "exit75": ("k2m-spike-exit75", "k2m spike exit75", "kernel_exit75.py"),
    "modal": ("k2m-spike-modal", "k2m spike modal", "kernel_modal.py"),
}

# Status strings seen in the wild look like: has status "KernelWorkerStatus.RUNNING".
# Parsing is deliberately loose because recording the raw text is the point.
STATUS_RE = re.compile(r"status\s+\"?(?:KernelWorkerStatus\.)?([A-Za-z_]+)\"?")
TERMINAL = {"complete", "error", "cancel_acknowledged", "cancelacknowledged"}


def kaggle(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the Kaggle CLI and return the finished process (never raises on failure)."""
    return subprocess.run(["kaggle", *args], capture_output=True, text=True, check=False)


def build_kernel_dir(
    username: str, kind: str, gpu: bool, internet: bool, datasets: list[str]
) -> Path:
    """Write the kernel's code and kernel-metadata.json into a fresh temporary folder."""
    slug, title, code_file = KERNELS[kind]
    folder = Path(tempfile.mkdtemp(prefix="k2m-spike-"))
    shutil.copy(HERE / code_file, folder / code_file)
    metadata = {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": internet,
        "dataset_sources": datasets,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return folder


SPINNER = "|/-\\"


def clear_line(live: bool) -> None:
    """Erase the live status line so a normal line can be printed in its place."""
    if live:
        print("\r" + " " * 79 + "\r", end="", flush=True)


def wait_with_live_line(status: str, started: float, seconds: float, live: bool) -> None:
    """Sleep until the next status check, redrawing a one-line progress display.

    Without it, the terminal is silent between checks and looks frozen. The line
    shows a spinner, the current status, total elapsed time and a countdown.

    Args:
        status: The last status seen, shown on the line.
        started: ``time.monotonic()`` value at push time, for the elapsed clock.
        seconds: How long to wait before returning.
        live: Redraw the line only when writing to a terminal.
    """
    end = time.monotonic() + seconds
    tick = 0
    while (left := end - time.monotonic()) > 0:
        if live:
            elapsed = time.monotonic() - started
            line = (
                f"{SPINNER[tick % len(SPINNER)]} {status} · {elapsed:5.0f}s elapsed · "
                f"next check in {left:4.0f}s"
            )
            print(f"\r{line:<79}", end="", flush=True)
        tick += 1
        time.sleep(min(1.0, left))


def parse_status(text: str) -> str:
    """Pull the status word out of ``kaggle kernels status`` output, lower-cased."""
    match = STATUS_RE.search(text)
    return match.group(1).lower() if match else "unparsed"


def main() -> int:
    """Push, poll until finished, download output, and write the timeline."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--username", required=True, help="your Kaggle username")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fail", action="store_true", help="push the kernel that crashes")
    mode.add_argument(
        "--exit75", action="store_true", help="push the kernel that exits with code 75"
    )
    mode.add_argument(
        "--modal", action="store_true", help="push the kernel that writes to a Modal Volume"
    )
    parser.add_argument(
        "--secrets-dataset",
        action="store_true",
        help="attach the private <username>/k2m-secrets dataset",
    )
    parser.add_argument("--no-gpu", action="store_true", help="run on CPU only")
    parser.add_argument("--no-internet", action="store_true", help="disable internet")
    parser.add_argument("--poll", type=float, default=15.0, help="seconds between checks")
    parser.add_argument("--max-minutes", type=float, default=30.0, help="give up after this")
    args = parser.parse_args()

    kind = next((k for k in ("fail", "exit75", "modal") if getattr(args, k)), "hello")
    kernel_id = f"{args.username}/{KERNELS[kind][0]}"
    out = HERE / ("out" if kind == "hello" else f"out-{kind}")
    out.mkdir(exist_ok=True)

    datasets = [f"{args.username}/k2m-secrets"] if args.secrets_dataset else []
    folder = build_kernel_dir(
        args.username, kind, gpu=not args.no_gpu, internet=not args.no_internet, datasets=datasets
    )
    print(f"Pushing {kernel_id} from {folder} ...")
    pushed_at = time.monotonic()
    push = kaggle("kernels", "push", "-p", str(folder))
    print(push.stdout.strip() or push.stderr.strip())
    if push.returncode != 0:
        print("Push failed; see message above.", file=sys.stderr)
        return 1

    timeline: list[dict[str, object]] = []
    last_raw = None
    status = "pushed"
    live = sys.stdout.isatty()  # redraw one line in a terminal; plain lines when piped
    deadline = pushed_at + args.max_minutes * 60
    while time.monotonic() < deadline:
        result = kaggle("kernels", "status", kernel_id)
        raw = (result.stdout + result.stderr).strip()
        elapsed = round(time.monotonic() - pushed_at, 1)
        if raw != last_raw:  # record only changes, to keep the timeline short
            status = parse_status(raw)
            timeline.append({"seconds": elapsed, "status": status, "raw": raw})
            clear_line(live)
            print(f"[{elapsed:7.1f}s] {status:<20} {raw}")
            last_raw = raw
            if status in TERMINAL:
                break
        wait_with_live_line(status, pushed_at, args.poll, live)
    else:
        clear_line(live)
        print(f"Gave up after {args.max_minutes} minutes.", file=sys.stderr)

    (out / "timeline.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    print("Downloading output ...")
    got = kaggle("kernels", "output", kernel_id, "-p", str(out), "-o")
    print(got.stdout.strip() or got.stderr.strip())
    print(f"\nDone. Results are in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
