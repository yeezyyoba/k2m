"""Spike kernel: writes some output, then crashes on purpose.

Used by ``run_spike.py --fail`` to see which status Kaggle reports for a
failed run, and whether files written before the crash can still be downloaded.
"""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    """Write a marker file and a log line, then raise."""
    out = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    (out / "before_crash.txt").write_text("written before the exception\n", encoding="utf-8")
    print("about to raise on purpose", flush=True)
    raise RuntimeError("k2m spike: deliberate failure")


if __name__ == "__main__":
    main()
