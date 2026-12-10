"""Spike kernel: prints a numbered, timestamped tick every second for 40 seconds.

Used by ``run_spike.py --ticker`` in two experiments:

* with ``--follow-logs``: how quickly do lines reach ``kaggle kernels logs -f``?
* with ``--kaggle-timeout``: what happens when Kaggle's own run-time limit stops
  the kernel part way through? A ``ticks.txt`` file is updated on every tick to
  see whether output written before the stop is kept.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

TICKS = 40


def main() -> None:
    """Print one JSON line per second and keep a running count in ticks.txt."""
    out = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    for tick in range(TICKS):
        print(json.dumps({"tick": tick, "t": time.time()}), flush=True)
        (out / "ticks.txt").write_text(f"{tick}\n", encoding="utf-8")
        time.sleep(1)
    print(json.dumps({"tick": "done", "t": time.time()}), flush=True)


if __name__ == "__main__":
    main()
