"""Spike kernel: exits cleanly with code 75, k2m's "time budget reached" code.

Used by ``run_spike.py --exit75`` to see whether Kaggle reports a deliberate
non-zero exit differently from a crash. If both show up as ``ERROR``, k2m
needs another way (a marker file) to tell "hand off to Modal" apart from
"the user's code failed".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Must match k2m.exitcodes.ExitCode.BUDGET_REACHED. Copied rather than imported
# because k2m is not installed inside this spike kernel.
BUDGET_REACHED = 75


def main() -> None:
    """Write a marker file like the one k2m would write, then exit with 75."""
    out = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    marker = {"exit_code": BUDGET_REACHED, "reason": "budget_reached", "step": 1234}
    (out / "k2m_exit.json").write_text(json.dumps(marker), encoding="utf-8")
    print("time budget reached; exiting with 75", flush=True)
    sys.exit(BUDGET_REACHED)


if __name__ == "__main__":
    main()
