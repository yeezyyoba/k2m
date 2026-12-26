"""Download a finished kernel's output and read its log.

``kaggle kernels output`` downloads everything the run left in
``/kaggle/working`` (including the fallback ``k2m_exit.json``) and
``<slug>.log``: a JSON array of ``{"stream_name", "time", "data"}`` entries
(spike 1). After the script ends, Kaggle appends its own lines (``[NbConvertApp]``
messages and ``SyntaxWarning`` noise from its packages, spike 2); those are cut.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from k2m.kaggle.cli import KaggleCli, clean_output
from k2m.kaggle.entry import MARKER_NAME
from k2m.runtime.marker import RunMarker

logger = logging.getLogger(__name__)

#: Lines Kaggle adds that are never the user's.
_NOISE = ("[NbConvertApp]", "SyntaxWarning: invalid escape sequence")


def download_output(cli: KaggleCli, kernel_id: str, destination: Path) -> Path:
    """Download the kernel's output files and log into ``destination``.

    Returns:
        ``destination``.

    Raises:
        KaggleError: If the download fails.
    """
    destination.mkdir(parents=True, exist_ok=True)
    cli.check("kernels", "output", kernel_id, "-p", str(destination), timeout=1800, attempts=4)
    return destination


def read_log(folder: Path) -> list[str]:
    """The kernel's log lines, in order, without Kaggle's own trailing noise.

    Args:
        folder: Where :func:`download_output` put the files.

    Returns:
        Lines of output. Empty if there is no log.
    """
    logs = sorted(folder.glob("*.log"))
    if not logs:
        return []
    return log_lines(logs[0].read_text(encoding="utf-8", errors="replace"))


def log_lines(raw: str) -> list[str]:
    """Turn a saved log into the lines worth showing.

    Args:
        raw: Kaggle's JSON log, or plain text.
    """
    try:
        entries = json.loads(raw)
        text = "".join(str(e.get("data", "")) for e in entries if isinstance(e, dict))
    except (ValueError, TypeError):
        text = raw  # not Kaggle's JSON: keep the text as it is
    keep = LogFilter()
    return [line for line in text.splitlines() if keep(line)]


class LogFilter:
    """Decide line by line which log lines to show.

    Drops the Kaggle CLI's "outdated version" warning, Kaggle's own noise, and
    everything after k2m's ``[k2m] ... exited with code N`` line, which is
    Kaggle's post-run output (spike 2). Used for the saved log and the live
    stream alike.
    """

    def __init__(self) -> None:
        """Start before the end of the run."""
        self.ended = False

    def __call__(self, line: str) -> bool:
        """Whether to show ``line``."""
        if self.ended or (line.strip() and not clean_output(line)):
            return False
        if any(noise in line for noise in _NOISE):
            return False
        if line.startswith("[k2m] ") and " exited with " in line:
            self.ended = True
        return True


def read_output_marker(folder: Path) -> RunMarker | None:
    """The ``k2m_exit.json`` that came back with the output, or ``None``."""
    path = folder / MARKER_NAME
    if not path.is_file():
        return None
    try:
        return RunMarker.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        logger.warning("ignoring unreadable %s: %s", path, exc)
        return None


def repair_text(line: str) -> str:
    """Undo a wrong decoding of the live log.

    The Kaggle CLI reads the live log's UTF-8 as Latin-1, so every character outside
    ASCII arrives as two or three wrong ones. Text that was read correctly is not
    valid UTF-8 when turned back, so it is left alone.

    Example:
        >>> repair_text("ሰላም 100%".encode().decode("latin-1"))
        'ሰላም 100%'
        >>> repair_text("café"), repair_text("ሰላም")
        ('café', 'ሰላም')
    """
    try:
        return line.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return line


class LogFollower:
    """Stream a running kernel's log with ``kaggle kernels logs -f`` (spike 5).

    The command runs in the background and each line is passed to ``on_line``
    as it arrives. Lines reach the terminal in effectively real time.

    Args:
        command: The full command, e.g. ``["kaggle", "kernels", "logs", "-f", id]``.
        on_line: Called with each line, without its line ending.
    """

    def __init__(self, command: list[str], on_line: Callable[[str], None]) -> None:
        """Start streaming."""
        self.on_line = on_line
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        """Pass each line to ``on_line`` until the stream ends."""
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.on_line(repair_text(line.rstrip("\n")))

    def stop(self, timeout: float = 5.0) -> None:
        """Stop streaming (if still running) and wait for the reader to finish."""
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:  # pragma: no cover - a stuck CLI
            self.process.kill()
        self.thread.join(timeout=timeout)
        if self.process.stdout is not None:
            self.process.stdout.close()
