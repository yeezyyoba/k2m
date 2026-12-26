"""The one place that runs the ``kaggle`` command-line tool.

k2m drives Kaggle through its official CLI rather than its Python API: the CLI
is what spikes 1-5 tested, its output is stable enough to parse, and keeping
it in a separate process means a Kaggle library problem cannot crash k2m.

Every call goes through :class:`KaggleCli`, which takes a ``runner`` so tests
can replace the real process with canned outputs. Failed calls are turned into
:class:`~k2m.errors.KaggleError` with a ``kind`` and a fix-it hint by
:func:`classify_failure`.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from k2m.errors import KaggleError
from k2m.utils.retry import backoff_delays

logger = logging.getLogger(__name__)

#: Default seconds before a single CLI call is abandoned.
DEFAULT_TIMEOUT = 300.0

#: Error kinds that may clear up on their own, so a read is worth retrying.
TRANSIENT_KINDS = frozenset({"network", "rate_limit", "timeout"})

# The CLI prints this on every call when a newer version exists (seen with 2.2.5
# in the first real Phase 6 runs). It is never part of an answer.
_UPGRADE_WARNING = re.compile(
    r"^Warning: Looks like you're using an outdated `kaggle` version.*$\n?", re.MULTILINE
)


def clean_output(text: str) -> str:
    r"""Remove the Kaggle CLI's "outdated version" warning from its output.

    Example:
        >>> clean_output(
        ...     "Warning: Looks like you're using an outdated `kaggle` version "
        ...     "(installed: 2.2.5)\nready"
        ... )
        'ready'
    """
    return _UPGRADE_WARNING.sub("", text).strip()


@dataclass(frozen=True)
class CliResult:
    """What one ``kaggle`` call returned.

    Attributes:
        args: The arguments after ``kaggle``.
        returncode: The process exit code.
        output: Standard output and standard error together, stripped. The
            Kaggle CLI prints some errors to stdout and some to stderr.
    """

    args: tuple[str, ...]
    returncode: int
    output: str

    @property
    def ok(self) -> bool:
        """Whether the call exited with code 0."""
        return self.returncode == 0


#: Signature of the function that actually runs a command: takes the full
#: command line and a timeout, returns a :class:`CliResult`.
Runner = Callable[[Sequence[str], float], CliResult]


def subprocess_runner(command: Sequence[str], timeout: float) -> CliResult:
    """Run ``command`` as a real process and capture its output.

    Args:
        command: Full command line, starting with the ``kaggle`` executable.
        timeout: Seconds before the call is abandoned.

    Returns:
        The finished call.

    Raises:
        KaggleError: ``timeout`` if the call took too long.
    """
    try:
        done = subprocess.run(
            list(command), capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise KaggleError(
            f"`kaggle {' '.join(command[1:])}` did not answer within {timeout:g} s",
            hint="Kaggle may be slow right now; try again in a few minutes.",
            kind="timeout",
        ) from exc
    output = "\n".join(
        cleaned for part in (done.stdout, done.stderr) if (cleaned := clean_output(part))
    )
    return CliResult(tuple(command[1:]), done.returncode, output)


# (kind, words that identify it in the CLI output, hint). Checked in order;
# the first match wins. Matching is on lower-cased output.
_PATTERNS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "auth",
        ("401", "unauthorized", "unauthenticated", "could not find kaggle.json", "invalid token"),
        "Create a token at kaggle.com > Settings > API Tokens and save it to "
        "~/.kaggle/access_token (chmod 600), or set KAGGLE_API_TOKEN.",
    ),
    (
        "quota",
        ("quota", "exceeded the maximum"),
        "Your weekly Kaggle GPU quota is used up. It resets each week; set "
        "kaggle.accelerator: none to run on CPU, or start on Modal.",
    ),
    (
        "rate_limit",
        ("429", "too many requests"),
        "Kaggle is limiting requests from your account; wait a minute and try again.",
    ),
    (
        "conflict",
        ("409", "already in use", "already exists"),
        "A kernel or dataset with this name belongs to someone else or was just created; "
        "change run_name in k2m.yaml or try again.",
    ),
    (
        "network",
        (
            "connection aborted",
            "remotedisconnected",
            "connection reset",
            "connection refused",
            "max retries exceeded",
            "temporarily unavailable",
            "read timed out",
            "500 -",
            "502",
            "503",
            "504",
            "bad gateway",
            "service unavailable",
        ),
        "The connection to Kaggle dropped. k2m retried a few times; check your internet "
        "connection and run the command again.",
    ),
    (
        "not_found",
        ("404", "not found", "does not exist"),
        "Check the name, and that it belongs to the account your token is for.",
    ),
)


def classify_failure(result: CliResult) -> KaggleError:
    """Turn a failed call into a :class:`~k2m.errors.KaggleError` with a kind and a hint.

    Args:
        result: A call that failed.

    Returns:
        The error to raise. Its message quotes Kaggle's own output.

    Example:
        >>> err = classify_failure(CliResult(("kernels", "push"), 1, "403 - Quota exceeded"))
        >>> err.kind
        'quota'
    """
    text = result.output.lower()
    command = f"kaggle {' '.join(result.args)}"
    detail = result.output or f"exit code {result.returncode}, no output"
    for kind, words, hint in _PATTERNS:
        if any(word in text for word in words):
            return KaggleError(f"`{command}` failed: {detail}", hint=hint, kind=kind)
    return KaggleError(f"`{command}` failed: {detail}", kind="other")


def find_program(name: str) -> str | None:
    """Find a program on ``PATH``, or next to the Python running k2m.

    The second place matters when k2m is started by its full path, or by a tool
    such as pipx, so its virtual environment is not on ``PATH``.
    """
    return shutil.which(name) or shutil.which(name, path=str(Path(sys.executable).parent))


class KaggleCli:
    """Run ``kaggle`` commands.

    Args:
        executable: The ``kaggle`` program. Defaults to :func:`find_program`.
        runner: Runs a command; tests pass a fake.
        timeout: Default seconds per call.
        sleep: Waits between retries; tests pass a fake.

    Raises:
        KaggleError: ``missing_cli`` if no ``kaggle`` program can be found.
    """

    def __init__(
        self,
        executable: str | None = None,
        *,
        runner: Runner = subprocess_runner,
        timeout: float = DEFAULT_TIMEOUT,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Find the executable; nothing is run yet."""
        found = executable or find_program("kaggle")
        if found is None:
            raise KaggleError(
                "the `kaggle` command was not found",
                hint='Install it with: pip install "k2m[kaggle]"',
                kind="missing_cli",
            )
        self.executable = found
        self.runner = runner
        self.timeout = timeout
        self.sleep = sleep

    def run(self, *args: str, timeout: float | None = None) -> CliResult:
        """Run ``kaggle <args>`` and return the result, whether or not it succeeded.

        Args:
            *args: Arguments after ``kaggle``.
            timeout: Seconds for this call, instead of the default.

        Returns:
            The finished call.
        """
        logger.debug("running kaggle %s", " ".join(args))
        return self.runner([self.executable, *args], timeout or self.timeout)

    def check(self, *args: str, timeout: float | None = None, attempts: int = 1) -> CliResult:
        """Like :meth:`run`, but raise if the call failed.

        Some Kaggle CLI versions print an error and still exit with code 0, so
        output that starts with a known error word is also treated as failure.

        Args:
            *args: Arguments after ``kaggle``.
            timeout: Seconds for this call, instead of the default.
            attempts: Total tries for failures that may clear up on their own
                (a dropped connection, rate limiting, a timeout). Only use more
                than 1 for calls that change nothing on Kaggle: a retried push
                could create two kernel versions.

        Raises:
            KaggleError: With a kind and hint from :func:`classify_failure`.
        """
        delays = backoff_delays(attempts, base=2.0, cap=20.0)
        for attempt in range(attempts):
            try:
                result = self.run(*args, timeout=timeout)
                if not result.ok or looks_like_error(result.output):
                    raise classify_failure(result)
                return result
            except KaggleError as exc:
                if exc.kind not in TRANSIENT_KINDS or attempt == attempts - 1:
                    raise
                logger.warning(
                    "kaggle %s failed (%s); retrying in %.0f s", args[0], exc.kind, delays[attempt]
                )
                self.sleep(delays[attempt])
        raise AssertionError("unreachable")  # pragma: no cover


def looks_like_error(output: str) -> bool:
    """Whether output from a call that exited 0 is really an error message.

    Example:
        >>> looks_like_error("404 - Not Found")
        True
        >>> looks_like_error("ready")
        False
    """
    first = output.lstrip().lower()[:40]
    return first.startswith(("401", "403", "404", "409", "429", "error", "unauthorized"))
