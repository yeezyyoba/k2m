"""Push a kernel folder to Kaggle and start it.

``kaggle kernels push`` saves a new version of the kernel and runs it. k2m
always passes:

* ``--accelerator NvidiaTeslaT4`` for GPU runs (2 x T4, spike 1), so the run
  never lands on retired hardware;
* ``--timeout``, Kaggle's own run-time limit, set somewhat above k2m's time
  budget. It is a safety net for a stuck time guard, not the normal stop:
  Kaggle's stop is abrupt and late (spike 5), while the guard saves first.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from k2m.config.models import KAGGLE_MAX_HOURS
from k2m.kaggle.cli import KaggleCli, classify_failure

#: Accelerator name for GPU runs.
GPU_ACCELERATOR = "NvidiaTeslaT4"
#: How long after k2m's own budget Kaggle's limit stops a run.
SAFETY_NET_SECONDS = 20 * 60

_VERSION_RE = re.compile(r"version\s+(\d+)", re.IGNORECASE)
_URL_RE = re.compile(r"https://www\.kaggle\.com/\S+")


@dataclass(frozen=True)
class PushResult:
    """A pushed kernel version.

    Attributes:
        kernel_id: ``owner/slug``.
        version: The new version number, if Kaggle reported it.
        url: The kernel's page, if Kaggle reported it.
        output: Kaggle's message.
    """

    kernel_id: str
    version: int | None
    url: str | None
    output: str


def kaggle_timeout(budget_hours: float) -> int:
    """Seconds for ``--timeout``: the budget plus a margin, capped at Kaggle's 12 hours.

    Example:
        >>> kaggle_timeout(1.0)
        4800
        >>> kaggle_timeout(11.9)
        43200
    """
    return int(min(budget_hours * 3600 + SAFETY_NET_SECONDS, KAGGLE_MAX_HOURS * 3600))


def push(
    cli: KaggleCli, folder: Path, kernel_id: str, *, gpu: bool, timeout_seconds: int
) -> PushResult:
    """Push ``folder`` as a new version of ``kernel_id`` and start it.

    Args:
        cli: The Kaggle CLI.
        folder: Holds the kernel script and ``kernel-metadata.json``.
        kernel_id: ``owner/slug``, as in the metadata.
        gpu: Request a GPU.
        timeout_seconds: Kaggle's own run-time limit (:func:`kaggle_timeout`).

    Returns:
        The pushed version.

    Raises:
        KaggleError: If Kaggle refused the push (quota, conflict, bad token...).
    """
    args = ["kernels", "push", "-p", str(folder), "--timeout", str(timeout_seconds)]
    if gpu:
        args += ["--accelerator", GPU_ACCELERATOR]
    result = cli.check(*args, timeout=600)
    # Some refusals come back with exit code 0 and an explanation; check the wording.
    lowered = result.output.lower()
    if "error" in lowered and "successfully" not in lowered:
        raise classify_failure(result)
    version = _VERSION_RE.search(result.output)
    url = _URL_RE.search(result.output)
    return PushResult(
        kernel_id,
        int(version.group(1)) if version else None,
        url.group(0).rstrip(".") if url else None,
        result.output,
    )
