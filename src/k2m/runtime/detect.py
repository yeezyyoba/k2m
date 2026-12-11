"""Detect which platform the code is running on.

The signals come from the Phase 2 spikes:

* **Kaggle** sets ``KAGGLE_KERNEL_RUN_TYPE`` in every kernel (``Batch`` for
  runs pushed from the terminal; spike 1). The ``/kaggle`` folder alone is not
  used, because a user could have one locally.
* **Modal** sets ``MODAL_IS_REMOTE`` inside a running function (spike 6).
* Anything else is **local**.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

Platform = Literal["kaggle", "modal", "local"]

#: Environment variable present in every Kaggle kernel.
KAGGLE_SIGNAL = "KAGGLE_KERNEL_RUN_TYPE"

#: Environment variable present inside a running Modal function.
MODAL_SIGNAL = "MODAL_IS_REMOTE"

#: Override for testing and unusual setups: set it to ``kaggle``, ``modal`` or ``local``.
OVERRIDE = "K2M_PLATFORM"


def detect_platform(environ: Mapping[str, str] | None = None) -> Platform:
    """Return the platform this process is running on.

    Args:
        environ: Environment variables to inspect; defaults to ``os.environ``.

    Returns:
        ``"kaggle"``, ``"modal"`` or ``"local"``.

    Raises:
        ValueError: If ``K2M_PLATFORM`` is set to something else.

    Example:
        >>> detect_platform({"KAGGLE_KERNEL_RUN_TYPE": "Batch"})
        'kaggle'
        >>> detect_platform({})
        'local'
    """
    env = os.environ if environ is None else environ
    forced = env.get(OVERRIDE)
    if forced:
        if forced not in ("kaggle", "modal", "local"):
            raise ValueError(f"{OVERRIDE} must be kaggle, modal or local, got {forced!r}")
        return forced  # type: ignore[return-value]  # checked just above
    if env.get(KAGGLE_SIGNAL):
        return "kaggle"
    if env.get(MODAL_SIGNAL):
        return "modal"
    return "local"
