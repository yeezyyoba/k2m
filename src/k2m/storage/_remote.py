"""Shared error handling for backends that talk to a remote service.

Every remote call is sorted into one of three outcomes:

* **missing**: the file or folder does not exist. Raised at once as
  :class:`MissingPathError`, never retried; the backend decides what it means
  (``exists`` returns ``False``, ``delete`` succeeds, ``get_file`` fails).
* **temporary**: a network or server hiccup. Retried with backoff
  (:mod:`k2m.utils.retry`).
* **anything else**: a real error, raised as :class:`~k2m.errors.StorageError`
  with the service's message.

Each backend supplies its own ``is_missing`` and ``is_temporary`` rules, because
services report these differently (see the Modal and Hugging Face backends).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from k2m.errors import StorageError
from k2m.utils.retry import retry


class MissingPathError(Exception):
    """The requested path does not exist in the remote storage."""


class _TemporaryError(OSError):
    """Wraps a temporary failure so the generic retry helper retries it."""


def call_remote(
    operation: Callable[[], Any],
    *,
    what: str,
    service: str,
    is_missing: Callable[[BaseException], bool],
    is_temporary: Callable[[BaseException], bool],
    attempts: int = 4,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Run ``operation`` against a remote service with the rules described above.

    Args:
        operation: The call to make, with no arguments.
        what: Short description for messages, e.g. ``"upload step-1/state.pt"``.
        service: Service name for messages, e.g. ``"Modal Volume"``.
        is_missing: Whether an exception means "does not exist".
        is_temporary: Whether an exception is worth retrying.
        attempts: Total tries for temporary failures.
        sleep: Wait function between tries.

    Returns:
        Whatever ``operation`` returns.

    Raises:
        MissingPathError: The path does not exist.
        StorageError: Any other failure, after retries for temporary ones.
    """

    def attempt() -> Any:
        """One try, with each failure sorted into missing, temporary or other."""
        try:
            return operation()
        except StorageError:
            raise
        except Exception as exc:
            if is_missing(exc):
                raise MissingPathError(str(exc)) from exc
            if is_temporary(exc):
                raise _TemporaryError(f"{type(exc).__name__}: {exc}") from exc
            raise

    try:
        return retry(
            attempt, what=what, attempts=attempts, retry_on=(_TemporaryError,), sleep=sleep
        )
    except (StorageError, MissingPathError):
        raise
    except Exception as exc:
        hint = _sign_in_hint(exc)
        raise StorageError(f"{service}: {what} failed: {exc}", hint=hint) from exc


def _sign_in_hint(exc: BaseException) -> str | None:
    """How to sign in, if that is why a service refused; otherwise ``None``."""
    if type(exc).__name__ == "AuthError":  # Modal
        return "Sign in with: modal setup"
    if getattr(getattr(exc, "response", None), "status_code", None) in (401, 403):  # Hugging Face
        return "Check that HF_TOKEN is set and that the token may write to this repository."
    return None
