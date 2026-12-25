"""Load the Modal SDK, and turn its errors into :class:`~k2m.errors.ModalError`.

``modal`` is an optional dependency, imported only when it is needed. Its errors
are recognised by class name, as in :mod:`k2m.storage.modal_volume`, so k2m does
not depend on where a Modal version defines them and tests can use a stand-in.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any, TypeVar

from k2m.errors import ModalError
from k2m.utils.retry import backoff_delays

logger = logging.getLogger(__name__)
T = TypeVar("T")

#: Errors that may clear up on their own.
TRANSIENT_ERRORS = frozenset(
    {
        "ConnectionError",
        "ConnectionResetError",
        "ServiceError",
        "InternalError",
        "ClientClosed",
        "VolumeUploadTimeoutError",
        "MountUploadTimeoutError",
        "gaierror",
        "OSError",
    }
)

_SETUP_HINT = "Sign in with: modal setup"


def load_sdk() -> Any:
    """Import and return the ``modal`` package.

    Raises:
        ModalError: ``missing_sdk`` if it is not installed.
    """
    try:
        import modal
    except ImportError as exc:
        raise ModalError(
            "the `modal` package is not installed",
            hint='Install it with: pip install "k2m[modal]", then sign in with: modal setup',
            kind="missing_sdk",
        ) from exc
    return modal


def error_name(exc: BaseException) -> str:
    """The class name of an error, which is how k2m recognises Modal's."""
    return type(exc).__name__


def classify(exc: Exception, what: str) -> ModalError:
    """Turn an SDK error into a :class:`~k2m.errors.ModalError` with a kind and a hint.

    Args:
        exc: The error.
        what: What k2m was doing, e.g. ``"start the run"``.

    Example:
        >>> class AuthError(Exception):
        ...     pass
        >>> classify(AuthError("Token missing"), "start the run").kind
        'auth'
    """
    name, text = error_name(exc), str(exc).strip()
    message = f"could not {what} on Modal: {text or name}"
    lowered = text.lower()
    if name == "AuthError" or "token missing" in lowered:
        return ModalError(message, hint=_SETUP_HINT, kind="auth")
    if "payment method" in lowered:
        return ModalError(
            message,
            hint="Add a payment method at modal.com > Settings > Usage and Billing, or set "
            "modal.gpu: none in k2m.yaml to run on CPU.",
            kind="payment",
        )
    if name == "ImageBuildError" or "image build" in lowered:
        return ModalError(
            message,
            hint="The build log above shows which package failed; check your requirements file.",
            kind="build",
        )
    if name == "NotFoundError":
        return ModalError(message, kind="not_found")
    if name in TRANSIENT_ERRORS:
        return ModalError(
            message,
            hint="Check your internet connection and run the command again.",
            kind="network",
        )
    return ModalError(message)


def call_modal(
    operation: Callable[[], T],
    *,
    what: str,
    attempts: int = 4,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run an SDK call, retrying dropped connections and translating errors.

    Args:
        operation: The call. It must be safe to repeat when ``attempts`` > 1.
        what: What it does, for messages.
        attempts: Total tries for errors that may clear up on their own.
        sleep: Waits between tries; tests pass a fake.

    Raises:
        ModalError: From :func:`classify`.
    """
    delays = backoff_delays(attempts, base=1.0, cap=10.0)
    for attempt in range(attempts):
        try:
            return operation()
        except ModalError:
            raise
        except Exception as exc:
            error = classify(exc, what)
            if error.kind != "network" or attempt == attempts - 1:
                raise error from exc
            logger.warning("could not %s; retrying in %.0f s", what, delays[attempt])
            sleep(delays[attempt])
    raise AssertionError("unreachable")  # pragma: no cover
