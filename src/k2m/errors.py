"""Exception types raised by k2m.

Every error that k2m raises on purpose derives from :class:`K2mError`, so
callers (including the CLI) can tell k2m's own errors apart from bugs and from
errors in the user's training code. New subclasses are added in the phase that
first needs them, not ahead of time.
"""

from __future__ import annotations


class K2mError(Exception):
    """Base class for every error k2m raises deliberately.

    Args:
        message: What went wrong, written for the person running k2m.
        hint: Optional suggestion for how to fix it. The CLI prints it on its
            own line below the message.

    Example:
        >>> err = K2mError("storage volume not found", hint="run `modal volume create`")
        >>> str(err)
        'storage volume not found'
        >>> err.hint
        'run `modal volume create`'
    """

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        """Store the message and optional hint."""
        super().__init__(message)
        self.message = message
        self.hint = hint


class ConfigError(K2mError):
    """The ``k2m.yaml`` file is missing, unreadable, or fails validation."""


class CheckpointError(K2mError):
    """A checkpoint is missing, incomplete, corrupted, or from an unsupported version."""


class StorageError(K2mError):
    """Checkpoint storage could not be reached, or a file in it could not be read or written."""


class KaggleError(K2mError):
    """The Kaggle CLI is missing, refused the request, or Kaggle reported a problem.

    Attributes:
        kind: What went wrong, so callers can react without parsing the message:
            ``missing_cli``, ``auth``, ``not_found``, ``quota``, ``rate_limit``,
            ``conflict``, ``timeout`` or ``other``.
    """

    def __init__(self, message: str, *, hint: str | None = None, kind: str = "other") -> None:
        """Store the message, hint and kind."""
        super().__init__(message, hint=hint)
        self.kind = kind


class ModalError(K2mError):
    """Modal is not set up, refused the request, or reported a problem.

    Attributes:
        kind: What went wrong: ``missing_sdk``, ``auth``, ``payment``, ``build``,
            ``network``, ``not_found``, ``spend_cap``, ``already_running`` or ``other``.
    """

    def __init__(self, message: str, *, hint: str | None = None, kind: str = "other") -> None:
        """Store the message, hint and kind."""
        super().__init__(message, hint=hint)
        self.kind = kind
