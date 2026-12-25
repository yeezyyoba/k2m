"""Process exit codes shared by training scripts, runners and the controller.

The exit code is the main way a training run tells the controller what
happened, so these values are a contract between components. Change them only
together with an Architecture Decision Record.
"""

from __future__ import annotations

from enum import IntEnum


class ExitCode(IntEnum):
    """Exit codes used by k2m and by training scripts that use k2m.

    Attributes:
        SUCCESS: Training (or a CLI command) finished normally.
        USER_ERROR: The user's own training code raised an exception.
        K2M_ERROR: k2m itself failed: bad configuration, bad CLI usage,
            unreachable storage. Matches the code Click uses for usage errors,
            so every "fix your setup" problem shares one code.
        BUDGET_REACHED: The time budget for this platform ran out; a checkpoint
            was saved and the run should resume elsewhere. 75 is ``EX_TEMPFAIL``
            from BSD ``sysexits.h``: "temporary failure, try again later".
        INTERRUPTED: The process received SIGTERM or SIGINT (for example a
            platform preemption), or was asked to stop; a checkpoint was saved
            before exiting.
        SUPERSEDED: A newer attempt has taken the run over (ADR-0009), so this
            one exited without saving. Nothing needs to resume.
    """

    SUCCESS = 0
    USER_ERROR = 1
    K2M_ERROR = 2
    BUDGET_REACHED = 75
    INTERRUPTED = 76
    SUPERSEDED = 77

    @property
    def should_resume(self) -> bool:
        """Whether a run that exited with this code can be resumed elsewhere.

        Returns:
            ``True`` for :attr:`BUDGET_REACHED` and :attr:`INTERRUPTED`, where a
            checkpoint was saved on purpose; ``False`` otherwise.
        """
        return self in (ExitCode.BUDGET_REACHED, ExitCode.INTERRUPTED)
