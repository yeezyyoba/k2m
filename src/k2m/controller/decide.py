"""The failover rules: given how an attempt ended, what should happen next?

====================================  =======================  ======================
How the attempt ended                 On Kaggle                On Modal
====================================  =======================  ======================
finished                              done                     done
time budget reached, or stopped with  go to Modal              new call on Modal
a checkpoint
waited too long in the queue          go to Modal              (does not happen)
GPU quota used up                     go to Modal              (does not happen)
lost by the platform, no checkpoint   once more on Kaggle,     once more on Modal,
                                      then Modal               then give up
spending cap reached                  (does not happen)        stop; needs a higher cap
the training script raised an error   stop: a bug fails the same way on Modal, for money
k2m's setup failed there              stop: needs the user
``k2m stop``                          stop                     stop
====================================  =======================  ======================

One more rule protects the wallet: an attempt on Modal that ends without having
got further than the attempts before it stops the run. Otherwise a run that dies
at the same step every time would start again until the cap is used up.
"""

from __future__ import annotations

from dataclasses import dataclass

from k2m.controller.state import Phase, RunState
from k2m.runs import Outcome, OutcomeKind


@dataclass(frozen=True)
class Decision:
    """What to do next.

    Attributes:
        phase: The next phase.
        reason: Why, in one line for the person running k2m.
    """

    phase: Phase
    reason: str


def decide(state: RunState, outcome: Outcome, *, stop_requested: bool = False) -> Decision:
    """Apply the rules to the attempt that just ended.

    Args:
        state: The run, with ``outcome`` already recorded on its newest attempt.
        outcome: How that attempt ended.
        stop_requested: Whether the user ran ``k2m stop``.

    Returns:
        The next phase and why.
    """
    if outcome.kind is OutcomeKind.COMPLETE:
        return Decision(Phase.COMPLETE, outcome.message)
    if stop_requested:
        return Decision(Phase.STOPPED, outcome.message)
    if outcome.kind is OutcomeKind.CAP_REACHED:
        return Decision(Phase.CAPPED, outcome.message)
    if outcome.kind is OutcomeKind.USER_ERROR:
        return Decision(Phase.FAILED, outcome.message)
    if outcome.kind is OutcomeKind.K2M_ERROR:
        if not outcome.retryable:
            return Decision(Phase.FAILED, outcome.message)
        if not _failed_before(state):
            return Decision(state.phase, f"{outcome.message}; trying once more")
        if state.phase is Phase.KAGGLE:
            return Decision(Phase.MODAL, f"{outcome.message}, twice in a row")
        return Decision(Phase.FAILED, f"{outcome.message}, twice in a row")

    # A handoff.
    if state.phase is Phase.KAGGLE:
        return Decision(Phase.MODAL, outcome.message)
    if not _made_progress(state, outcome.resume_step):
        return Decision(
            Phase.FAILED,
            f"{outcome.message}, no further than before, so k2m stopped instead of paying for "
            "the same steps again",
        )
    return Decision(Phase.MODAL, outcome.message)


def _failed_before(state: RunState) -> bool:
    """Whether the attempt before the newest was lost on the same platform too."""
    if len(state.attempts) < 2:
        return False
    before, newest = state.attempts[-2:]
    return before.platform == newest.platform and before.retryable


def _made_progress(state: RunState, step: int | None) -> bool:
    """Whether ``step`` is further than any earlier attempt got."""
    if step is None:
        return False
    earlier = [a.resume_step for a in state.attempts[:-1] if a.resume_step is not None]
    return not earlier or step > max(earlier)
