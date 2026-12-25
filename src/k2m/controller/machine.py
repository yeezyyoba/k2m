"""The loop behind ``k2m run``: start an attempt, follow it, decide, repeat.

:class:`Controller` uses the two runners as they are and adds what neither can
know alone: that a run waiting in Kaggle's queue for too long should go to Modal,
that a run lost by Kaggle deserves a second try, and that ``k2m stop`` means stop.

The state is saved before and after every step that starts something. If k2m dies
in between, the worst case is an attempt nobody recorded; the next one takes the
run over (:mod:`k2m.runtime.owner`), and the forgotten one stops by itself.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

from k2m.config.models import K2mConfig
from k2m.controller.decide import Decision, decide
from k2m.controller.state import Attempt, ControllerError, Phase, RunState, StateStore
from k2m.errors import KaggleError, ModalError
from k2m.exitcodes import ExitCode
from k2m.kaggle.cli import TRANSIENT_KINDS
from k2m.kaggle.runner import KaggleRun, KaggleRunner
from k2m.kaggle.status import KernelState
from k2m.modal_runner.runner import ModalRunner, Progress
from k2m.runs import Event, Outcome, OutcomeKind
from k2m.runtime.heartbeat import read_step
from k2m.runtime.owner import stop_requested
from k2m.storage.base import Storage

logger = logging.getLogger(__name__)

#: Seconds to wait before trying Kaggle again after a failed push.
RETRY_PAUSE = 30.0


def _no_view(attempt: Attempt) -> AbstractContextManager[None]:
    """Show nothing while an attempt is followed."""
    return nullcontext()


class Controller:
    """Run one config to the end, across Kaggle and Modal.

    Args:
        config: The loaded ``k2m.yaml``.
        config_path: Its path; its folder is the project folder.
        kaggle: The Kaggle runner.
        make_modal: Creates the Modal runner, on first use.
        on_event: Receives progress events.
        on_progress: Called after every check with the latest progress.
        view: Wraps the time an attempt is followed, for a live display.
        clock: The current time; tests pass a fake.
        sleep: Waits; tests pass a fake.
    """

    def __init__(
        self,
        config: K2mConfig,
        config_path: Path,
        *,
        kaggle: KaggleRunner,
        make_modal: Callable[[], ModalRunner],
        on_event: Callable[[Event], None] | None = None,
        on_progress: Callable[[int | None, Progress | None], None] | None = None,
        view: Callable[[Attempt], AbstractContextManager[None]] = _no_view,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Store the settings; nothing is contacted until :meth:`run`."""
        self.config = config
        self.store = StateStore(config_path.resolve().parent, config.run_name)
        self.kaggle = kaggle
        self._make_modal = make_modal
        self._modal: ModalRunner | None = None
        self.on_event = on_event or (lambda event: None)
        self.on_progress = on_progress or (lambda step, progress: None)
        self.view = view
        self.clock = clock
        self.sleep = sleep

    @property
    def modal(self) -> ModalRunner:
        """The Modal runner, created on first use."""
        if self._modal is None:
            self._modal = self._make_modal()
        return self._modal

    @property
    def storage(self) -> Storage:
        """Checkpoint storage, shared with the Kaggle runner."""
        return self.kaggle.storage

    def _emit(self, kind: str, message: str) -> None:
        """Send an event to ``on_event`` and the log."""
        logger.info(message)
        self.on_event(Event(kind, message))

    # --------------------------------------------------------------- loop
    def run(self, *, only_resume: bool = False) -> RunState:
        """Start the run, or continue it, and return when it has ended.

        Args:
            only_resume: Refuse to start a run that does not exist yet.

        Returns:
            The final state: ``COMPLETE``, ``FAILED``, ``CAPPED`` or ``STOPPED``.

        Raises:
            K2mError: If something needs the user before k2m can go on, such as a
                missing token. The state is saved, so the same command continues.
        """
        with self.store.controlling():
            state = self.store.load()
            if state is None and only_resume:
                raise ControllerError(
                    f"run {self.config.run_name!r} has not been started from this folder",
                    hint="Start it with: k2m run",
                )
            if state is None or not state.phase.active:
                state = self._begin(state)
                if state.phase is Phase.COMPLETE:
                    return state
            elif state.live is not None:
                self._emit("info", f"continuing to follow the run on {_name(state.phase)}")
            while state.phase.active:
                outcome = self._attempt(state)
                state.end_attempt(outcome, self.clock())
                stopped = outcome.kind is not OutcomeKind.COMPLETE and stop_requested(
                    self.storage, self.config.run_name
                )
                self._apply(state, decide(state, outcome, stop_requested=stopped))
            return state

    def _begin(self, state: RunState | None) -> RunState:
        """Choose where a new or ended run starts, and check Modal while the user is there."""
        if state is not None and state.phase is Phase.COMPLETE:
            self._emit(
                "info",
                f"run {self.config.run_name!r} already finished; change run_name in k2m.yaml to "
                "train again",
            )
            return state
        capped = state is not None and state.phase is Phase.CAPPED
        first = Phase.KAGGLE if self.config.kaggle.enabled and not capped else Phase.MODAL
        if first is Phase.KAGGLE:
            # A handoff can come in the middle of the night. Anything that would stop
            # it then should stop the run now.
            self._emit("info", "checking that Modal could take over")
            self.modal.check()
        if state is None:
            state = RunState(run_name=self.config.run_name, phase=first, created_unix=self.clock())
        else:
            state.move(first, "started again")
        self.store.save(state)
        return state

    def _apply(self, state: RunState, decision: Decision) -> None:
        """Move to the next phase, save it and tell the user."""
        before = state.phase
        state.move(decision.phase, decision.reason)
        self.store.save(state)
        if not state.phase.active:
            return
        if state.phase is before:
            self._emit("warning", f"{_name(before)}: {decision.reason}")
        else:
            self._emit("warning", f"moving from Kaggle to Modal: {decision.reason}")

    def _attempt(self, state: RunState) -> Outcome:
        """Start or continue one attempt on the current platform, and follow it to its end."""
        return self._on_kaggle(state) if state.phase is Phase.KAGGLE else self._on_modal(state)

    # ------------------------------------------------------------- Kaggle
    def _on_kaggle(self, state: RunState) -> Outcome:
        """Run one attempt on Kaggle."""
        attempt = state.live
        if attempt is None:
            attempt = Attempt(platform="kaggle", started_unix=self.clock())
            folder, kernel_id = self.kaggle.prepare()
            try:
                run = self.kaggle.push(folder, kernel_id)
            except KaggleError as exc:
                return self._push_failed(state, attempt, exc)
            attempt.reference, attempt.version, attempt.url = run.kernel_id, run.version, run.url
            attempt.started_unix = run.pushed_unix
            state.attempts.append(attempt)
            self.store.save(state)
        else:
            run = KaggleRun(attempt.reference, attempt.version, attempt.url, attempt.started_unix)

        limit = self.config.kaggle.queue_timeout_minutes
        why = ""

        def give_up(kernel: KernelState) -> bool:
            """Stop waiting for a kernel that Kaggle does not start."""
            nonlocal why
            if kernel is not KernelState.QUEUED:
                return False
            waited = (self.clock() - run.pushed_unix) / 60
            if waited >= limit:
                why = f"still in Kaggle's queue after {waited:.0f} minutes"
            elif stop_requested(self.storage, self.config.run_name):
                why = "stopped before Kaggle started the run"
            return bool(why)

        def tick(kernel: KernelState) -> None:
            """Report the step a running kernel has reached."""
            step = None
            if kernel is KernelState.RUNNING:
                step = read_step(self.storage, self.config.run_name, run.pushed_unix)
            self.on_progress(step, None)

        with self.view(attempt):
            run = self.kaggle.wait(run, on_tick=tick, give_up=give_up)
        if run.outcome is None:
            return Outcome(OutcomeKind.HANDOFF, ExitCode.BUDGET_REACHED, why)
        return run.outcome

    def _push_failed(self, state: RunState, attempt: Attempt, exc: KaggleError) -> Outcome:
        """Turn a refused or failed push into an outcome, or let the user fix it.

        Raises:
            KaggleError: For anything but a used-up quota or a connection problem.
        """
        if exc.kind != "quota" and exc.kind not in TRANSIENT_KINDS:
            raise exc
        state.attempts.append(attempt)
        if exc.kind == "quota":
            return Outcome(
                OutcomeKind.HANDOFF, ExitCode.BUDGET_REACHED, "Kaggle's GPU quota is used up"
            )
        self.sleep(RETRY_PAUSE)
        return Outcome(
            OutcomeKind.K2M_ERROR,
            ExitCode.K2M_ERROR,
            f"the push to Kaggle failed ({exc.kind})",
            retryable=True,
        )

    # -------------------------------------------------------------- Modal
    def _on_modal(self, state: RunState) -> Outcome:
        """Run one attempt on Modal."""
        attempt = state.live
        if attempt is None:
            attempt = Attempt(platform="modal", started_unix=self.clock())
            try:
                prepared = self.modal.prepare()
            except ModalError as exc:
                if exc.kind != "spend_cap":
                    raise
                state.attempts.append(attempt)
                return Outcome(
                    OutcomeKind.CAP_REACHED,
                    ExitCode.BUDGET_REACHED,
                    f"{exc.message}; raise modal.spend_cap_usd to continue",
                )
            run = self.modal.start(prepared)
            attempt.reference, attempt.url = run.call.call_id, run.url
            attempt.started_unix = run.call.launched_unix
            state.attempts.append(attempt)
            self.store.save(state)
        else:
            run = self.modal.find_run(attempt.reference)

        with self.view(attempt):
            run = self.modal.wait(run, on_progress=lambda p: self.on_progress(p.step, p))
        assert run.outcome is not None
        return run.outcome


def _name(phase: Phase) -> str:
    """A platform's name as people write it."""
    return phase.value.capitalize()
