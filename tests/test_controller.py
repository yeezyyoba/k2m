"""Tests for k2m.controller: the rules, the saved state, and the loop with scripted runners."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from k2m.config.models import K2mConfig
from k2m.controller.decide import decide
from k2m.controller.machine import Controller
from k2m.controller.state import (
    ALLOWED,
    Attempt,
    ControllerError,
    Phase,
    RunState,
    StateStore,
)
from k2m.errors import KaggleError, ModalError
from k2m.kaggle.status import KernelState
from k2m.runs import Event, Outcome, OutcomeKind
from k2m.runtime.owner import claim, request_stop
from k2m.storage.memory import MemoryStorage


def outcome(kind: str, step: int | None = None, *, retryable: bool = False) -> Outcome:
    """An outcome of the given kind."""
    return Outcome(OutcomeKind(kind), 0, f"it was {kind}", step, retryable)


def state(phase: str, *attempts: tuple[Any, str, int | None, bool]) -> RunState:
    """A run in ``phase`` with ended attempts of ``(platform, kind, step, retryable)``."""
    return RunState(
        run_name="demo",
        phase=Phase(phase),
        attempts=[
            Attempt(
                platform=p, started_unix=0, ended_unix=1, kind=OutcomeKind(k), resume_step=s,
                retryable=r,
            )
            for p, k, s, r in attempts
        ],
    )  # fmt: skip


LOST = outcome("k2m_error", retryable=True)


@pytest.mark.parametrize(
    ("before", "ended", "stop", "after"),
    [
        (state("kaggle"), outcome("complete", 9), False, "complete"),
        (state("kaggle"), outcome("complete", 9), True, "complete"),  # finished before the stop
        (state("kaggle"), outcome("handoff", 9), False, "modal"),
        (state("kaggle"), outcome("handoff"), False, "modal"),  # queue, or quota
        (state("kaggle"), outcome("handoff", 9), True, "stopped"),
        (state("kaggle"), outcome("user_error"), False, "failed"),
        (state("kaggle"), outcome("k2m_error"), False, "failed"),
        (state("kaggle", ("kaggle", "k2m_error", None, True)), LOST, False, "kaggle"),
        (
            state("kaggle", *[("kaggle", "k2m_error", None, True)] * 2),
            LOST, False, "modal",
        ),
        (state("modal", ("modal", "cap_reached", 9, False)), outcome("cap_reached", 9), False,
         "capped"),
        (state("modal", ("kaggle", "handoff", 5, False), ("modal", "handoff", 9, False)),
         outcome("handoff", 9), False, "modal"),
        (state("modal", ("kaggle", "handoff", 9, False), ("modal", "handoff", 9, False)),
         outcome("handoff", 9), False, "failed"),
        (state("modal", ("modal", "handoff", None, False)), outcome("handoff"), False, "failed"),
        (state("modal", ("modal", "k2m_error", None, True)), LOST, False, "modal"),
        (state("modal", *[("modal", "k2m_error", None, True)] * 2), LOST, False, "failed"),
        (state("modal", ("kaggle", "k2m_error", None, True), ("modal", "k2m_error", None, True)),
         LOST, False, "modal"),
    ],
)  # fmt: skip
def test_rules(before: RunState, ended: Outcome, stop: bool, after: str) -> None:
    decision = decide(before, ended, stop_requested=stop)
    assert decision.phase is Phase(after)
    assert decision.reason
    assert decision.phase in ALLOWED[before.phase]


def test_impossible_moves_are_refused() -> None:
    finished = state("complete")
    with pytest.raises(ControllerError):
        finished.move(Phase.MODAL, "x")
    assert set(ALLOWED) == set(Phase)


# ------------------------------------------------------------------ store
def test_state_is_saved_and_loaded(tmp_path: Path) -> None:
    store = StateStore(tmp_path, "demo")
    assert store.load() is None
    saved = state("modal", ("kaggle", "handoff", 52, False))
    store.save(saved)
    assert store.load() == saved
    store.path.write_text("{")
    with pytest.raises(ControllerError) as info:
        store.load()
    assert "Delete the file" in (info.value.hint or "")


def test_only_one_controller_per_run(tmp_path: Path) -> None:
    store = StateStore(tmp_path, "demo")
    with (
        store.controlling(),
        pytest.raises(ControllerError, match="already controlling"),
        store.controlling(),
    ):
        pass
    with store.controlling():  # released
        pass


def test_lock_of_a_dead_process_is_ignored(tmp_path: Path) -> None:
    store = StateStore(tmp_path, "demo")
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    lock = store.path.with_suffix(".lock")
    lock.parent.mkdir(parents=True)
    for content in (str(gone.pid), "not a number"):
        lock.write_text(content)
        with store.controlling():
            assert lock.read_text() == str(os.getpid())


# ------------------------------------------------------------------- loop
class ScriptedKaggle:
    """A Kaggle runner whose attempts end as scripted.

    Each item of ``script`` is an outcome, an exception from the push, or a list
    of kernel states to report before ``give_up`` ends the wait.
    """

    def __init__(self, script: list[Any], world: World) -> None:
        """Remember the script."""
        self.script = script
        self.world = world
        self.storage = world.storage
        self.pushes = 0
        self.followed: list[str] = []

    def prepare(self) -> tuple[Path, str]:
        """Pretend to pack."""
        return Path("folder"), "me/k2m-demo"

    def push(self, folder: Path, kernel_id: str) -> SimpleNamespace:
        """Start, or fail as scripted."""
        self.pushes += 1
        claim(self.storage, "demo", f"k{self.pushes}", "kaggle")
        if isinstance(self.script[0], Exception):
            raise self.script.pop(0)
        return SimpleNamespace(
            kernel_id=kernel_id, version=self.pushes, url="u", pushed_unix=self.world.now,
            outcome=None,
        )  # fmt: skip

    def wait(self, run: Any, *, on_tick: Any, give_up: Any) -> Any:
        """End as scripted."""
        self.followed.append(run.kernel_id)
        item = self.script.pop(0)
        if isinstance(item, Outcome):
            on_tick(KernelState.RUNNING)
            run.outcome = item
            return run
        for kernel in item:
            self.world.now += 600
            on_tick(kernel)
            if give_up(kernel):
                return run
        raise AssertionError("give_up never ended the wait")


class ScriptedModal:
    """A Modal runner whose attempts end as scripted."""

    def __init__(self, script: list[Any], world: World) -> None:
        """Remember the script."""
        self.script = script
        self.world = world
        self.checks = 0
        self.check_error: Exception | None = None
        self.starts = 0
        self.found: list[str] = []

    def check(self) -> None:
        """Count checks, or fail."""
        self.checks += 1
        if self.check_error:
            raise self.check_error

    def prepare(self) -> str:
        """Fail if scripted."""
        if isinstance(self.script[0], Exception):
            raise self.script.pop(0)
        return "prepared"

    def _run(self, call_id: str) -> SimpleNamespace:
        call = SimpleNamespace(call_id=call_id, launched_unix=self.world.now)
        return SimpleNamespace(call=call, url="m", outcome=None)

    def start(self, prepared: str) -> SimpleNamespace:
        """Start a call."""
        self.starts += 1
        claim(self.world.storage, "demo", f"m{self.starts}", "modal")
        return self._run(f"fc-{self.starts}")

    def find_run(self, call_id: str) -> SimpleNamespace:
        """Find a call again."""
        self.found.append(call_id)
        return self._run(call_id)

    def wait(self, run: Any, *, on_progress: Any) -> Any:
        """End as scripted."""
        on_progress(SimpleNamespace(step=1))
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        run.outcome = item
        return run


class World:
    """Everything one controller test needs."""

    def __init__(
        self, tmp_path: Path, on_kaggle: list[Any], on_modal: list[Any], **config: Any
    ) -> None:
        """Script both platforms."""
        self.now = 1_000_000.0
        self.storage = MemoryStorage()
        self.kaggle: Any = ScriptedKaggle(on_kaggle, self)
        self.modal: Any = ScriptedModal(on_modal, self)
        self.events: list[Event] = []
        self.config = K2mConfig.model_validate(
            {"run_name": "demo", "script": "t.py", "storage": {"volume": "v"}, **config}
        )
        self.path = tmp_path / "k2m.yaml"

    def controller(self) -> Controller:
        """A fresh controller, as a new terminal would create."""
        make: Callable[[], Any] = lambda: self.modal  # noqa: E731
        return Controller(
            self.config, self.path, kaggle=self.kaggle, make_modal=make,
            on_event=self.events.append, clock=lambda: self.now, sleep=lambda s: None,
        )  # fmt: skip

    def run(self, **options: Any) -> RunState:
        """Run the controller to the end."""
        return self.controller().run(**options)


def platforms(final: RunState) -> list[str]:
    """Where each attempt ran."""
    return [attempt.platform for attempt in final.attempts]


def test_kaggle_then_modal(tmp_path: Path) -> None:
    world = World(tmp_path, [outcome("handoff", 52)], [outcome("complete", 160)])
    final = world.run()
    assert final.phase is Phase.COMPLETE
    assert platforms(final) == ["kaggle", "modal"]
    assert [a.resume_step for a in final.attempts] == [52, 160]
    assert world.modal.checks == 1
    assert any("moving from Kaggle to Modal" in e.message for e in world.events)
    assert StateStore(tmp_path, "demo").load() == final


def test_finishing_on_kaggle_never_starts_modal(tmp_path: Path) -> None:
    world = World(tmp_path, [outcome("complete", 160)], [])
    assert world.run().phase is Phase.COMPLETE
    assert world.modal.starts == 0
    again = world.run()
    assert again.phase is Phase.COMPLETE and world.kaggle.pushes == 1
    assert "already finished" in world.events[-1].message


def test_long_queue_moves_to_modal(tmp_path: Path) -> None:
    waiting = [KernelState.QUEUED] * 10  # 10 minutes apart
    world = World(tmp_path, [waiting], [outcome("complete", 160)])
    final = world.run()
    assert final.phase is Phase.COMPLETE
    assert final.attempts[0].message == "still in Kaggle's queue after 30 minutes"


def test_a_running_kernel_is_never_given_up(tmp_path: Path) -> None:
    states = [KernelState.QUEUED, *[KernelState.RUNNING] * 20]
    world = World(tmp_path, [states], [])
    with pytest.raises(AssertionError, match="give_up never"):
        world.run()


def test_quota_and_repeated_push_failures_move_to_modal(tmp_path: Path) -> None:
    quota = World(tmp_path / "a", [KaggleError("no", kind="quota")], [outcome("complete")])
    assert platforms(quota.run()) == ["kaggle", "modal"]
    drops = [KaggleError("no", kind="network")] * 2
    network = World(tmp_path / "b", [*drops], [outcome("complete")])
    assert platforms(network.run()) == ["kaggle", "kaggle", "modal"]


def test_problems_the_user_must_fix_are_raised_and_can_be_continued(tmp_path: Path) -> None:
    world = World(tmp_path, [KaggleError("401", kind="auth"), outcome("complete")], [])
    with pytest.raises(KaggleError):
        world.run()
    assert world.run(only_resume=True).phase is Phase.COMPLETE
    assert world.modal.checks == 1  # not checked again when continuing


def test_modal_problem_is_found_before_kaggle_starts(tmp_path: Path) -> None:
    world = World(tmp_path, [outcome("complete")], [])
    world.modal.check_error = ModalError("add a payment method", kind="payment")
    with pytest.raises(ModalError):
        world.run()
    assert world.kaggle.pushes == 0
    assert StateStore(tmp_path, "demo").load() is None


def test_kaggle_can_be_turned_off(tmp_path: Path) -> None:
    world = World(tmp_path, [], [outcome("complete")], kaggle={"enabled": False})
    assert platforms(world.run()) == ["modal"]


def test_long_runs_take_several_modal_calls_as_long_as_they_progress(tmp_path: Path) -> None:
    calls = [outcome("handoff", 100), outcome("handoff", 200), outcome("handoff", 200)]
    world = World(tmp_path, [outcome("handoff", 50)], calls)
    final = world.run()
    assert final.phase is Phase.FAILED
    assert "no further than before" in final.reason
    assert world.modal.starts == 3


def test_spending_cap_then_continue_on_modal(tmp_path: Path) -> None:
    cap = ModalError("the cap is used up", kind="spend_cap")
    world = World(tmp_path, [outcome("handoff", 5)], [outcome("cap_reached", 9), cap,
                                                       outcome("complete")])  # fmt: skip
    assert world.run().phase is Phase.CAPPED
    assert world.run().phase is Phase.CAPPED  # still no money
    final = world.run()  # cap raised
    assert final.phase is Phase.COMPLETE
    assert world.kaggle.pushes == 1  # it does not go back to Kaggle


def test_user_error_stops_and_a_new_run_starts_on_kaggle_again(tmp_path: Path) -> None:
    world = World(tmp_path, [outcome("user_error"), outcome("complete")], [])
    assert world.run().phase is Phase.FAILED
    assert world.run().phase is Phase.COMPLETE
    assert world.kaggle.pushes == 2


def test_controller_dies_and_resume_follows_the_same_attempt(tmp_path: Path) -> None:
    world = World(tmp_path, [outcome("handoff", 5)], [KeyboardInterrupt(), outcome("complete")])
    with pytest.raises(KeyboardInterrupt):
        world.run()
    final = world.run(only_resume=True)
    assert final.phase is Phase.COMPLETE
    assert world.modal.starts == 1 and world.modal.found == ["fc-1"]
    assert world.kaggle.pushes == 1


def test_resume_needs_a_run(tmp_path: Path) -> None:
    with pytest.raises(ControllerError, match="has not been started"):
        World(tmp_path, [], []).run(only_resume=True)


def test_stop_during_training_and_in_the_queue(tmp_path: Path) -> None:
    world = World(tmp_path / "a", [outcome("handoff", 5)], [])
    push = world.kaggle.push

    def push_then_stop(folder: Path, kernel_id: str) -> Any:
        run = push(folder, kernel_id)
        request_stop(world.storage, "demo")
        return run

    world.kaggle.push = push_then_stop
    assert world.run().phase is Phase.STOPPED

    queued = World(tmp_path / "b", [[KernelState.QUEUED] * 9], [])
    push_queued = queued.kaggle.push

    def push_queued_then_stop(folder: Path, kernel_id: str) -> Any:
        run = push_queued(folder, kernel_id)
        request_stop(queued.storage, "demo")
        return run

    queued.kaggle.push = push_queued_then_stop
    final = queued.run()
    assert final.phase is Phase.STOPPED
    assert "before Kaggle started" in final.reason
