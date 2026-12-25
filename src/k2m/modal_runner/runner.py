"""Run a ``k2m.yaml`` on Modal: check, deploy, start, follow, and decide the outcome.

:class:`ModalRunner` is the Modal counterpart of
:class:`k2m.kaggle.runner.KaggleRunner`. A run that Kaggle handed off needs
nothing special here: the checkpoints are under the same run name in the same
storage, so the ``Session`` resumes from them.

1. **Check**: storage can be reached from Modal, the GPU's price is known, no
   earlier call of this run is still going, and the spending cap has room.
2. **Data**: copy it to a Volume if this version is not there yet.
3. **Pack** the project, exactly as for Kaggle (ADR-0007).
4. **Deploy** the app and **start** the call, detached (ADR-0008).
5. **Follow** it until it ends, reading progress from the heartbeat.
6. **Decide** the outcome from the marker and the newest checkpoint (ADR-0002).
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from k2m.config.models import K2mConfig
from k2m.errors import K2mError, ModalError
from k2m.exitcodes import ExitCode
from k2m.kaggle.cli import KaggleCli
from k2m.kaggle.package import Bundle, build_bundle, build_launch
from k2m.modal_runner import remote
from k2m.modal_runner.cost import CallBudget, describe_gpu, format_usd, plan_call
from k2m.modal_runner.data_sync import data_volume_name, local_data, sync_folder
from k2m.modal_runner.launcher import CallEnd, Launcher
from k2m.modal_runner.ledger import CallRecord, Ledger
from k2m.modal_runner.sdk import load_sdk
from k2m.runs import (
    Event,
    Outcome,
    OutcomeKind,
    choose_marker,
    outcome_from_marker,
    read_run_state,
)
from k2m.runtime.heartbeat import read_step
from k2m.runtime.marker import RunMarker
from k2m.runtime.owner import claim, new_attempt_id
from k2m.storage.base import Storage
from k2m.storage.factory import make_storage

logger = logging.getLogger(__name__)

#: Working folder, relative to the project folder.
WORK_DIR = Path(".k2m") / "modal"


@dataclass(frozen=True)
class Prepared:
    """A run that is checked and packed, but not started.

    Attributes:
        launch: Settings for the function on Modal, without the launch time.
        bundle: The packed project.
        budget: How long the call may run and what it may cost.
        data_volume: The Volume with the training data, if any.
        secrets: Tokens the container needs.
    """

    launch: dict[str, Any]
    bundle: Bundle
    budget: CallBudget
    data_volume: Any | None
    secrets: dict[str, str]


@dataclass(frozen=True)
class Progress:
    """What is known about a running call.

    Attributes:
        step: Last step in the heartbeat, if there is one from this call.
        seconds: Seconds since launch.
        usd: Estimated cost of the run so far, all calls together.
        cap_usd: The spending cap.
    """

    step: int | None
    seconds: float
    usd: float
    cap_usd: float


@dataclass
class ModalRun:
    """A Modal call and, once it ended, its result.

    Attributes:
        call: The ledger's record of the call.
        url: The call's page on modal.com, if known.
        end: How the call ended.
        outcome: What that means for the run.
    """

    call: CallRecord
    url: str | None = None
    end: CallEnd | None = None
    outcome: Outcome | None = None


def decide_modal_outcome(
    end: CallEnd, marker: RunMarker | None, latest_step: int | None, *, limited_by: str
) -> Outcome:
    """Apply ADR-0002 to a finished Modal call.

    Args:
        end: How the call ended.
        marker: This run's marker (:func:`k2m.runs.choose_marker`), if any.
        latest_step: Step of the newest checkpoint written during the call, if any.
        limited_by: What set the call's budget: ``spend_cap`` or ``time_budget``.
    """
    if marker is not None:
        outcome = outcome_from_marker(marker, latest_step)
        if marker.exit_code == ExitCode.BUDGET_REACHED and limited_by == "spend_cap":
            step = outcome.resume_step
            saved = f"saved at step {step}; " if step is not None else ""
            return Outcome(
                OutcomeKind.CAP_REACHED,
                ExitCode.BUDGET_REACHED,
                f"spending cap reached; {saved}raise modal.spend_cap_usd to continue",
                step,
            )
        return outcome
    if latest_step is not None:
        return Outcome(
            OutcomeKind.HANDOFF,
            ExitCode.BUDGET_REACHED,
            f"{end.message}; continue from the checkpoint at step {latest_step}",
            latest_step,
        )
    return Outcome(
        OutcomeKind.K2M_ERROR,
        ExitCode.K2M_ERROR,
        f"{end.message}, before it wrote a marker or a checkpoint",
        retryable=True,
    )


class ModalRunner:
    """Run one config on Modal.

    Args:
        config: The loaded ``k2m.yaml``.
        config_path: Its path; its folder is the project folder.
        sdk: The ``modal`` package; imported on first use if not given.
        storage: Checkpoint storage, to read the marker, heartbeat and newest
            checkpoint; created from the config if not given.
        environ: Environment variables, for ``HF_TOKEN``.
        on_event: Receives progress events.
        make_cli: Creates the Kaggle CLI, only needed to download
            ``data.kaggle_dataset``.
        poll: Seconds between checks.
        sleep: Waits between checks; tests pass a fake.
        clock: The current time; tests pass a fake.
        show_build: Show Modal's image build log.
    """

    def __init__(
        self,
        config: K2mConfig,
        config_path: Path,
        *,
        sdk: Any | None = None,
        storage: Storage | None = None,
        environ: Mapping[str, str] | None = None,
        on_event: Callable[[Event], None] | None = None,
        make_cli: Callable[[], KaggleCli] = KaggleCli,
        poll: float = 10.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        show_build: bool = False,
    ) -> None:
        """Store the settings; nothing is contacted yet."""
        self.config = config
        self.config_path = config_path.resolve()
        self.project_dir = self.config_path.parent
        self.work_dir = self.project_dir / WORK_DIR / config.run_name
        self.sdk = sdk if sdk is not None else load_sdk()
        self.launcher = Launcher(self.sdk, config)
        self.ledger = Ledger(self.work_dir / "calls.json")
        self._storage = storage
        self.environ = os.environ if environ is None else environ
        self.on_event = on_event or (lambda event: None)
        self.make_cli = make_cli
        self.poll = poll
        self.sleep = sleep
        self.clock = clock
        self.show_build = show_build

    def _emit(self, kind: str, message: str, state: str | None = None) -> None:
        """Send an event to ``on_event`` and the log."""
        logger.info(message)
        self.on_event(Event(kind, message, state))

    @property
    def storage(self) -> Storage:
        """Checkpoint storage, connected on first use."""
        if self._storage is None:
            self._storage = make_storage(self.config.storage, environ=self.environ)
        return self._storage

    # -------------------------------------------------------------- start
    def prepare(self, *, with_data: bool = True) -> Prepared:
        """Check everything, copy the data and pack the project, without starting anything.

        Args:
            with_data: Copy the training data; ``False`` for a check only.

        Raises:
            K2mError: The first problem found, with a hint.
        """
        config = self.config
        if config.storage.backend == "local":
            raise ModalError(
                "storage.backend 'local' is a folder on your machine, which Modal cannot reach",
                hint="Use backend: modal_volume (or hf_hub) for runs on Modal.",
            )
        secrets = self._secrets()
        self._settle_last_call()
        budget = plan_call(config.modal, self.ledger.spent_usd)
        self._emit(
            "step",
            f"budget: {_duration(budget.seconds)} on {describe_gpu(config.modal.gpu)}, about "
            f"${budget.usd_per_second * 3600:.2f}/h, at most ${budget.max_usd:.2f} "
            f"({format_usd(budget.spent_usd)} of ${budget.cap_usd:g} spent)",
        )

        data_volume, data_dir = None, None
        folder = local_data(config, self.project_dir, self.make_cli) if with_data else None
        if folder is not None:
            name = data_volume_name(config.run_name)
            data_volume = self.sdk.Volume.from_name(name, create_if_missing=True)
            digest, action = sync_folder(data_volume, folder)
            data_dir = f"{remote.DATA_MOUNT}/{digest}"
            self._emit("step", f"data: Volume {name} ({action})")

        bundle = build_bundle(self.project_dir)
        launch = build_launch(config, self.config_path, data_dataset=None, needs_secrets=False)
        launch["data_dir"] = data_dir
        if config.storage.backend == "modal_volume":
            launch["ckpt_mount"] = remote.CKPT_MOUNT
        self._emit(
            "step",
            f"packed {len(bundle.files)} files ({len(bundle.data) / 1024:.0f} KB, "
            f"sha256 {bundle.sha256[:12]})",
        )
        return Prepared(launch, bundle, budget, data_volume, secrets)

    def _secrets(self) -> dict[str, str]:
        """Tokens the container needs for storage. A mounted Volume needs none."""
        if self.config.storage.backend != "hf_hub":
            return {}
        token = self.environ.get("HF_TOKEN")
        if not token:
            raise ModalError(
                "HF_TOKEN is not set, so the run on Modal could not reach your Hugging Face "
                "repository",
                hint="Create a token with write access at huggingface.co/settings/tokens and "
                "export HF_TOKEN in this terminal.",
                kind="auth",
            )
        return {"HF_TOKEN": token}

    def _settle_last_call(self) -> None:
        """Make sure no earlier call is running, and record what it cost.

        Raises:
            ModalError: ``already_running``, because two calls would write the same
                checkpoints.
        """
        last = self.ledger.last
        if last is None or last.seconds is not None:
            return
        end = self.launcher.poll(last.call_id)
        if end is None:
            raise ModalError(
                f"this run already has a call going on Modal ({last.call_id})",
                hint="Follow it with `k2m modal attach`, or stop it with `k2m modal stop`.",
                kind="already_running",
            )
        self.ledger.finish(
            last.call_id, last.budget_seconds if end.seconds is None else end.seconds
        )

    def check(self) -> None:
        """Find out now whether this run could start on Modal, without starting it.

        Does everything :meth:`prepare` and :meth:`start` do except copying the data
        and starting the call. Deploying is the real test: Modal only then says that
        a payment method is missing or a package cannot be installed. It also builds
        the image, so a later handoff starts within seconds.

        Raises:
            K2mError: The first problem found, with a hint.
        """
        self._deploy(self.prepare(with_data=False))
        self._emit("step", "Modal is ready to take over")

    def _deploy(self, prepared: Prepared) -> Any:
        """Create or update the run's app and return its function."""
        self._emit("info", "building the image if needed (the first time takes a few minutes)")
        requirements = prepared.launch["requirements"]
        return self.launcher.deploy(
            packages=[str(p) for p in prepared.launch["packages"]],
            requirements=self.project_dir / requirements if requirements else None,
            budget_seconds=prepared.budget.seconds,
            data_volume=prepared.data_volume,
            secrets=prepared.secrets,
            show_build=self.show_build,
        )

    def start(self, prepared: Prepared) -> ModalRun:
        """Deploy the app, take the run over (:mod:`k2m.runtime.owner`) and start the call."""
        function = self._deploy(prepared)
        attempt_id = new_attempt_id()
        claim(self.storage, self.config.run_name, attempt_id, "modal")
        now = self.clock()
        launch = {
            **prepared.launch,
            "attempt_id": attempt_id,
            "launched_unix": now,
            "deadline_unix": now + prepared.budget.seconds,
        }
        call_id = self.launcher.spawn(function, launch, prepared.bundle.encoded())
        call = CallRecord(
            call_id=call_id,
            app_name=self.launcher.name,
            launched_unix=now,
            budget_seconds=prepared.budget.seconds,
            usd_per_second=prepared.budget.usd_per_second,
            limited_by=prepared.budget.limited_by,
        )
        self.ledger.add(call)
        url = self.launcher.dashboard_url(call_id)
        self._emit(
            "step", f"started {self.launcher.name} ({call_id})" + (f": {url}" if url else "")
        )
        return ModalRun(call, url)

    # ------------------------------------------------------------- follow
    def last_run(self) -> ModalRun:
        """The run's newest call, to follow or stop it from a new terminal.

        Raises:
            ModalError: ``not_found`` if this run was never started on Modal.
        """
        last = self.ledger.last
        if last is None:
            raise ModalError(
                f"run {self.config.run_name!r} has not been started on Modal from this folder",
                hint="Start it with: k2m modal run",
                kind="not_found",
            )
        return ModalRun(last, self.launcher.dashboard_url(last.call_id))

    def find_run(self, call_id: str) -> ModalRun:
        """A call of this run by its ID, to follow it again.

        Raises:
            ModalError: ``not_found`` if the ledger does not have it.
        """
        for call in self.ledger.calls:
            if call.call_id == call_id:
                return ModalRun(call, self.launcher.dashboard_url(call_id))
        raise ModalError(
            f"{self.ledger.path} does not know the Modal call {call_id}", kind="not_found"
        )

    def progress(self, run: ModalRun) -> Progress:
        """The call's latest step and estimated cost; never raises."""
        now = self.clock()
        others = sum(c.usd for c in self.ledger.calls if c.call_id != run.call.call_id)
        seconds = max(0.0, now - run.call.launched_unix)
        return Progress(
            step=self._step(run.call.launched_unix),
            seconds=seconds,
            usd=others + min(seconds, run.call.budget_seconds) * run.call.usd_per_second,
            cap_usd=self.config.modal.spend_cap_usd,
        )

    def _step(self, since_unix: float) -> int | None:
        """The latest step in the heartbeat, or ``None`` if storage cannot say."""
        try:
            return read_step(self.storage, self.config.run_name, since_unix)
        except (K2mError, ImportError):
            return None

    def wait(
        self,
        run: ModalRun,
        *,
        on_progress: Callable[[Progress], None] | None = None,
        max_failures: int = 30,
    ) -> ModalRun:
        """Follow the call until it ends, then decide the outcome.

        Args:
            run: From :meth:`start` or :meth:`last_run`.
            on_progress: Called after every check (for a live display).
            max_failures: Failed checks in a row before giving up. The call goes
                on without k2m, so this is generous.
        """
        self._emit("state", "Modal: running", "running")
        failures = 0
        while True:
            try:
                end = self.launcher.poll(run.call.call_id)
                failures = 0
            except ModalError as exc:
                failures += 1
                if exc.kind != "network" or failures >= max_failures:
                    raise
                end = None
            if end is not None:
                self._emit("state", "Modal: stopped", "stopped")
                return self.collect(run, end)
            if on_progress is not None:
                on_progress(self.progress(run))
            self.sleep(self.poll)

    def collect(self, run: ModalRun, end: CallEnd) -> ModalRun:
        """Record what the call cost and decide its outcome."""
        run.end = end
        call = run.call
        if call.seconds is None:
            # Without a result, charge the time that passed, up to Modal's own limit.
            passed = min(max(0.0, self.clock() - call.launched_unix), call.budget_seconds)
            self.ledger.finish(call.call_id, end.seconds if end.seconds is not None else passed)
        since = end.started_unix if end.started_unix is not None else call.launched_unix
        try:
            stored, latest_step = read_run_state(
                self.storage, self.config.run_name, self.work_dir / "scratch", since
            )
        except (K2mError, ImportError, OSError) as exc:
            detail = exc.message if isinstance(exc, K2mError) else str(exc)
            self._emit("warning", f"could not read checkpoint storage: {detail}")
            stored, latest_step = None, None
        returned = None
        if end.exit_code is not None:
            returned = RunMarker(
                exit_code=end.exit_code, reason="returned", platform="modal", message=end.message
            )
        marker = choose_marker(returned, stored, since)
        run.outcome = decide_modal_outcome(end, marker, latest_step, limited_by=call.limited_by)
        return run

    def stop(self, run: ModalRun) -> None:
        """Ask the call to save a checkpoint and stop."""
        self.launcher.cancel(run.call.call_id)

    def run(self) -> ModalRun:
        """Prepare, start and follow the run to its outcome."""
        return self.wait(self.start(self.prepare()))


def _duration(seconds: float) -> str:
    """Seconds as a short text.

    Example:
        >>> _duration(45), _duration(600), _duration(84600)
        ('45 s', '10 min', '23.5 h')
    """
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 2 * 3600:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"
