"""Run a ``k2m.yaml`` on Kaggle: check, pack, push, follow, and decide the outcome.

:class:`KaggleRunner` does everything a Kaggle run needs, in order:

1. **Check** before uploading anything: Kaggle is enabled, storage can be
   reached from Kaggle, credentials and username exist, the token works, and
   the secrets dataset exists.
2. **Data**: upload ``data.local_path`` if it changed (:mod:`k2m.kaggle.dataset`).
3. **Pack** the project and k2m into one kernel script (:mod:`k2m.kaggle.package`).
4. **Push** it as a new kernel version (:mod:`k2m.kaggle.kernel`).
5. **Follow** its status until it stops (:mod:`k2m.kaggle.status`).
6. **Collect** the output and log, read the marker from the output and from
   storage, find the newest checkpoint, and **decide** the outcome (ADR-0002).

Progress is reported as :class:`Event` objects to an ``on_event`` callback, so
the CLI can show it live and tests can check it. Working files go to
``.k2m/kaggle/<run_name>/`` next to ``k2m.yaml``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from k2m.config.models import K2mConfig
from k2m.errors import K2mError, KaggleError
from k2m.kaggle.auth import check_access, find_credentials, find_username
from k2m.kaggle.cli import KaggleCli
from k2m.kaggle.dataset import sync_data
from k2m.kaggle.kernel import PushResult, kaggle_timeout, push
from k2m.kaggle.metadata import build_metadata
from k2m.kaggle.output import download_output, read_log, read_output_marker
from k2m.kaggle.package import build_bundle, build_launch, kernel_script, write_kernel_folder
from k2m.kaggle.secrets import check_secrets_dataset, needed_secrets, secrets_ref
from k2m.kaggle.status import (
    KernelState,
    Outcome,
    choose_marker,
    decide_outcome,
    describe,
    wait_until_stopped,
)
from k2m.runs import Event, read_run_state
from k2m.runtime.marker import RunMarker
from k2m.runtime.owner import claim, new_attempt_id
from k2m.storage.base import Storage
from k2m.storage.factory import make_storage

__all__ = ["Event", "KaggleRun", "KaggleRunner"]

logger = logging.getLogger(__name__)

#: Working folder, relative to the project folder.
WORK_DIR = Path(".k2m") / "kaggle"


@dataclass
class KaggleRun:
    """Everything known about a Kaggle run.

    Attributes:
        kernel_id: ``owner/slug``.
        version: Kernel version, if Kaggle reported it.
        url: Kernel page, if Kaggle reported it.
        pushed_unix: When the push started (anything written later belongs to this run).
        state: Kaggle's final state, once stopped.
        outcome: How the run ended, once decided.
        output_dir: Where the output was downloaded.
        log: The run's log lines, without Kaggle's trailing noise.
    """

    kernel_id: str
    version: int | None
    url: str | None
    pushed_unix: float
    state: KernelState | None = None
    outcome: Outcome | None = None
    output_dir: Path | None = None
    log: list[str] = field(default_factory=list)


class KaggleRunner:
    """Run one config on Kaggle.

    Args:
        config: The loaded ``k2m.yaml``.
        config_path: Its path; its folder is the project folder.
        cli: The Kaggle CLI; created on first use if not given.
        storage: Checkpoint storage, used to read the marker and newest
            checkpoint after the run; created from the config if not given.
        environ: Environment variables for credential lookup.
        home: Home folder for credential lookup.
        on_event: Receives progress events.
        poll: Seconds between status checks.
        sleep: Waits between checks; tests pass a fake.
        clock: The current time; tests pass a fake.
    """

    def __init__(
        self,
        config: K2mConfig,
        config_path: Path,
        *,
        cli: KaggleCli | None = None,
        storage: Storage | None = None,
        environ: Mapping[str, str] | None = None,
        home: Path | None = None,
        on_event: Callable[[Event], None] | None = None,
        poll: float = 15.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Store the settings; nothing is contacted until :meth:`run` or :meth:`prepare`."""
        self.config = config
        self.config_path = config_path.resolve()
        self.project_dir = self.config_path.parent
        self.work_dir = self.project_dir / WORK_DIR / config.run_name
        self._cli = cli
        self._storage = storage
        self.environ = environ
        self.home = home
        self.on_event = on_event or (lambda event: None)
        self.poll = poll
        self.sleep = sleep
        self.clock = clock
        self.attempt_id = ""
        self.username: str | None = None

    # ------------------------------------------------------------ helpers
    @property
    def cli(self) -> KaggleCli:
        """The Kaggle CLI, created on first use."""
        if self._cli is None:
            self._cli = KaggleCli()
        return self._cli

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

    # -------------------------------------------------------------- steps
    def prepare(self) -> tuple[Path, str]:
        """Check everything and write the kernel folder, without pushing.

        Returns:
            ``(kernel folder, kernel id)``.

        Raises:
            K2mError: The first problem found, with a hint.
        """
        config = self.config
        if not config.kaggle.enabled:
            raise KaggleError(
                "kaggle.enabled is false in k2m.yaml",
                hint="Set kaggle.enabled: true to run on Kaggle.",
            )
        needed = needed_secrets(config.storage)
        credentials = find_credentials(self.environ, self.home)
        self.username = username = find_username(config.kaggle.username, self.environ, self.home)
        self._emit("step", f"Kaggle credentials: {credentials.source}, account {username}")
        check_access(self.cli)
        if needed:
            check_secrets_dataset(self.cli, username)
            self._emit("step", f"storage token: {secrets_ref(username)} ({', '.join(needed)})")

        data_ref, action = sync_data(self.cli, config, self.project_dir, username)
        if data_ref is not None:
            self._emit("step", f"data: {data_ref} ({action})")

        bundle = build_bundle(self.project_dir)
        launch = build_launch(
            config, self.config_path, data_dataset=data_ref, needs_secrets=bool(needed)
        )
        self.attempt_id = launch["attempt_id"] = new_attempt_id()
        self._emit(
            "step",
            f"packed {len(bundle.files)} files ({len(bundle.data) / 1024:.0f} KB, "
            f"sha256 {bundle.sha256[:12]})",
        )
        sources = [ref for ref in (data_ref, secrets_ref(username) if needed else None) if ref]
        metadata = build_metadata(
            username,
            config.run_name,
            gpu=config.kaggle.accelerator == "gpu",
            dataset_sources=sources,
        )
        folder = write_kernel_folder(
            self.work_dir / "kernel", kernel_script(launch, bundle), metadata
        )
        return folder, str(metadata["id"])

    def push(self, folder: Path, kernel_id: str) -> KaggleRun:
        """Take the run over (:mod:`k2m.runtime.owner`), then push the kernel and start it."""
        claim(self.storage, self.config.run_name, self.attempt_id, "kaggle")
        # Taken before the push: markers and checkpoints written after this moment
        # belong to this run (the kernel cannot start before it is pushed).
        started = self.clock()
        result: PushResult = push(
            self.cli,
            folder,
            kernel_id,
            gpu=self.config.kaggle.accelerator == "gpu",
            timeout_seconds=kaggle_timeout(self.config.kaggle.time_budget_hours),
        )
        run = KaggleRun(kernel_id, result.version, result.url, started)
        version = f" version {result.version}" if result.version else ""
        where = f": {result.url}" if result.url else ""
        self._emit("step", f"pushed {kernel_id}{version}{where}")
        return run

    def wait(
        self,
        run: KaggleRun,
        *,
        on_tick: Callable[[KernelState], None] | None = None,
        give_up: Callable[[KernelState], bool] | None = None,
    ) -> KaggleRun:
        """Follow the run until it stops, then collect its output and decide the outcome.

        Args:
            run: From :meth:`push`.
            on_tick: Called with the state after every check.
            give_up: See :func:`~k2m.kaggle.status.wait_until_stopped`. If it ends
                the wait, the run is returned without an outcome.
        """
        run.state = wait_until_stopped(
            self.cli,
            run.kernel_id,
            poll=self.poll,
            on_change=lambda state: self._emit("state", f"Kaggle: {describe(state)}", state.value),
            on_tick=on_tick,
            sleep=self.sleep,
            give_up=give_up,
        )
        return self.collect(run) if run.state.stopped else run

    def collect(self, run: KaggleRun) -> KaggleRun:
        """Download output, read markers and checkpoints, and decide the outcome."""
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(run.pushed_unix))
        destination = self.work_dir / f"output-v{run.version or 0}-{stamp}"
        try:
            run.output_dir = download_output(self.cli, run.kernel_id, destination)
            run.log = read_log(destination)
            output_marker = read_output_marker(destination)
        except KaggleError as exc:
            self._emit("warning", f"could not download the run's output: {exc.message}")
            output_marker = None
        storage_marker, latest_step = self._read_storage(run.pushed_unix)
        marker = choose_marker(output_marker, storage_marker, run.pushed_unix)
        run.outcome = decide_outcome(run.state or KernelState.UNKNOWN, marker, latest_step)
        return run

    def run(self, *, wait: bool = True) -> KaggleRun:
        """Prepare, push and (unless ``wait`` is false) follow the run to its outcome."""
        folder, kernel_id = self.prepare()
        run = self.push(folder, kernel_id)
        return self.wait(run) if wait else run

    def _read_storage(self, since_unix: float) -> tuple[RunMarker | None, int | None]:
        """The marker in storage and the newest checkpoint step written since ``since_unix``.

        Storage problems are reported as warnings: the outcome can still come
        from the marker in the downloaded output.
        """
        try:
            return read_run_state(
                self.storage, self.config.run_name, self.work_dir / "scratch", since_unix
            )
        except (K2mError, ImportError, OSError) as exc:
            message = exc.message if isinstance(exc, K2mError) else str(exc)
            self._emit("warning", f"could not read checkpoint storage: {message}")
            return None, None
