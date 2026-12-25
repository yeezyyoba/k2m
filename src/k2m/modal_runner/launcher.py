"""Deploy the run's Modal app, start the training call, poll it and cancel it.

Each run has one small app, ``k2m-<run_name>``, with one function
(:func:`k2m.modal_runner.remote.train`). The app is **deployed** and the call is
**spawned**, so the call belongs to Modal, not to the terminal that started it:
closing the laptop does not stop training, and any later k2m command can find the
call by its ID (ADR-0008). A deployed app with no running call costs nothing.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from k2m.config.models import MODAL_MAX_HOURS, K2mConfig
from k2m.modal_runner import remote
from k2m.modal_runner.cost import parse_gpu
from k2m.modal_runner.image import build_image
from k2m.modal_runner.sdk import call_modal, classify, error_name

#: How long after k2m's own deadline Modal stops the container.
SAFETY_NET_SECONDS = 10 * 60
#: The app's one function, :func:`k2m.modal_runner.remote.train`.
FUNCTION_NAME = "train"


def app_name(run_name: str) -> str:
    """The run's Modal app.

    Example:
        >>> app_name("mnist-demo")
        'k2m-mnist-demo'
    """
    return f"k2m-{run_name}"


def modal_timeout(budget_seconds: float) -> int:
    """Seconds for Modal's own time limit: the budget plus a margin, at most 24 hours.

    It is a safety net for a stuck time guard. Modal's stop is final, so the
    normal stop is k2m's, which saves first.

    Example:
        >>> modal_timeout(3600)
        4200
        >>> modal_timeout(23.9 * 3600)
        86400
    """
    return int(min(budget_seconds + SAFETY_NET_SECONDS, MODAL_MAX_HOURS * 3600))


@dataclass(frozen=True)
class CallEnd:
    """How a Modal call ended.

    Attributes:
        exit_code: The training script's exit code, or ``None`` if Modal stopped
            the call before it could return one.
        message: What went wrong, if anything.
        started_unix: When the container started, by Modal's clock.
        seconds: Seconds from launch to end, if known.
    """

    exit_code: int | None
    message: str = ""
    started_unix: float | None = None
    seconds: float | None = None


class Launcher:
    """Talks to Modal about one run's app and its calls.

    Args:
        sdk: The ``modal`` package.
        config: The loaded ``k2m.yaml``.
    """

    def __init__(self, sdk: Any, config: K2mConfig) -> None:
        """Store the settings; nothing is contacted yet."""
        self.sdk = sdk
        self.config = config
        self.name = app_name(config.run_name)

    def deploy(
        self,
        *,
        packages: list[str],
        requirements: Path | None,
        budget_seconds: float,
        data_volume: Any | None,
        secrets: dict[str, str],
        show_build: bool = False,
    ) -> Any:
        """Create or update the run's app.

        Args:
            packages: What k2m and the storage backend need installed.
            requirements: The project's requirements file, if any.
            budget_seconds: This call's time budget; sets Modal's own limit.
            data_volume: The Volume with the training data, if any.
            secrets: Environment variables with tokens the container needs.
            show_build: Show Modal's image build log.

        Returns:
            The deployed function, for :meth:`spawn`.

        Raises:
            ModalError: If Modal refuses or the image cannot be built.
        """
        sdk, modal_config = self.sdk, self.config.modal

        def run() -> Any:
            """Define the app and its function, and deploy it."""
            volumes: dict[str, Any] = {}
            if self.config.storage.backend == "modal_volume":
                volumes[remote.CKPT_MOUNT] = sdk.Volume.from_name(
                    self.config.storage.volume, create_if_missing=True
                )
            if data_volume is not None:
                volumes[remote.DATA_MOUNT] = data_volume.read_only()
            gpu = parse_gpu(modal_config.gpu)
            memory = int(modal_config.memory_gb * 1024)
            # k2m is added to the image explicitly, so Modal must not add it again.
            app = sdk.App(self.name, include_source=False)
            app.function(
                name=FUNCTION_NAME,
                image=build_image(
                    sdk, gpu=gpu is not None, packages=packages, requirements=requirements
                ),
                gpu=f"{gpu[0]}:{gpu[1]}" if gpu else None,
                # The same request and limit, so the cost estimate is an upper bound.
                cpu=(modal_config.cpu, modal_config.cpu),
                memory=(memory, memory),
                volumes=volumes,
                secrets=[sdk.Secret.from_dict(secrets)] if secrets else [],
                timeout=modal_timeout(budget_seconds),
                # Never two containers writing the same checkpoints, and never a warm
                # one that still sees the Volume as it was before.
                max_containers=1,
                single_use_containers=True,
            )(remote.train)
            with self._build_output(show_build):
                app.deploy()
            return sdk.Function.from_name(self.name, FUNCTION_NAME)

        # Deploying the same app twice is harmless, so dropped connections are retried.
        return call_modal(run, what="deploy the run", attempts=3)

    @contextlib.contextmanager
    def _build_output(self, show: bool) -> Iterator[None]:
        """Show Modal's build log while inside the ``with`` block, if asked."""
        if show:
            with self.sdk.enable_output():
                yield
        else:
            yield

    def spawn(self, function: Any, launch: dict[str, Any], bundle: str) -> str:
        """Start the training call and return its ID.

        Not retried: if the connection drops after Modal accepted the call, a
        second one would cost money twice.
        """
        call = call_modal(
            lambda: function.spawn(launch, bundle), what="start the training call", attempts=1
        )
        return str(call.object_id)

    def poll(self, call_id: str) -> CallEnd | None:
        """Whether a call has ended, and how.

        Returns:
            ``None`` while it is waiting or running.

        Raises:
            ModalError: ``network`` if Modal cannot be reached (the call goes on).
        """
        try:
            result = self.sdk.FunctionCall.from_id(call_id).get(timeout=0)
        except BaseException as exc:
            name = error_name(exc)
            if name == "TimeoutError":  # Modal's or Python's: no result yet
                return None
            if name == "InputCancellation":
                return CallEnd(None, "the call was cancelled")
            if not isinstance(exc, Exception):
                raise
            error = classify(exc, "check the training call")
            if error.kind in ("network", "auth"):
                raise error from exc
            if name == "FunctionTimeoutError":
                return CallEnd(None, "Modal's own time limit ended the call")
            if name == "OutputExpiredError":
                return CallEnd(None, "the call ended more than a week ago, so its result is gone")
            return CallEnd(None, f"Modal ended the call: {str(exc).strip() or name}")
        return CallEnd(
            exit_code=int(result["exit_code"]),
            message=str(result.get("message", "")),
            started_unix=result.get("started_unix"),
            seconds=result.get("seconds"),
        )

    def cancel(self, call_id: str) -> None:
        """Ask a call to stop. Training saves a checkpoint first (exit code 76)."""
        call_modal(
            lambda: self.sdk.FunctionCall.from_id(call_id).cancel(), what="stop the training call"
        )

    def dashboard_url(self, call_id: str) -> str | None:
        """The call's page on modal.com, or ``None`` if Modal cannot say."""
        try:
            return str(self.sdk.FunctionCall.from_id(call_id).get_dashboard_url())
        except Exception:
            return None
