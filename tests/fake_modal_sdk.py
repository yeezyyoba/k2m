"""A stand-in for the ``modal`` package, for the Modal runner's tests.

It records what k2m deploys and spawns. Results are scripted: each poll of a
call takes the next item of ``results``, which is a return value, an exception
to raise, or ``PENDING``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

from tests.fake_modal import FakeVolume

PENDING = object()


class TimeoutError(Exception):
    """Same name as ``modal.exception.TimeoutError``: no result yet."""


class FunctionTimeoutError(TimeoutError):
    """Modal's own time limit ended the call."""


class OutputExpiredError(TimeoutError):
    """The result is too old."""


class RemoteError(Exception):
    """The container died."""


class AuthError(Exception):
    """Not signed in."""


class ServiceError(Exception):
    """Modal cannot be reached for a moment."""


class InputCancellation(BaseException):
    """The call was cancelled."""


class FakeImage:
    """Records the steps that build the image."""

    def __init__(self, steps: tuple[Any, ...] = ()) -> None:
        """Start from the given steps."""
        self.steps = steps

    def __getattr__(self, name: str) -> Callable[..., FakeImage]:
        """Any method adds a step."""
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *args, **kwargs: FakeImage((*self.steps, (name, args, kwargs)))


class FakeModal:
    """The parts of ``modal`` that k2m uses.

    Attributes:
        results: What polling a call returns, in order; the last item repeats.
        deployed: Options of each deployed function.
        spawned: Arguments of each spawned call.
        volumes: Volumes by name.
        cancelled: IDs of cancelled calls.
        deploy_errors: Exceptions for upcoming deploys.
    """

    def __init__(self, *results: Any) -> None:
        """Script the poll results."""
        self.results = list(results)
        self.deployed: list[dict[str, Any]] = []
        self.spawned: list[tuple[dict[str, Any], str]] = []
        self.volumes: dict[str, FakeVolume] = {}
        self.cancelled: list[str] = []
        self.deploy_errors: list[Exception] = []
        self.build_shown = 0
        sdk = self

        class App:
            """Records one function and deploys it."""

            def __init__(self, name: str, *, include_source: bool) -> None:
                self.name = name
                self.options: dict[str, Any] = {}

            def function(self, **options: Any) -> Callable[[Any], None]:
                def register(function: Any) -> None:
                    self.options = {**options, "app": self.name, "function": function}

                return register

            def deploy(self) -> None:
                if sdk.deploy_errors:
                    raise sdk.deploy_errors.pop(0)
                sdk.deployed.append(self.options)

        self.App = App
        self.Image = SimpleNamespace(debian_slim=lambda **kw: FakeImage((("debian_slim", (), kw),)))
        self.Secret = SimpleNamespace(from_dict=lambda values: dict(values))
        self.Volume = SimpleNamespace(from_name=self._volume)
        self.Function = SimpleNamespace(from_name=self._function)
        self.FunctionCall = SimpleNamespace(from_id=self._call)

    def _volume(self, name: str, create_if_missing: bool = False) -> FakeVolume:
        volume = self.volumes.setdefault(name, FakeVolume())
        volume.read_only = lambda: ("read-only", name)  # type: ignore[attr-defined]
        return volume

    def _function(self, app: str, name: str) -> SimpleNamespace:
        def spawn(launch: dict[str, Any], bundle: str) -> SimpleNamespace:
            self.spawned.append((launch, bundle))
            return SimpleNamespace(object_id=f"fc-{len(self.spawned)}")

        return SimpleNamespace(spawn=spawn)

    def _call(self, call_id: str) -> SimpleNamespace:
        def get(timeout: float | None = None) -> Any:
            assert timeout == 0
            result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
            if result is PENDING:
                raise TimeoutError
            if isinstance(result, BaseException):
                raise result
            return result

        return SimpleNamespace(
            get=get,
            cancel=lambda: self.cancelled.append(call_id),
            get_dashboard_url=lambda: f"https://modal.com/id/{call_id}",
        )

    @contextlib.contextmanager
    def enable_output(self) -> Iterator[None]:
        """Count uses of the build log."""
        self.build_shown += 1
        yield
