"""The Modal calls made for a run, and what they cost.

A run can take several Modal calls (each lasts at most 24 hours), and the
spending cap covers all of them together, so k2m keeps a small file per run,
``.k2m/modal/<run_name>/calls.json``. It is written right after a call starts,
so ``k2m modal attach``, ``status`` and ``stop`` work after the terminal that
started the call is gone.

A call whose length is not known yet counts as its full budget. That can only
overestimate, so the cap still holds if k2m never learns how the call ended.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from k2m.errors import ModalError
from k2m.utils.files import atomic_write_bytes


class CallRecord(BaseModel):
    """One Modal call.

    Attributes:
        call_id: Modal's ID, ``fc-...``.
        app_name: The deployed app it belongs to.
        launched_unix: When it was started, by this computer's clock.
        budget_seconds: How long it may run.
        usd_per_second: Estimated price.
        limited_by: ``spend_cap`` or ``time_budget`` (see
            :class:`~k2m.modal_runner.cost.CallBudget`).
        seconds: How long it ran, or ``None`` while unknown.
    """

    model_config = ConfigDict(extra="ignore")

    call_id: str
    app_name: str
    launched_unix: float
    budget_seconds: float
    usd_per_second: float
    limited_by: str = "time_budget"
    seconds: float | None = None

    @property
    def usd(self) -> float:
        """Estimated cost; the full budget while the length is unknown."""
        seconds = self.budget_seconds if self.seconds is None else self.seconds
        return seconds * self.usd_per_second


_RECORDS = TypeAdapter(list[CallRecord])


class Ledger:
    """The calls of one run, kept in a JSON file.

    Args:
        path: The file; created on the first :meth:`add`.

    Raises:
        ModalError: If the file exists but cannot be read. k2m does not guess,
            since guessing "nothing spent" could break the spending cap.
    """

    def __init__(self, path: Path) -> None:
        """Load the calls recorded so far."""
        self.path = path
        self.calls: list[CallRecord] = []
        if path.is_file():
            try:
                self.calls = _RECORDS.validate_json(path.read_bytes())
            except (OSError, ValidationError) as exc:
                raise ModalError(
                    f"cannot read {path}, which records what this run has spent on Modal",
                    hint="Check the run's cost on modal.com, then delete the file to start "
                    "counting from zero.",
                ) from exc

    @property
    def last(self) -> CallRecord | None:
        """The newest call, if any."""
        return self.calls[-1] if self.calls else None

    @property
    def spent_usd(self) -> float:
        """Estimated cost of all calls so far."""
        return sum(call.usd for call in self.calls)

    def add(self, call: CallRecord) -> None:
        """Record a call that was just started."""
        self.calls.append(call)
        self._write()

    def finish(self, call_id: str, seconds: float) -> None:
        """Record how long a call ran."""
        for call in self.calls:
            if call.call_id == call_id:
                call.seconds = max(0.0, seconds)
        self._write()

    def _write(self) -> None:
        """Save the calls, replacing the file in one step."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(self.path, _RECORDS.dump_json(self.calls, indent=2) + b"\n")
