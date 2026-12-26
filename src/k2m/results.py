"""Get a run's logs and checkpoints, and list a project's runs.

Used by ``k2m logs``, ``k2m download`` and ``k2m list``.
"""

from __future__ import annotations

import contextlib
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from k2m.ckpt.catalog import complete_checkpoints, folder_name
from k2m.ckpt.manifest import Manifest, write_manifest
from k2m.controller.state import RUNS_DIR, Attempt, ControllerError, RunState, StateStore
from k2m.errors import CheckpointError, K2mError
from k2m.kaggle.output import read_log
from k2m.kaggle.runner import WORK_DIR as KAGGLE_DIR
from k2m.modal_runner.ledger import Ledger
from k2m.modal_runner.runner import WORK_DIR as MODAL_DIR
from k2m.storage.base import Storage
from k2m.utils.files import file_sha256

#: File with only the model's weights, written by ``k2m download --model-only``.
MODEL_NAME = "model.pt"


# -------------------------------------------------------------------- list
@dataclass(frozen=True)
class RunSummary:
    """One line of ``k2m list``.

    Attributes:
        name: The run.
        state: Its saved state, or ``None`` if the file is damaged.
        usd: Estimated Modal cost, or ``None`` if unknown.
    """

    name: str
    state: RunState | None
    usd: float | None

    @property
    def step(self) -> int | None:
        """The last step k2m saw saved."""
        steps = [a.resume_step for a in self.state.attempts if a.resume_step] if self.state else []
        return max(steps, default=None)

    @property
    def updated_unix(self) -> float:
        """When the run last changed, as far as k2m knows."""
        if self.state is None:
            return 0.0
        ends = [a.ended_unix or a.started_unix for a in self.state.attempts]
        return max(ends, default=self.state.created_unix)


def list_runs(project_dir: Path) -> list[RunSummary]:
    """Every run started from a project folder, the most recently changed first."""
    found = []
    for path in (project_dir / RUNS_DIR).glob("*.json"):
        state, usd = None, None
        with contextlib.suppress(ControllerError):  # damaged: listed as unreadable
            state = StateStore(project_dir, path.stem).load()
        with contextlib.suppress(K2mError):  # damaged: cost unknown
            usd = Ledger(project_dir / MODAL_DIR / path.stem / "calls.json").spent_usd
        found.append(RunSummary(path.stem, state, usd))
    return sorted(found, key=lambda run: (-run.updated_unix, run.name))


# -------------------------------------------------------------------- logs
def pick_attempt(state: RunState, number: int | None) -> tuple[int, Attempt]:
    """An attempt by its number in ``k2m status``, or the newest one.

    Raises:
        ControllerError: If there is no such attempt.
    """
    count = len(state.attempts)
    if not count:
        raise ControllerError(f"run {state.run_name!r} has no attempts yet")
    chosen = count if number is None else number
    if not 1 <= chosen <= count:
        raise ControllerError(
            f"run {state.run_name!r} has no attempt {chosen}", hint=f"Choose 1 to {count}."
        )
    return chosen, state.attempts[chosen - 1]


def saved_log(project_dir: Path, run_name: str, attempt: Attempt) -> list[str]:
    """The log k2m downloaded when a Kaggle attempt ended; empty if it has none."""
    if attempt.platform != "kaggle":
        return []
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(attempt.started_unix))
    return read_log(project_dir / KAGGLE_DIR / run_name / f"output-v{attempt.version or 0}-{stamp}")


# ---------------------------------------------------------------- download
def find_checkpoint(storage: Storage, run_name: str, step: int | None) -> tuple[Manifest, str]:
    """The checkpoint at ``step``, or the newest one.

    Raises:
        CheckpointError: If there is none; the hint lists those that exist.
    """
    with tempfile.TemporaryDirectory(prefix="k2m-manifests-") as scratch:
        found = complete_checkpoints(storage, run_name, Path(scratch))
    if not found:
        raise CheckpointError(
            f"run {run_name!r} has no checkpoint yet",
            hint="The first one is saved after checkpoint.every_steps steps. "
            "`k2m status` shows how far the run is.",
        )
    if step is None:
        return found[-1]
    for manifest, key in found:
        if manifest.step == step:
            return manifest, key
    steps = ", ".join(str(manifest.step) for manifest, _ in found)
    raise CheckpointError(
        f"run {run_name!r} has no checkpoint at step {step}", hint=f"Stored steps: {steps}."
    )


def download_checkpoint(storage: Storage, manifest: Manifest, key: str, folder: Path) -> Path:
    """Download a checkpoint into its own folder inside ``folder`` and verify it.

    The state arrives under a temporary name and is renamed once its checksum is
    right, so an interrupted download never looks complete.

    Returns:
        The path of ``state.pt``.

    Raises:
        CheckpointError: If the file is damaged.
        StorageError: If it cannot be downloaded.
    """
    destination = folder / folder_name(manifest.step)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / manifest.state_file
    if target.is_file() and file_sha256(target) == manifest.sha256:
        return target  # already here
    partial = target.with_name(target.name + ".part")
    try:
        storage.get_file(f"{key}/{manifest.state_file}", partial)
        if file_sha256(partial) != manifest.sha256:
            raise CheckpointError(
                f"the downloaded checkpoint at step {manifest.step} is damaged",
                hint="Try again. If it stays damaged, choose an earlier one with --step.",
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    write_manifest(manifest, destination)
    return target


def extract_model(state_path: Path) -> Path:
    """Write the model's weights from a checkpoint to ``model.pt`` next to it.

    Raises:
        CheckpointError: If PyTorch is not installed here, or the file cannot be read.
    """
    try:
        import torch
    except ImportError as exc:
        raise CheckpointError(
            "separating the model's weights needs PyTorch on this computer",
            hint="Install it with `pip install torch`, or leave out --model-only: the weights "
            'are in state.pt under "model".',
        ) from exc
    from k2m.ckpt.io import load_checkpoint

    path = state_path.with_name(MODEL_NAME)
    torch.save(load_checkpoint(state_path)["model"], path)
    return path
