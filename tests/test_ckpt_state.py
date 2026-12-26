"""Tests for k2m.ckpt.state: resuming must continue training exactly."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from k2m.ckpt.state import (
    STATE_SCHEMA,
    capture_rng,
    capture_state,
    restore_rng,
    restore_state,
    unwrap_model,
)


class TinyNet(nn.Module):
    """Small model with dropout, so the result depends on the RNG state."""

    def __init__(self) -> None:
        """Build two linear layers with dropout between them."""
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the layers."""
        out: torch.Tensor = self.layers(x)
        return out


def make_run(seed: int = 0) -> tuple[TinyNet, torch.optim.Optimizer, Any]:
    """Create a model, Adam optimizer and step LR scheduler from a fixed seed."""
    torch.manual_seed(seed)
    model = TinyNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    return model, optimizer, scheduler


def train(
    model: nn.Module, optimizer: torch.optim.Optimizer, scheduler: Any, steps: int
) -> list[float]:
    """Train for some steps, drawing data from every RNG k2m restores."""
    losses = []
    for _ in range(steps):
        noise = random.random() + float(np.random.rand())  # Python and NumPy RNGs
        x = torch.randn(4, 8) + noise  # torch RNG
        loss = model(x).pow(2).mean()  # dropout uses the torch RNG too
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
    return losses


def save_and_load(state: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """Round-trip through a file with the same safe loader k2m uses."""
    path = tmp_path / "state.pt"
    torch.save(state, path)
    loaded: dict[str, Any] = torch.load(path, weights_only=True)
    return loaded


def test_resumed_training_matches_uninterrupted_training(tmp_path: Path) -> None:
    random.seed(1)
    np.random.seed(1)
    model, optimizer, scheduler = make_run()
    train(model, optimizer, scheduler, steps=5)
    captured = capture_state(model=model, optimizer=optimizer, scheduler=scheduler)
    state = save_and_load(captured, tmp_path)

    expected = train(model, optimizer, scheduler, steps=5)  # the "uninterrupted" continuation

    # A new process: different seeds, fresh objects with different weights.
    random.seed(99)
    np.random.seed(99)
    model2, optimizer2, scheduler2 = make_run(seed=123)
    restore_state(state, model=model2, optimizer=optimizer2, scheduler=scheduler2)
    resumed = train(model2, optimizer2, scheduler2, steps=5)

    assert resumed == expected  # exact, not approximate: everything was restored


def test_optimizer_state_is_restored_not_just_weights(tmp_path: Path) -> None:
    model, optimizer, scheduler = make_run()
    train(model, optimizer, scheduler, steps=3)
    captured = capture_state(model=model, optimizer=optimizer, scheduler=scheduler)
    state = save_and_load(captured, tmp_path)

    model2, optimizer2, scheduler2 = make_run(seed=5)
    restore_state(state, model=model2, optimizer=optimizer2, scheduler=scheduler2)
    first_param = next(iter(model2.parameters()))
    adam_state = optimizer2.state[first_param]
    assert int(adam_state["step"]) == 3
    assert torch.count_nonzero(adam_state["exp_avg"]) > 0
    assert scheduler2.last_epoch == 3


def test_scaler_saved_disabled_can_resume_enabled(tmp_path: Path) -> None:
    # A run that trained on a CPU (scaler disabled) and continues on a GPU.
    model = nn.Linear(2, 2)
    disabled = torch.amp.GradScaler("cpu", enabled=False)
    state = save_and_load(capture_state(model=model, scaler=disabled), tmp_path)
    enabled = torch.amp.GradScaler("cpu", init_scale=2.0)
    restore_state(state, model=model, scaler=enabled)
    assert enabled.get_scale() == 2.0


def test_scaler_state_round_trips(tmp_path: Path) -> None:
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    model, _, _ = make_run()
    state = save_and_load(capture_state(model=model, scaler=scaler), tmp_path)

    other = torch.amp.GradScaler("cpu", init_scale=2.0)
    restore_state(state, model=model, scaler=other)
    assert other.state_dict()["scale"] == 1024.0


def test_state_contains_every_component() -> None:
    model, optimizer, _ = make_run()
    state = capture_state(model=model, optimizer=optimizer, extra={"best_loss": 0.5})
    assert state["schema"] == STATE_SCHEMA
    assert set(state) == {"schema", "model", "optimizer", "scheduler", "scaler", "rng", "extra"}
    assert state["scheduler"] is None
    assert state["extra"] == {"best_loss": 0.5}


def test_extra_state_is_returned_on_restore(tmp_path: Path) -> None:
    model, _, _ = make_run()
    state = save_and_load(capture_state(model=model, extra={"best_loss": 0.25}), tmp_path)
    assert restore_state(state, model=model) == {"best_loss": 0.25}


def test_unknown_schema_is_rejected() -> None:
    model, _, _ = make_run()
    state = capture_state(model=model) | {"schema": STATE_SCHEMA + 1}
    with pytest.raises(ValueError, match="schema"):
        restore_state(state, model=model)


def test_asking_for_a_component_the_checkpoint_lacks_is_an_error() -> None:
    model, optimizer, _ = make_run()
    state = capture_state(model=model)  # saved without an optimizer
    with pytest.raises(ValueError, match="no optimizer state"):
        restore_state(state, model=model, optimizer=optimizer)


def test_restore_random_false_keeps_current_rng() -> None:
    model, _, _ = make_run()
    state = capture_state(model=model)
    torch.manual_seed(7)
    expected = torch.rand(1)
    torch.manual_seed(7)
    restore_state(state, model=model, restore_random=False)
    assert torch.equal(torch.rand(1), expected)


class FakeCompiled(nn.Module):
    """Stands in for torch.compile's wrapper, which keeps the model in ``_orig_mod``."""

    def __init__(self, inner: nn.Module) -> None:
        """Wrap ``inner``."""
        super().__init__()
        self._orig_mod = inner


def test_unwrap_removes_dataparallel_and_compile_wrappers() -> None:
    inner = TinyNet()
    assert unwrap_model(FakeCompiled(nn.DataParallel(inner))) is inner
    assert unwrap_model(inner) is inner


def test_wrapped_and_plain_models_save_the_same_keys() -> None:
    inner = TinyNet()
    wrapped = capture_state(model=nn.DataParallel(inner))["model"]
    plain = capture_state(model=inner)["model"]
    assert wrapped.keys() == plain.keys()  # no "module." prefix


def test_rng_round_trip_reproduces_all_generators() -> None:
    saved = capture_rng()
    first = (random.random(), float(np.random.rand()), torch.rand(1).item())
    restore_rng(saved)
    assert (random.random(), float(np.random.rand()), torch.rand(1).item()) == first


def test_cuda_state_mismatch_warns_and_restores_what_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    restored: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device: restored.append(device))
    rng = capture_rng() | {"cuda": [torch.zeros(8, dtype=torch.uint8)] * 2}  # saved on 2 GPUs

    with pytest.warns(UserWarning, match="2 GPU"):
        restore_rng(rng)
    assert restored == [0]


def test_works_without_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    saved_with_numpy = capture_rng()
    monkeypatch.setitem(sys.modules, "numpy", None)  # makes `import numpy` fail
    assert "numpy" not in capture_rng()
    with pytest.warns(UserWarning, match="NumPy is not installed"):
        restore_rng(saved_with_numpy)
